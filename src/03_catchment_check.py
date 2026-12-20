"""거리 기준 재판정: 행정구역 판정 vs 30km 생활권(2SFCA) 판정 비교 → outputs/catchment/

질문: "행정구역으로 보면 과소·과잉인데, 30km 안에서 이용할 수 있는 장비로 보면 어떻게 되나?"

방법 (기준 시점 모두 2025년 12월)
- 수요(인구): 행정동별 주민등록 인구(행안부 2025.12) → 행정동 경계(2025.12.31)의 대표점에 배치
              (출장소 인구는 소속 읍·면에 합산)
- 공급(장비): 기관별 CT·MRI·PET 대수(심평원 장비 상세 20251231) → 기관 좌표(심평원 병원정보 2025.12)
- 2SFCA (2단계 유동 집수구역법), 직선거리 D km
    1단계: 기관 j 의 공급비율 R_j = 장비_j / (기관 j 로부터 D km 안 인구 합)
    2단계: 행정동 k 의 접근성 A_k = Σ (k 로부터 D km 안 기관들의 R_j)   ← 1인당 이용 가능 장비
    시군구 i 의 '거리기준 대수' = Σ_{k∈i} 인구_k × A_k
- 판정 기준(기대 대수): 02 모델의 M1_수요(인구·고령화·재정자립도·지역특성) 음이항 기대치·alpha.
  M2는 '시군구 경계 안' 병원·의원 밀도를 포함해 생활권 비교의 기준으로 쓸 수 없음
  (예: 강남구는 경계 안 인프라 때문에 기대치가 커져 생활권 대수와 비교하면 과소로 잘못 나옴).
  같은 M1 기대치에 대해 ① 경계 안 실제 대수, ② 30km 생활권 대수를 각각 같은 검정(P<0.05)으로 판정
  → 두 판정의 차이는 "경계 안 장비를 세느냐, 30km 안 장비를 세느냐" 하나뿐
  (참고 열: 대시보드 주 판정(M2) — 인프라 여건까지 감안한 판정이라 질문이 다름)
- 민감도: D = 20, 30(주), 45 km
- 비연륙 섬(src/islands.py): 섬 주민은 같은 섬 안 기관만, 육지 주민은 섬 기관 제외 (바다 건너 직선거리 차단)

출력: outputs/catchment/catchment_<장비>.csv, outputs/catchment/catchment_dashboard.html
실행: python src/03_catchment_check.py   (02 모델 실행 후)
"""
import importlib.util
import os
import re
import sys
import warnings
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import sample_colorscale
from scipy import stats
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import islands  # noqa: E402  비연륙 섬 처리

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_POP = os.path.join(ROOT, "pdata", "202512_202512_주민등록인구및세대현황_연간_1.csv")
F_HOSP = os.path.join(ROOT, "pdata", "1.병원정보서비스2025.12..xlsx")
F_EQUIP = os.path.join(ROOT, "pdata", "건강보험심사평가원_의료장비 상세 현황_20251231.zip")
F_DONG = os.path.join(ROOT, "pdata", "geo", "raw", "HangJeongDong_ver20251231.geojson")
F_SGG = os.path.join(ROOT, "pdata", "geo", "sigungu_226.geojson")
F_FLOW = os.path.join(ROOT, "data", "processed", "flow_sigungu_226.csv")  # 01e 결과 (있으면 표에 붙임)
F_ACCESS = os.path.join(ROOT, "data", "processed", "access_sigungu_226.csv")  # 01d 결과 (관심 지역 기준에 사용)
RES_DIR = os.path.join(ROOT, "outputs", "expected_model")
OUT = os.path.join(ROOT, "outputs", "catchment")

BENCH_SPEC = "M1_수요"          # 생활권 비교의 기준 = 수요만으로 본 기대치
BENCH_COL = "기대_M1수요"
ALPHA_SIG = 0.05
D_MAIN = 30
D_SENS = [20, 30, 45]
CRS_M = 5179
EQUIP_CODES = {"CT": ["B108"], "MRI": ["B301"], "유방촬영": ["B105"]}  # 심평원 장비대분류코드 (B105 = 유방촬영용장치)

CATS = [  # (행정 판정, 거리 판정) → 분류
    ("빠짐 (인접 지역이 보완)", "#3a9d5d"),
    ("여전히 과소", "#c0392b"),
    ("숨은 과소", "#e67e22"),
    ("거점 역할 (주변과 나눠 씀)", "#5dade2"),
    ("여전히 과잉", "#1f4e79"),
    ("숨은 과잉", "#8e44ad"),
    ("변화 없음 (적정)", "#e5e5e5"),
]
CAT_COLOR = dict(CATS)


def categorize(admin, dist):
    if admin == "과소":
        return "여전히 과소" if dist == "과소" else "빠짐 (인접 지역이 보완)"
    if admin == "과잉":
        return "여전히 과잉" if dist == "과잉" else "거점 역할 (주변과 나눠 씀)"
    return {"과소": "숨은 과소", "과잉": "숨은 과잉"}.get(dist, "변화 없음 (적정)")


def load_master_module():
    spec = importlib.util.spec_from_file_location("build_master", os.path.join(ROOT, "src", "01_build_master.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 1. 수요: 행정동 인구 → 대표점
def load_dong_population(report):
    d = pd.read_csv(F_POP, encoding="cp949", dtype=str)
    d["code"] = d["행정구역"].str.extract(r"\((\d{10})\)")[0]
    d["name"] = d["행정구역"].str.replace(r"\(\d{10}\)", "", regex=True).str.strip()
    d["pop"] = pd.to_numeric(d.iloc[:, 1].str.replace(",", ""), errors="coerce").fillna(0)
    dong = d[d["code"].str[5:] != "00000"].copy()  # 시도·시군구 합계 행 제외

    g = gpd.read_file(F_DONG)[["adm_cd2", "adm_nm", "sidonm", "sggnm", "geometry"]]
    g["adm_cd2"] = g["adm_cd2"].astype(str)
    known = set(g["adm_cd2"])

    # 출장소(경계 없음) 인구 → 소속 읍·면: 이름으로 찾고, 없으면 같은 시군구에서 코드가 가장 가까운 아래 동
    moved = 0
    for i, r in dong[~dong["code"].isin(known)].iterrows():
        parent = None
        m = re.match(r"(.*?[읍면])[^읍면]*출장소$", r["name"].split()[-1])
        if m:
            cand = g[(g["adm_cd2"].str[:5] == r["code"][:5]) & g["adm_nm"].str.endswith(" " + m.group(1))]
            parent = cand["adm_cd2"].iloc[0] if len(cand) else None
        if parent is None:
            same = sorted(c for c in known if c[:5] == r["code"][:5] and c < r["code"])
            parent = same[-1] if same else None
        if parent:
            dong.loc[i, "code"] = parent
            moved += r["pop"]
    pop = dong.groupby("code")["pop"].sum()
    g["인구"] = g["adm_cd2"].map(pop).fillna(0)
    report.append(f"[인구] 행정동 {len(g)}개, 인구 합계 {g['인구'].sum():,.0f} (원자료 동 합계 {dong['pop'].sum():,.0f}), "
                  f"출장소 인구 {moved:,.0f}명을 소속 읍·면에 합산")
    pt = g.to_crs(CRS_M).representative_point()
    g["mx"], g["my"] = pt.x.values, pt.y.values
    return g


# ---------------------------------------------------------------- 2. 공급: 기관 좌표 + 장비 대수
def load_supply(report):
    h = pd.read_excel(F_HOSP, dtype=str, usecols=["암호화요양기호", "좌표(X)", "좌표(Y)"])
    h["x"] = pd.to_numeric(h["좌표(X)"], errors="coerce")
    h["y"] = pd.to_numeric(h["좌표(Y)"], errors="coerce")
    with zipfile.ZipFile(F_EQUIP) as z:
        name = [i.filename for i in z.infolist() if i.filename.lower().endswith(".csv")][0]
        e = pd.read_csv(z.open(name), encoding="cp949", dtype=str, usecols=["암호화된 요양기호", "장비대분류코드", "장비수"])
    e["장비수"] = pd.to_numeric(e["장비수"], errors="coerce").fillna(0)
    out = {}
    for label, codes in EQUIP_CODES.items():
        s = e[e["장비대분류코드"].isin(codes)].groupby("암호화된 요양기호")["장비수"].sum()
        s = s[s > 0].rename("장비").reset_index().merge(h, left_on="암호화된 요양기호", right_on="암호화요양기호", how="left")
        lost = s.loc[s["x"].isna(), "장비"].sum()
        s = s[s["x"].notna()].copy()
        pts = gpd.GeoSeries(gpd.points_from_xy(s["x"], s["y"]), crs=4326).to_crs(CRS_M)
        s["mx"], s["my"] = pts.x.values, pts.y.values
        report.append(f"[공급-{label}] 보유기관 {len(s)}곳, {s['장비'].sum():,.0f}대 (좌표 없어 제외 {lost:.0f}대)")
        out[label] = s
    return out


# ---------------------------------------------------------------- 3. 2SFCA
def two_step_fca(g, s, d_km):
    """땅덩어리 키(mass)가 같을 때만 이용 가능: 육지(-1)끼리, 또는 같은 비연륙 섬끼리."""
    pop_xy, sup_xy = np.c_[g["mx"], g["my"]], np.c_[s["mx"], s["my"]]
    pop = g["인구"].to_numpy()
    pk, sk = g["mass"].to_numpy(), s["mass"].to_numpy()
    r = d_km * 1000
    tree_pop = cKDTree(pop_xy)
    near_pop = [[i for i in ix if pk[i] == sk[j]] for j, ix in enumerate(tree_pop.query_ball_point(sup_xy, r))]
    demand = np.array([pop[ix].sum() for ix in near_pop])
    ratio = np.where(demand > 0, s["장비"].to_numpy() / np.maximum(demand, 1), 0.0)
    near_sup = [[j for j in ix if sk[j] == pk[i]] for i, ix in enumerate(cKDTree(sup_xy).query_ball_point(pop_xy, r))]
    access = np.array([ratio[ix].sum() for ix in near_sup])  # 1인당 이용 가능 장비
    served = (demand > 0)
    return access, s.loc[served, "장비"].sum()


def nb_tail_probs(y, mu, alpha):
    n = 1.0 / alpha
    p = n / (n + mu)
    return stats.nbinom.cdf(y, n, p), stats.nbinom.sf(y - 1, n, p)


def classify(p_low, p_high):
    out = np.full(len(p_low), "적정범위", dtype=object)
    out[p_low < ALPHA_SIG] = "과소"
    out[p_high < ALPHA_SIG] = "과잉"
    return out


# ---------------------------------------------------------------- 4. 지도 (외부 타일 없이 경계를 직접 그림)
def polys_xy(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    xs, ys = [], []
    for poly in polys:
        xs += [p[0] for p in poly[0]] + [None]
        ys += [p[1] for p in poly[0]] + [None]
    return xs, ys


def fig_map(gj, color_of, hover_of, title, legend=None):
    fig = go.Figure()
    for f in gj["features"]:
        name = f["properties"]["지역명"]
        if name not in color_of:
            continue
        xs, ys = polys_xy(f["geometry"])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=color_of[name],
                                 line=dict(color="white", width=0.4), hoveron="fills", hoverinfo="name",
                                 name=hover_of[name], showlegend=False))
    for lab, col in (legend or []):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=lab,
                                 marker=dict(size=12, color=col, symbol="square")))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1.24)
    fig.update_layout(title=title, height=640, margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="white",
                      hoverlabel=dict(namelength=-1), legend=dict(x=0.72, y=0.05, bgcolor="rgba(255,255,255,0.8)"))
    return fig


def html_table(df):
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in df.astype(str).values)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    report = []
    bm = load_master_module()
    base = bm.load_fiscal()
    names = base.groupby("시도")["시군구"].apply(set).to_dict()

    g = load_dong_population(report)
    g["시도"] = g["sidonm"].map(bm.SIDO_SHORT)

    def match(sido, sgg):  # 01b 와 같은 규칙 (일반구 → 시)
        cands = names.get(sido, set())
        if sgg in cands:
            return sgg
        for n in cands:
            if n.endswith("시") and sgg.startswith(n) and sgg != n:
                return n
        return None

    g["시군구"] = [match(s, n) for s, n in zip(g["시도"], g["sggnm"])]
    g["지역명"] = (g["시도"] + " " + g["시군구"]).where(g["시군구"].notna())  # 세종·제주는 NaN(수요로는 포함)

    master = pd.read_csv(os.path.join(ROOT, "data", "processed", "master_sigungu_226.csv"), encoding="utf-8-sig")
    master["지역명"] = master["시도"] + " " + master["시군구"]
    chk = g.groupby("지역명")["인구"].sum().reindex(master["지역명"]) - master.set_index("지역명")["인구_총"]
    report.append(f"[검증] 행정동 인구 합 vs 마스터 시군구 인구: 불일치 {int((chk.abs() > 0).sum())}개 시군구, "
                  f"최대 차이 {chk.abs().max():,.0f}명")

    supply = load_supply(report)
    # 비연륙 섬: 섬 주민은 같은 섬 기관만, 육지 주민은 섬 기관 제외
    parts, island_comps = islands.landmass(g)
    g_comp = islands.comp_of_points(parts, g["mx"], g["my"])
    g["mass"] = np.where(np.isin(g_comp, list(island_comps)), g_comp, -1)
    for lab, s in supply.items():
        s_comp = islands.comp_of_points(parts, s["mx"], s["my"])
        s["mass"] = np.where(np.isin(s_comp, list(island_comps)), s_comp, -1)
    isl_pop = g.loc[g["mass"] >= 0].groupby("지역명")["인구"].sum()
    report.append(f"[섬] 비연륙 섬 행정동 {int((g['mass'] >= 0).sum())}개, 인구 {g.loc[g['mass'] >= 0, '인구'].sum():,.0f}명 "
                  f"→ 같은 섬 안 기관만 이용 (섬 안 CT 보유기관 {int((supply['CT']['mass'] >= 0).sum())}곳)")
    flow = None
    if os.path.exists(F_FLOW):
        flow = pd.read_csv(F_FLOW, encoding="utf-8-sig")
        flow["지역명"] = flow["시도"] + " " + flow["시군구"]
        flow = flow[["지역명", "유출률_계", "유입률_계", "순유입배수_계", "유출률_입원", "유입률_입원", "입원_순유입배수", "일반구합산"]]
    access = None
    if os.path.exists(F_ACCESS):
        access = pd.read_csv(F_ACCESS, encoding="utf-8-sig")
        access["지역명"] = access["시도"] + " " + access["시군구"]
        access = access[["지역명", "거점거리_평균_km", "상급종합거리_평균_km"]]
    watch_sets = {}
    coef = pd.read_csv(os.path.join(RES_DIR, "coefficients.csv"), encoding="utf-8-sig")
    gj = None
    if os.path.exists(F_SGG):
        import json
        with open(F_SGG, encoding="utf-8") as fh:
            gj = json.load(fh)

    css = """<style>body{font-family:'Malgun Gothic','Apple SD Gothic Neo',sans-serif;margin:24px;color:#222;max-width:1500px}
h1{font-size:22px}h2{font-size:18px;margin-top:36px;border-bottom:2px solid #ddd;padding-bottom:4px}
.note{background:#f6f7f9;border-left:4px solid #888;padding:10px 14px;font-size:13px;line-height:1.6}
.grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px}
table{border-collapse:collapse;font-size:12px;margin:8px 0}th,td{border:1px solid #ddd;padding:3px 7px;text-align:right}
th{background:#f0f0f0}td:first-child,td:nth-child(2),td:nth-child(3),td:nth-child(4){text-align:left}</style>"""
    parts = [f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>거리 기준 재판정</title>{css}</head><body>",
             "<h1>행정구역 판정 vs 30km 생활권(2SFCA) 판정</h1>",
             f"<div class='note'><b>질문</b>: 시군구 경계 안 장비로 본 과소·과잉이, 주민이 {D_MAIN}km 안에서 이용할 수 있는 장비로 보면 어떻게 바뀌는가?<br>"
             f"<b>비교 기준</b>: 두 판정 모두 같은 기대 대수(02 모델 <b>{BENCH_SPEC}</b> 음이항: 인구·고령화·재정자립도·지역특성으로 본 '주민 수요 기준')와 같은 검정(P&lt;{ALPHA_SIG})을 사용. "
             "대시보드 주 판정(M2)은 경계 안 병원·의원 밀도까지 감안한 판정이라 생활권 비교 기준으로 쓰지 않음(표에 참고 열로 표시). "
             "다른 점은 '실제 대수'를 <b>시군구 경계 안</b>에서 세느냐, <b>30km 생활권</b>(2SFCA)으로 세느냐 하나뿐.<br>"
             "<b>2SFCA</b>: ① 기관별 장비 ÷ 그 기관 30km 안 인구 → ② 행정동별로 30km 안 기관들의 값을 합산 → 시군구별 인구 가중 합 = 거리기준 대수.<br>"
             "<b>자료</b>(모두 2025.12): 행정동 주민등록인구(행안부), 행정동 경계, 심평원 병원 좌표·장비 상세. 거리는 직선거리. 환자 이동: 건보공단 2025 지역별 의료이용 통계연보.<br>"
             f"<b>민감도</b>: {', '.join(map(str, D_SENS))}km 모두에서 과소면 '기준 무관 과소'로 표시.</div>"]

    first = True
    for label in EQUIP_CODES:
        res = pd.read_csv(os.path.join(RES_DIR, f"residuals_{label}.csv"), encoding="utf-8-sig")
        alpha = float(coef[(coef["장비"] == label) & (coef["사양"] == BENCH_SPEC) & (coef["변수"] == "[alpha]")]["계수"].iloc[0])
        s = supply[label]
        out = res[["지역명", "인구_총", "실제", BENCH_COL, "판정"]].rename(
            columns={"실제": "행정_실제", BENCH_COL: "기대", "판정": "대시보드판정(M2)"})
        p_low, p_high = nb_tail_probs(out["행정_실제"].values, out["기대"].values, alpha)
        out["행정_판정"] = classify(p_low, p_high)
        for d in D_SENS:
            acc, served = two_step_fca(g, s, d)
            tmp = g.assign(v=g["인구"] * acc).groupby("지역명")["v"].sum()
            col = f"거리_{d}km"
            out[col] = out["지역명"].map(tmp).fillna(0)
            p_low, p_high = nb_tail_probs(np.round(out[col].values), out["기대"].values, alpha)
            out[f"판정_{d}km"] = classify(p_low, p_high)
            if d == D_MAIN:
                out["P(Y<=거리)"], out["P(Y>=거리)"] = p_low, p_high
                total_acc = (g["인구"] * acc).sum()
                report.append(f"[{label} {d}km] 장비 {s['장비'].sum():,.0f}대 → 배분 합계 {total_acc:,.0f}대 "
                              f"(30km 안에 인구가 있는 기관 장비 {served:,.0f}대와 같아야 함)")
        out["거리_판정"] = out[f"판정_{D_MAIN}km"]
        out["분류"] = [categorize(a, b) for a, b in zip(out["행정_판정"], out["거리_판정"])]
        out["기준무관_과소"] = (out[[f"판정_{d}km" for d in D_SENS]] == "과소").all(axis=1)
        out["거리/기대"] = (out[f"거리_{D_MAIN}km"] + 0.5) / (out["기대"] + 0.5)
        out["비연륙섬_인구비율"] = (out["지역명"].map(isl_pop).fillna(0) / out["인구_총"] * 100).round(1)
        if flow is not None:
            out = out.merge(flow, how="left", on="지역명")
        if flow is not None and access is not None:
            # 관심 지역: 검정력이 없는 작은 군을 위해 유의성 대신 세 지표가 모두 하위/상위 25%인 곳
            out = out.merge(access, how="left", on="지역명")
            cut = {"거리/기대": out["거리/기대"].quantile(0.25), "유출률_계": out["유출률_계"].quantile(0.75),
                   "거점거리_평균_km": out["거점거리_평균_km"].quantile(0.75)}
            out["관심지역_조건수"] = ((out["거리/기대"] <= cut["거리/기대"]).astype(int)
                                + (out["유출률_계"] >= cut["유출률_계"]).astype(int)
                                + (out["거점거리_평균_km"] >= cut["거점거리_평균_km"]).astype(int))
            out["관심지역"] = out["관심지역_조건수"] == 3
            watch_sets[label] = set(out.loc[out["관심지역"], "지역명"])
            report.append(f"[{label} 관심 지역] {int(out['관심지역'].sum())}곳 (생활권/기대 ≤ {cut['거리/기대']:.2f}, "
                          f"유출률(입원+외래) ≥ {cut['유출률_계']:.1f}%, 거점거리 ≥ {cut['거점거리_평균_km']:.1f}km)")
        num = [c for c in out.columns if c.startswith("거리_") and c.endswith("km")] + ["기대", "거리/기대"]
        out[num] = out[num].round(2)
        out.to_csv(os.path.join(OUT, f"catchment_{label}.csv"), index=False, encoding="utf-8-sig")
        vc = out["분류"].value_counts()
        report.append(f"[{label}] " + ", ".join(f"{k} {v}" for k, v in vc.items()))

        # ---- 대시보드 섹션
        parts.append(f"<h2>{label}{' (유방촬영용장치 · 검진 장비)' if label == '유방촬영' else ''}</h2>")
        ct = pd.crosstab(out["행정_판정"], out["거리_판정"]).reindex(index=["과소", "적정범위", "과잉"],
                                                                columns=["과소", "적정범위", "과잉"], fill_value=0)
        ct.index.name, ct.columns.name = "행정구역 판정 ↓ / 거리 기준 판정 →", None
        parts.append(html_table(ct.reset_index()))
        if gj:
            judge_col = {"과소": "#d1495b", "적정범위": "#e5e5e5", "과잉": "#2e86ab"}
            hov = {r["지역명"]: (f"<b>{r['지역명']}</b><br>경계 안 {r['행정_실제']:.0f}대 · 30km 생활권 {r[f'거리_{D_MAIN}km']:.1f}대"
                                f" · 기대 {r['기대']:.1f}대<br>행정 {r['행정_판정']} → 거리 {r['거리_판정']} : {r['분류']}")
                   for _, r in out.iterrows()}
            leg = [(k, v) for k, v in judge_col.items()]
            f1 = fig_map(gj, {r["지역명"]: judge_col[r["행정_판정"]] for _, r in out.iterrows()}, hov,
                         f"① 행정구역 판정 ({label})", leg)
            f2 = fig_map(gj, {r["지역명"]: judge_col[r["거리_판정"]] for _, r in out.iterrows()}, hov,
                         f"② 30km 생활권 판정 ({label})", leg)
            used = [c for c, _ in CATS if c in set(out["분류"])]
            f3 = fig_map(gj, {r["지역명"]: CAT_COLOR[r["분류"]] for _, r in out.iterrows()}, hov,
                         f"③ 무엇이 바뀌었나 ({label})", [(c, CAT_COLOR[c]) for c in used])
            parts.append("<div class='grid'>")
            for f in (f1, f2, f3):
                parts.append("<div>" + pio.to_html(f, include_plotlyjs="inline" if first else False, full_html=False) + "</div>")
                first = False
            parts.append("</div>")
        show = out[out["분류"] != "변화 없음 (적정)"].copy()
        show["분류"] = pd.Categorical(show["분류"], [c for c, _ in CATS])
        show = show.sort_values(["분류", "거리/기대"])
        show["기준무관"] = np.where(show["기준무관_과소"], "●", "")
        tbl = show[["분류", "지역명", "행정_판정", "거리_판정", "행정_실제", "거리_30km", "기대", "거리_20km", "거리_45km",
                    "기준무관", "대시보드판정(M2)"]]
        tbl.columns = ["분류", "지역", "행정 판정", "거리 판정", "경계 안 대수", "30km 생활권 대수", "수요 기대 대수",
                       "20km", "45km", "20·30·45km 모두 과소", "참고: 대시보드 판정(M2)"]
        if flow is not None:
            tbl = tbl.assign(**{"유출률(%)": show["유출률_계"].round(1).values,
                                "유입률(%)": show["유입률_계"].round(1).values,
                                "순유입배수": show["순유입배수_계"].round(2).values})
        parts.append(html_table(tbl))
        if flow is not None:
            fs = out.groupby("분류")[["유출률_계", "유입률_계", "순유입배수_계", "유출률_입원", "유입률_입원"]].median().round(2)
            fs.insert(0, "시군구 수", out["분류"].value_counts())
            fs = fs.reindex([c for c, _ in CATS if c in fs.index]).reset_index()
            fs.columns = ["분류", "시군구 수", "유출률 중앙값(%)", "유입률 중앙값(%)", "순유입배수 중앙값",
                          "참고: 입원 유출률(%)", "참고: 입원 유입률(%)"]
            parts.append("<p><b>실제 환자 이동으로 확인</b> (건보공단 2025 지역별 의료이용 통계연보, 입원+외래 진료비 기준 — CT·MRI·유방촬영은 외래 촬영도 많음. "
                         "전체에는 가까운 의원 외래가 많이 섞여 차이가 작게 보이므로, 병원급 이용에 가까운 입원 기준을 참고로 함께 표시): "
                         "'거점 역할'은 외지 환자 유입이 많고(순유입배수 &gt; 1), '빠짐'·'숨은 과잉'은 주민이 인접 지역으로 나가는지(유출률 높음) 확인</p>")
            parts.append(html_table(fs))
            low = out.sort_values("거리/기대").head(8)[["지역명", "거리_판정", "거리/기대", "유출률_계", "유입률_계", "순유입배수_계"]]
            low.columns = ["지역", "거리 판정", "30km 생활권 ÷ 수요 기대", "유출률(%)", "유입률(%)", "순유입배수"]
            parts.append("<p><b>생활권 대비 장비가 가장 적은 곳</b> (유의 판정 아님, 관심 지역 후보): "
                         "유출률이 높고 유입률이 낮으면 주민이 밖으로만 나가는 곳</p>")
            parts.append(html_table(low.round(2)))
        if "관심지역" in out:
            w = out[out["관심지역"]].sort_values("거리/기대")[["지역명", "거리_판정", "거리/기대", "유출률_계", "유입률_계",
                                                          "거점거리_평균_km", "상급종합거리_평균_km", "비연륙섬_인구비율"]]
            w.columns = ["지역", "거리 판정(유의성)", "30km 생활권 ÷ 수요 기대", "유출률(%)", "유입률(%)",
                         "가장 가까운 거점(km)", "가장 가까운 상급종합(km)", "비연륙 섬 인구(%)"]
            parts.append("<p><b>관심 지역 (접근성 취약)</b>: 기대 대수가 1~2대인 작은 군은 통계 검정으로 과소를 가려낼 수 없으므로, "
                         "① 30km 생활권 ÷ 수요 기대 하위 25%, ② 유출률(입원+외래) 상위 25%, ③ 가장 가까운 거점 거리 상위 25%에 "
                         "<b>모두</b> 해당하는 곳을 따로 표시 (유의성 판정과 별개)</p>")
            parts.append(html_table(w.round(2)))

    if len(watch_sets) == len(EQUIP_CODES):
        common = sorted(set.intersection(*watch_sets.values()))
        names = "·".join(EQUIP_CODES)
        report.append(f"[공통 관심 지역] {names} 모두 해당 {len(common)}곳: {', '.join(common)}")
        parts.insert(2, f"<div class='note'><b>{names} 모두에서 관심 지역</b> ({len(common)}곳): {', '.join(common) or '없음'}</div>")
    parts.append("<h2>해석 시 주의</h2><div class='note'><b>한계별 보완 방법·예상 방향·해석 문구는 docs/한계와_보완.md 참고</b>. "
                 "민감도(거리감쇠·상급종합 100km 생활권): src/03b_catchment_sensitivity.py → outputs/catchment/sensitivity_*.csv. "
                 "작은 군(기대 1~2대)은 검정력이 부족해 과소가 판정되지 않으므로 생활권 비율·유출률·거점 거리를 함께 볼 것. "
                 "직선거리라 섬·산악 지역은 실제 이동이 더 어렵다(울릉·옹진·신안 등). "
                 "30km 생활권 대수는 주변 인구와 나눠 쓴 몫이므로, 인구 밀집 지역의 거점은 장비가 많아도 몫이 줄어 '거점 역할'로 바뀔 수 있다. "
                 "전국 단위 상급종합병원의 타지역 환자 유입은 30km 생활권으로 설명되지 않으므로 유입·유출 자료로 함께 봐야 한다. "
                 "유입·유출은 시군구 경계 기준이라, 일반구를 시로 합친 12개 시(수원·성남·고양·용인·부천·안산·안양·청주·천안·전주·포항·창원)는 "
                 "같은 시 안 다른 구로 간 진료도 관외로 잡혀 유출·유입률이 실제보다 높다.</div>")
    parts.append("</body></html>")
    with open(os.path.join(OUT, "catchment_dashboard.html"), "w", encoding="utf-8") as fh:
        fh.write("".join(parts))
    with open(os.path.join(OUT, "catchment_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    print("\n".join(report))
    print("saved", OUT)


if __name__ == "__main__":
    main()
