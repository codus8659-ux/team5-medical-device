"""트윈 시티 매칭: 관심 지역(접근성 취약 군)마다 '조건은 비슷한데 결과가 좋은' 군을 찾아 무엇이 다른지 비교
→ outputs/twin/twin_pairs_<장비>.csv, twin_balance_<장비>.csv, twin_levers_<장비>.csv, twin_dashboard.html

설계
- 장비: CT, MRI, 유방촬영 각각 따로 매칭 (03 결과 catchment_<장비>.csv 사용)
- 대상: 03 거리 기준 재판정의 '관심 지역'(30km 생활권 장비÷수요 기대 하위 25%, 관외 유출률(입원+외래) 상위 25%,
        거점거리 상위 25%) — 세 장비 모두 군
- 후보: 관심 지역이 아닌 군 (군끼리만 비교)
- 매칭 조건 = 지자체가 바꿀 수 없는 조건 (표준화 후 유클리드 거리, 모두 같은 가중치)
    log 인구, 고령인구비율, log 인구밀도, 재정자립도, log 관외 거점거리(다른 시군구 거점까지), log 상급종합거리, 비연륙 섬 인구비율
    * 자기 지역 안 병원까지 포함한 거점거리는 병원을 지으면 바뀌므로 조건에서 제외
- 우수 기준 = 결과가 좋음: 30km 생활권 장비 ÷ 수요 기대 ≥ 1.0  그리고  관외 유출률(입원+외래)이 대상보다 5%p 이상 낮음
- 허용 범위(캘리퍼): 관외 거점거리·상급종합거리·인구는 표준화 값 차이 1.0 이내만 허용
    → 트윈이 '이웃 거점에 더 가까워서' 또는 '인구가 더 많아서' 좋아 보이는 경우를 막기 위함
- 트윈: 우수 기준과 허용 범위를 만족하는 후보 중 조건이 가장 가까운 3곳
  허용 범위 안에 우수 군이 없으면 '같은 조건의 우수 군 없음'으로 표시하고, 범위 밖 가장 가까운 우수 군 1곳을 참고용으로 제시
- 매칭 품질: 비대상 군끼리 '가장 비슷한 짝' 거리 분포의 90% 지점 이하 = 좋음, 그 1.6배 이하 = 보통, 그 이상 = 참고용
- 차이 요인 = 바꿀 수 있는 구조: 종합병원급·일반병원·의원, 보건의료원, 의사·전문의, 병상(전체·급성기)
- 차이 검정: 대상마다 트윈(품질 좋음·보통) 값을 평균 → 대상 vs 트윈 평균을 Wilcoxon 부호순위 검정 (짝 중복 계산 방지)
  ※ 트윈 비교는 사례 제시이며 인과 증명이 아님

실행: python src/10_twin_city.py   (01d, 01e, 02, 03 실행 후)
정책 제언(사례 비교)용이며 가설 검정이 아님. 결과는 src/11_build_prototype_twin.py 가 prototype/twin.js 로 변환
"""
import json
import os
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
OUT = P("outputs", "twin")
LABELS = ["CT", "MRI", "유방촬영"]
N_TWIN = 3
FLOW_GAP = 5.0  # 유출률이 대상보다 이만큼(%p) 이상 낮아야 우수
CALIPER = {"관외 거점거리(km)": 1.0, "상급종합거리(km)": 1.0, "인구": 1.0}  # 표준화 값 차이 허용 범위

COND = {  # 표시 이름: (열, 변환)
    "인구": ("인구_총", "log"), "고령인구비율(%)": ("고령인구비율", None), "인구밀도(명/km²)": ("인구밀도", "log"),
    "재정자립도(%)": ("재정자립도_개편후", None), "관외 거점거리(km)": ("관외거점거리_평균_km", "log"),
    "상급종합거리(km)": ("상급종합거리_평균_km", "log"), "섬 인구비율(%)": ("비연륙섬_인구비율", None),
}
RESULT = {"30km 생활권 ÷ 수요 기대": "거리/기대", "관내 장비 대수": "관내장비", "관외 유출률(%)": "유출률_계",
          "관외 유입률(%)": "유입률_계"}
LEVER = {  # 표시 이름: 열
    "종합병원급 수": "종합병원급_수", "일반병원 수": "기관_병원", "보건의료원": "보건의료원_유무",
    "인구1만당 의원": "인구1만당_의원",
    "인구1천당 의사": "인구1천당_의사", "인구1천당 전문의": "인구1천당_전문의",
    "인구1천당 병상": "인구1천당_병상", "인구1천당 급성기 병상": "인구1천당_급성기병상",
}
EQUIP_COL = {"CT": "장비_전산화단층촬영장치", "MRI": "장비_자기공명영상진단기", "유방촬영": "장비_유방촬영용장치"}


def load(label):
    m = pd.read_csv(P("data", "processed", "master_sigungu_226.csv"), encoding="utf-8-sig")
    m["지역명"] = m["시도"] + " " + m["시군구"]
    a = pd.read_csv(P("data", "processed", "access_sigungu_226.csv"), encoding="utf-8-sig")
    a["지역명"] = a["시도"] + " " + a["시군구"]
    c = pd.read_csv(P("outputs", "catchment", f"catchment_{label}.csv"), encoding="utf-8-sig")
    b = pd.read_csv(P("pdata", "추가변수_시군구.csv"), encoding="utf-8-sig")
    b["지역명"] = b["시도"] + " " + b["시군구"]
    gj = gpd.read_file(P("pdata", "geo", "sigungu_226.geojson"))
    area = gj.to_crs(5179).area / 1e6
    gj["면적_km2"] = area.values
    pt = gj.to_crs(5179).representative_point().to_crs(4326)
    gj["lon"], gj["lat"] = pt.x.values, pt.y.values
    d = (m.merge(a[["지역명", "관외거점거리_평균_km", "상급종합거리_평균_km", "거점거리_평균_km"]], on="지역명")
         .merge(c[["지역명", "거리/기대", "유출률_계", "유입률_계", "유출률_입원", "비연륙섬_인구비율", "관심지역", "거리_판정"]],
                on="지역명")
         .merge(b[["지역명", "병상수", "병상수_급성기"]], on="지역명")
         .merge(gj[["지역명", "면적_km2", "lon", "lat"]], on="지역명"))
    d["인구밀도"] = d["인구_총"] / d["면적_km2"]
    d["인구1천당_병상"] = d["병상수"] / d["인구_총"] * 1e3
    d["인구1천당_급성기병상"] = d["병상수_급성기"] / d["인구_총"] * 1e3
    d["인구1만당_의원"] = d["기관_의원"] / d["인구_총"] * 1e4
    d["관내장비"] = d[EQUIP_COL[label]]
    with open(P("pdata", "geo", "sigungu_226.geojson"), encoding="utf-8") as fh:
        geo = json.load(fh)
    return d.set_index("지역명"), geo


def zmatrix(d, pool):
    Z = pd.DataFrame(index=d.index)
    for name, (col, tf) in COND.items():
        Z[name] = np.log(d[col]) if tf == "log" else d[col]
    mu, sd = Z[pool].mean(), Z[pool].std()
    return (Z - mu) / sd


def smd(a, b, pooled_sd):
    return (a.mean() - b.mean()) / pooled_sd


def run_label(label):
    d, geo = load(label)
    pool = d["시군구유형"] == "군"
    targets = d.index[d["관심지역"] & pool]
    cands = d.index[pool & ~d["관심지역"]]
    Z = zmatrix(d, pool)

    # 매칭 품질 기준선: 비대상 군끼리 가장 비슷한 짝의 거리
    Zc = Z.loc[cands].values
    Dc = np.sqrt(((Zc[:, None] - Zc[None]) ** 2).sum(-1))
    np.fill_diagonal(Dc, np.inf)
    good_cut = float(np.percentile(Dc.min(1), 90))
    fair_cut = good_cut * 1.6

    rows = []
    for t in targets:
        dist = np.sqrt(((Z.loc[cands] - Z.loc[t]) ** 2).sum(1)).sort_values()
        good = dist[(d.loc[dist.index, "거리/기대"] >= 1.0) &
                    (d.loc[dist.index, "유출률_계"] <= d.loc[t, "유출률_계"] - FLOW_GAP)]
        within = pd.Series(True, index=good.index)
        for k, cal in CALIPER.items():
            within &= (Z.loc[good.index, k] - Z.loc[t, k]).abs() <= cal
        ok = good[within]
        if len(ok):
            for rank, (j, v) in enumerate(ok.head(N_TWIN).items(), 1):
                q = "좋음" if v <= good_cut else ("보통" if v <= fair_cut else "참고용")
                rows.append({"대상": t, "순위": rank, "트윈": j, "조건거리": round(v, 2), "매칭품질": q,
                             "허용범위": "안", "가장비슷한군_거리": round(dist.iloc[0], 2)})
        elif len(good):
            j, v = next(iter(good.items()))
            rows.append({"대상": t, "순위": 1, "트윈": j, "조건거리": round(v, 2), "매칭품질": "참고용",
                         "허용범위": "밖(같은 조건의 우수 군 없음)", "가장비슷한군_거리": round(dist.iloc[0], 2)})
    pairs = pd.DataFrame(rows)

    # 대상·트윈 값 붙이기
    def vals(names, cols):
        return {f"{n}": cols[n] for n in names}
    show = {**{k: v[0] for k, v in COND.items()}, **RESULT, **LEVER}
    for k, col in show.items():
        pairs[f"대상|{k}"] = pairs["대상"].map(d[col])
        pairs[f"트윈|{k}"] = pairs["트윈"].map(d[col])
    pairs.insert(0, "장비", label)
    pairs.to_csv(os.path.join(OUT, f"twin_pairs_{label}.csv"), index=False, encoding="utf-8-sig")

    # 균형 확인(SMD): 매칭 전(대상 vs 후보 전체) / 매칭 후(대상 vs 품질 '참고용' 제외 트윈, 짝 단위)
    use = pairs[(pairs["매칭품질"] != "참고용") & (pairs["허용범위"] == "안")]
    none = sorted(pairs.loc[pairs["허용범위"] != "안", "대상"].unique())
    bal = []
    for name in COND:
        sd = np.sqrt((Z.loc[targets, name].var() + Z.loc[cands, name].var()) / 2)
        before = smd(Z.loc[targets, name], Z.loc[cands, name], sd)
        after = smd(Z.loc[use["대상"], name].reset_index(drop=True), Z.loc[use["트윈"], name].reset_index(drop=True), sd)
        bal.append({"조건": name, "매칭 전 SMD": round(before, 2), "매칭 후 SMD": round(after, 2)})
    bal = pd.DataFrame(bal)
    bal.to_csv(os.path.join(OUT, f"twin_balance_{label}.csv"), index=False, encoding="utf-8-sig")

    # 차이 요인 요약 (품질 좋음·보통 짝만)
    #  - 짝 단위 비율: 트윈이 더 많은 짝 비율
    #  - 검정: 대상마다 트윈 평균을 구해 대상 vs 트윈 평균 Wilcoxon 부호순위 (같은 대상이 여러 번 세지지 않게)
    from scipy.stats import wilcoxon
    lev = []
    for name, col in LEVER.items():
        tv, wv = use["대상"].map(d[col]).values, use["트윈"].map(d[col]).values
        per = use.assign(w=wv).groupby("대상")["w"].mean()
        tt = d.loc[per.index, col].values
        diff = per.values - tt
        nz = diff[diff != 0]
        p = float(wilcoxon(nz).pvalue) if len(nz) >= 1 else np.nan
        lev.append({"구조(바꿀 수 있는 것)": name, "대상 중앙값": round(float(np.median(tv)), 2),
                    "트윈 중앙값": round(float(np.median(wv)), 2),
                    "트윈이 더 많은 짝 비율(%)": round(float((wv > tv).mean() * 100)),
                    "같은 짝 비율(%)": round(float((wv == tv).mean() * 100)),
                    "트윈 평균이 더 많은 대상": f"{int((diff > 0).sum())}/{len(diff)}",
                    "Wilcoxon p": round(p, 3) if pd.notna(p) else "-"})
    lev = pd.DataFrame(lev).sort_values("트윈이 더 많은 짝 비율(%)", ascending=False)
    lev.insert(0, "장비", label)
    lev.to_csv(os.path.join(OUT, f"twin_levers_{label}.csv"), index=False, encoding="utf-8-sig")

    print(f"[{label}] 대상 {len(targets)}곳, 짝 {len(pairs)}개 (품질 좋음 {int((pairs['매칭품질'] == '좋음').sum())}, "
          f"보통 {int((pairs['매칭품질'] == '보통').sum())}, 참고용 {int((pairs['매칭품질'] == '참고용').sum())}), "
          f"같은 조건의 우수 군 없음: {', '.join(none) or '없음'}; "
          f"품질 기준선 좋음 ≤ {good_cut:.2f}, 보통 ≤ {fair_cut:.2f}")
    print(bal.to_string(index=False))
    print(lev.drop(columns="장비").to_string(index=False))
    return dict(d=d, pairs=pairs, bal=bal, lev=lev, targets=targets, good_cut=good_cut, fair_cut=fair_cut,
                none=none, n_use=int(use["대상"].nunique())), geo


def main():
    os.makedirs(OUT, exist_ok=True)
    res, geo = {}, None
    for label in LABELS:
        res[label], geo = run_label(label)
    build_dashboard(res, geo)
    print("saved", OUT)


# ---------------------------------------------------------------- 대시보드
def polys_xy(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    xs, ys = [], []
    for poly in polys:
        xs += [p[0] for p in poly[0]] + [None]
        ys += [p[1] for p in poly[0]] + [None]
    return xs, ys


INT_KEYS = {"인구", "인구밀도(명/km²)", "종합병원급 수", "일반병원 수", "관내 장비 대수"}


def fmt(v, k):
    if pd.isna(v):
        return "-"
    if k == "보건의료원":
        return "있음" if v >= 1 else "없음"
    if k in INT_KEYS:
        return f"{v:,.0f}"
    return f"{v:,.1f}" if abs(v) >= 10 else f"{v:,.2f}"


def fig_pairs_map(d, geo, pairs, label):
    tset, wset = set(pairs["대상"]), set(pairs["트윈"])
    fig = go.Figure()
    for f in geo["features"]:
        name = f["properties"]["지역명"]
        col = "#d1495b" if name in tset else ("#3a9d5d" if name in wset else "#ececec")
        role = "관심 지역(대상)" if name in tset else ("트윈" if name in wset else "")
        xs, ys = polys_xy(f["geometry"])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=col, line=dict(color="white", width=0.4),
                                 hoveron="fills", hoverinfo="name", name=f"{name} {role}", showlegend=False))
    for _, r in pairs[pairs["순위"] == 1].iterrows():
        a, b = d.loc[r["대상"]], d.loc[r["트윈"]]
        fig.add_trace(go.Scatter(x=[a["lon"], b["lon"]], y=[a["lat"], b["lat"]], mode="lines",
                                 line=dict(color="#333", width=1.4, dash="dot" if (r["매칭품질"] == "참고용" or r["허용범위"] != "안") else "solid"),
                                 hoverinfo="skip", showlegend=False))
    for lab, col in [("관심 지역(대상)", "#d1495b"), ("트윈(우수 지자체)", "#3a9d5d")]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=lab, marker=dict(size=12, color=col, symbol="square")))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1.24)
    fig.update_layout(title=f"{label}: 대상과 1순위 트윈 (선 = 짝, 점선 = 매칭 품질 '참고용')", height=720,
                      margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="white", hoverlabel=dict(namelength=-1),
                      legend=dict(x=0.7, y=0.05))
    return fig


def fig_balance(bal, label):
    fb = go.Figure()
    fb.add_trace(go.Bar(y=bal["조건"], x=bal["매칭 전 SMD"].abs(), orientation="h", name="매칭 전 (대상 vs 군 전체)", marker_color="#bbbbbb"))
    fb.add_trace(go.Bar(y=bal["조건"], x=bal["매칭 후 SMD"].abs(), orientation="h", name="매칭 후 (대상 vs 트윈)", marker_color="#2e86ab"))
    fb.add_vline(x=0.25, line_dash="dash", line_color="#c0392b", annotation_text="0.25 (이 안이면 비슷)")
    fb.update_layout(title=f"{label}: 매칭 품질 — 조건별 표준화 평균차 |SMD| (작을수록 비슷)", barmode="group", height=420,
                     margin=dict(l=10, r=10, t=50, b=10), xaxis_title="|SMD|", legend=dict(orientation="h", y=-0.2))
    return fb


def html_tbl(df):
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in df.astype(str).values)
    return f"<table style='width:auto'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def cards(d, pairs):
    out = ["<div class='cards'>"]
    for t in pairs.sort_values(["가장비슷한군_거리"])["대상"].unique():
        p = pairs[pairs["대상"] == t].sort_values("순위")
        tw = list(p["트윈"])
        hdr = "<th></th><th>" + t + " (대상)</th>" + "".join(
            f"<th>{w}<span class='q q{q}'>{q if r == '안' else '범위 밖·참고용'}</span></th>"
            for w, q, r in zip(tw, p["매칭품질"], p["허용범위"]))
        rows = []
        for sec, items in [("조건 (비슷해야 함)", {k: v[0] for k, v in COND.items()}), ("결과 (트윈이 좋음)", RESULT),
                           ("구조 (차이 요인)", LEVER)]:
            rows.append(f"<tr class='sec'><td colspan='{len(tw) + 2}'>{sec}</td></tr>")
            for k, col in items.items():
                tv = d.loc[t, col]
                cells = []
                for w in tw:
                    wv = d.loc[w, col]
                    cls = " class='better'" if sec.startswith("구조") and pd.notna(wv) and wv > tv else ""
                    cells.append(f"<td{cls}>{fmt(wv, k)}</td>")
                rows.append(f"<tr><td>{k}</td><td>{fmt(tv, k)}</td>{''.join(cells)}</tr>")
        out.append(f"<div class='card'><h3>{t}</h3><table><thead><tr>{hdr}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")
    out.append("</div>")
    return "".join(out)


def build_dashboard(res, geo):
    css = """<style>body{font-family:'Malgun Gothic','Apple SD Gothic Neo',sans-serif;margin:24px;color:#222;max-width:1400px}
h1{font-size:22px}h2{font-size:20px;margin-top:44px;border-bottom:3px solid #2e86ab;padding-bottom:4px}
h3.sub{font-size:16px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:3px}
.note{background:#f6f7f9;border-left:4px solid #888;padding:10px 14px;font-size:13px;line-height:1.7}
.nav a{display:inline-block;margin-right:10px;padding:4px 12px;border-radius:14px;background:#eef4f8;color:#1d5f80;text-decoration:none;font-size:14px}
.grid{display:grid;grid-template-columns:1.2fr 1fr;gap:16px;align-items:start}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(620px,1fr));gap:14px}
.card{border:1px solid #ddd;border-radius:8px;padding:10px 14px}.card h3{margin:4px 0 8px;font-size:16px}
.q{font-size:12px;padding:1px 6px;border-radius:8px;margin-left:6px}.q좋음{background:#d4edda}.q보통{background:#fff3cd}.q참고용{background:#f8d7da}
table{border-collapse:collapse;font-size:12px;width:100%}th,td{border:1px solid #e3e3e3;padding:3px 6px;text-align:right}
th{background:#f3f3f3}td:first-child,th:first-child{text-align:left}tr.sec td{background:#fafafa;font-weight:bold;text-align:left}
.better{color:#1e7b45;font-weight:bold}.sig{background:#e8f5ec;font-weight:bold}</style>"""
    any_r = next(iter(res.values()))
    parts = [f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>트윈 시티 매칭</title>{css}</head><body>",
             "<h1>트윈 시티 매칭: 조건은 비슷한데 장비 접근성이 좋은 군은 무엇이 다른가</h1>",
             "<p class='nav'>" + "".join(f"<a href='#{lab}'>{lab}</a>" for lab in res) + "</p>",
             "<div class='note'><b>대상</b>: 거리 기준 재판정의 관심 지역 — 장비별로 30km 생활권 장비÷수요 기대 하위 25%, "
             "관외 유출률(입원+외래) 상위 25%, 다른 시군구 거점까지 거리 상위 25%를 모두 만족하는 곳 (세 장비 모두 군이므로 <b>군끼리만</b> 비교)<br>"
             "<b>매칭 조건(바꿀 수 없는 것)</b>: 인구, 고령인구비율, 인구밀도, 재정자립도, 다른 시군구 거점까지 거리, 상급종합병원까지 거리, 섬 인구비율 — 표준화 후 같은 가중치로 거리 계산<br>"
             "<b>우수 기준(결과)</b>: 해당 장비의 30km 생활권 장비 ÷ 수요 기대 ≥ 1.0, 그리고 관외 유출률(입원+외래)이 대상보다 5%p 이상 낮음<br>"
             "<b>허용 범위</b>: 다른 시군구 거점까지 거리·상급종합병원까지 거리·인구는 표준편차 1 이내 차이만 허용 (트윈이 지리적 위치나 인구 규모 덕분에 좋아 보이는 경우 제외) → 이 중 조건이 가장 가까운 3곳을 트윈으로 선정<br>"
             f"<b>매칭 품질</b>: 관심 지역이 아닌 군끼리 '가장 비슷한 짝' 거리의 90% 지점 이하 = 좋음, 그 1.6배 이하 = 보통, 그 이상 = 참고용<br>"
             "<b>차이 검정</b>: 대상마다 트윈(품질 좋음·보통) 값의 평균을 구해, 대상 vs 트윈 평균을 Wilcoxon 부호순위 검정 (같은 대상이 여러 번 세지지 않게). 대상 수가 적어 p값은 참고용<br>"
             "<b>해석</b>: 트윈 비교는 비슷한 조건의 사례를 보여주는 것이며, 차이 나는 구조가 결과의 원인이라는 증명은 아님</div>"]

    # 세 장비 요약
    summ = []
    for lab, r in res.items():
        lv = r["lev"].set_index("구조(바꿀 수 있는 것)")
        sig = [k for k, v in lv["Wilcoxon p"].items() if v != "-" and float(v) < 0.05 and
               float(lv.loc[k, "트윈 중앙값"]) >= float(lv.loc[k, "대상 중앙값"])]
        summ.append({"장비": lab, "관심 지역": len(r["targets"]), "트윈 비교에 쓴 대상": r["n_use"],
                     "같은 조건의 우수 군 없음": ", ".join(r["none"]) or "없음",
                     "트윈이 유의하게 많은 구조 (p<0.05)": ", ".join(sig) or "없음"})
    parts.append("<h2 style='border-color:#888'>세 장비 요약</h2>" + html_tbl(pd.DataFrame(summ)))

    first = True
    for lab, r in res.items():
        d, pairs = r["d"], r["pairs"]
        parts.append(f"<h2 id='{lab}'>{lab}{' (유방촬영용장치 · 검진 장비)' if lab == '유방촬영' else ''}</h2>")
        parts.append(f"<p>관심 지역 {len(r['targets'])}곳 · 짝 {len(pairs)}개 (품질 좋음 {int((pairs['매칭품질'] == '좋음').sum())}, "
                     f"보통 {int((pairs['매칭품질'] == '보통').sum())}, 참고용 {int((pairs['매칭품질'] == '참고용').sum())})</p>")
        if r["none"]:
            parts.append("<div class='note' style='border-left-color:#c0392b'><b>같은 조건의 우수 군이 없는 곳</b>: "
                         f"{', '.join(r['none'])} — 지리·인구 조건이 같으면서 접근성이 좋은 군이 전국에 없음. "
                         "지역 단위 벤치마킹보다 광역 단위 대책(권역 거점 연계, 이동·원격 지원)이 필요한 곳으로 해석. "
                         "카드에는 조건 범위 밖 가장 가까운 우수 군 1곳을 참고용으로 표시</div>")
        parts.append("<div class='grid'><div>"
                     + pio.to_html(fig_pairs_map(d, geo, pairs, lab), include_plotlyjs="inline" if first else False, full_html=False)
                     + "</div><div>" + pio.to_html(fig_balance(r["bal"], lab), include_plotlyjs=False, full_html=False) + "</div></div>")
        first = False
        lt = r["lev"].drop(columns="장비").copy()
        parts.append("<h3 class='sub'>트윈에서 공통으로 보이는 차이 (품질 좋음·보통 짝 기준)</h3>" + html_tbl(lt)
                     .replace("<td>", "<td>", 0))
        parts.append("<h3 class='sub'>관심 지역별 비교 카드</h3>" + cards(d, pairs))

    parts.append("<h2 style='border-color:#888'>주의</h2><div class='note'>섬 비중이 큰 군(완도·신안·옹진·울릉)은 조건이 꼭 같은 군이 없어 매칭 품질이 낮을 수 있습니다. "
                 "같은 트윈이 여러 대상에 반복될 수 있습니다(조건이 비슷한 우수 군이 많지 않음). "
                 "구조의 초록색 값은 트윈이 대상보다 많은 항목입니다. 관외 유출률은 장비별이 아니라 전체 진료(입원+외래) 기준입니다. "
                 "공공병원 여부·응급의료기관 지정·장비 공동활용 협약 등은 자료가 없어 비교하지 못했습니다.</div>")
    parts.append("</body></html>")
    with open(os.path.join(OUT, "twin_dashboard.html"), "w", encoding="utf-8") as fh:
        fh.write("".join(parts))


if __name__ == "__main__":
    main()
