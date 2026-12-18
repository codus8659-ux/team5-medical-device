"""프로토타입 웹사이트(prototype/) 데이터 만들기 → prototype/data.js

입력
  - data/processed/master_sigungu_226.csv          (01)
  - pdata/추가변수_시군구.csv                       (01c, 병상 수)
  - outputs/expected_model/residuals_<장비>.csv    (02, 기대 대수·과소/과잉 판정, 병상 반영 M2)
  - outputs/hypothesis/*.csv                        (04, 가설 검정)
  - pdata/건강보험심사평가원_의료장비 상세 현황_20251231.zip (장비 보유 기관 목록)
  - pdata/geo/sigungu_226.geojson                   (01b, 지도)
출력
  - prototype/data.js  (window.APP_DATA = {...}; index.html 을 서버 없이 더블클릭으로 열 수 있게 JS로 저장)
실행: .venv\\Scripts\\python.exe src/05_build_prototype_data.py
"""
import importlib.util
import json
import math
import os
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "prototype", "data.js")
RES_DIR = os.path.join(ROOT, "outputs", "expected_model")
HYP_DIR = os.path.join(ROOT, "outputs", "hypothesis")

_spec = importlib.util.spec_from_file_location("build_master", os.path.join(ROOT, "src", "01_build_master.py"))
bm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bm)

EQUIP = {  # 키: (라벨, 마스터 컬럼, 심평원 장비대분류코드)
    "ct": ("CT", "장비_전산화단층촬영장치", "B108"),
    "mri": ("MRI", "장비_자기공명영상진단기", "B301"),
    "mammo": ("유방촬영", "장비_유방촬영용장치", "B105"),
}
N_SIMILAR = 5
# 응급실·진료시간(06 API)은 수집이 일부(약 1,000/4,388곳)만 돼서 웹사이트에서 일단 제외.
# 다 모으면 True로 바꾸고 다시 실행하면 기관 목록에 응급실·진료시간 칸이 생김.
USE_ER_DETAIL = False


def rnd(x, d=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return round(float(x), d)


# ---------------------------------------------------------------- 지역 기본 정보
def load_regions():
    m = pd.read_csv(os.path.join(ROOT, "data", "processed", "master_sigungu_226.csv"), encoding="utf-8-sig")
    beds = pd.read_csv(os.path.join(ROOT, "pdata", "추가변수_시군구.csv"), encoding="utf-8-sig")
    m = m.merge(beds[["시도", "시군구", "병상수"]], how="left", on=["시도", "시군구"])
    m["id"] = m["자치단체코드"].astype(str).str[:5]
    m["지역명"] = m["시도"] + " " + m["시군구"]
    m["병상_천명당"] = m["병상수"] / m["인구_총"] * 1e3
    for key, (label, col, _) in EQUIP.items():
        r = pd.read_csv(os.path.join(RES_DIR, f"residuals_{label}.csv"), encoding="utf-8-sig")
        r = r[["지역명", "기대_음이항", "기대_M1수요", "비율(실제/기대)", "P(Y<=실제)", "P(Y>=실제)", "판정",
               "과소합의(0-3)", "과잉합의(0-3)"]]
        r.columns = ["지역명"] + [f"{key}_{c}" for c in ["exp", "expM1", "ratio", "pLow", "pHigh", "verdict",
                                                         "agreeLow", "agreeHigh"]]
        m = m.merge(r, how="left", on="지역명")
        m[f"{key}_n"] = m[col]
        m[f"{key}_per100k"] = m[col] / m["인구_총"] * 1e5
        m[f"{key}_pct"] = m[f"{key}_per100k"].rank(pct=True) * 100   # 전국 백분위 (높을수록 많이 보유)
    return m


def similar_regions(m):
    """같은 지역유형 안에서 인구·고령화·병상·재정·종합병원급 조건이 가장 비슷한 지역."""
    feats = pd.DataFrame({
        "logpop": np.log(m["인구_총"]), "aged": m["고령인구비율"], "beds": m["병상_천명당"].fillna(0),
        "fiscal": m["재정자립도_개편후"], "hosp": np.log1p(m["종합병원급_수"]),
    })
    z = (feats - feats.mean()) / feats.std(ddof=0)
    out = {}
    for i, row in m.iterrows():
        same = m.index[(m["지역유형"] == row["지역유형"]) & (m.index != i)]
        d = np.sqrt(((z.loc[same] - z.loc[i]) ** 2).sum(axis=1)).sort_values()
        out[row["id"]] = [m.at[j, "id"] for j in d.index[:N_SIMILAR]]
    return out


# ---------------------------------------------------------------- 보유 기관
def fill_location_by_name(wide):
    """요양기호로 위치를 못 찾은 기관을, 이미 받아 둔 병원정보서비스 목록(07 캐시)에서
    '기관명 + 시도 + 시군구'가 같은 곳으로 한 번 더 찾아 주소·전화·좌표를 채운다.
    (이전·종별 변경 등으로 요양기호가 바뀐 기관 대응. 후보가 여럿이면 종별까지 같은 곳만,
     그래도 2곳 이상이면 채우지 않음)"""
    cache = os.path.join(ROOT, "pdata", "api_cache", "getHospBasisList")
    if not os.path.isdir(cache):
        return

    def items(o):
        if isinstance(o, dict):
            if "yadmNm" in o:
                yield o
            for v in o.values():
                yield from items(v)
        elif isinstance(o, list):
            for v in o:
                yield from items(v)

    by_name = {}
    for f in os.listdir(cache):
        if not f.endswith(".json"):
            continue
        try:
            d = json.load(open(os.path.join(cache, f), encoding="utf-8"))
        except Exception:
            continue
        for it in items(d):
            if it.get("addr") and it.get("XPos"):
                by_name.setdefault(it["yadmNm"].replace(" ", ""), {})[it.get("ykiho")] = it

    def sidos(tok):   # 주소 첫 단어 → 시도 약칭 후보 (예: 서울특별시 → {서울})
        return {bm.SIDO_SHORT[tok]} if tok in bm.SIDO_SHORT else {s for s in set(bm.SIDO_SHORT.values()) if s in tok}

    def kind(c):      # 병원정보서비스 종별명(상급종합) → 장비 자료 종별명(상급종합병원)
        return "상급종합병원" if c == "상급종합" else c

    n = 0
    for i, r in wide[wide["경도"] == ""].iterrows():
        cands = [it for it in by_name.get(r["요양기관명"].replace(" ", ""), {}).values()
                 if r["시도"] in sidos(it["addr"].split()[0])
                 and r["시군구"] in it["addr"].split()[1:3]]
        if len(cands) > 1:   # 같은 지역에 같은 이름이 여럿이면 종별까지 같은 곳만
            cands = [it for it in cands if kind(it.get("clCdNm", "")) == r["요양종별"]]
        if len(cands) == 1:
            it = cands[0]
            wide.loc[i, ["주소", "전화번호", "경도", "위도"]] = [it["addr"], it.get("telno") or "", str(it["XPos"]), str(it["YPos"])]
            n += 1
    print(f"  기관 위치 이름으로 추가 연결: {n}곳 → 합계 {int((wide['경도'] != '').sum())}/{len(wide)}곳")


def load_institutions(m):
    zpath = os.path.join(ROOT, "pdata", bm.F_EQUIP_DETAIL)
    with zipfile.ZipFile(zpath) as z:
        name = [i.filename for i in z.infolist() if i.filename.lower().endswith(".csv")][0]
        df = pd.read_csv(z.open(name), encoding="cp949", dtype=str,
                         usecols=["암호화된 요양기호", "요양기관명", "요양종별", "시도명", "시군구명", "장비대분류코드", "장비수"])
    code2key = {c: k for k, (_, _, c) in EQUIP.items()}
    df = df[df["장비대분류코드"].isin(code2key)].copy()
    df["장비수"] = pd.to_numeric(df["장비수"], errors="coerce").fillna(0)
    df["key"] = df["장비대분류코드"].map(code2key)
    df["시도"] = df["시도명"].map(bm.SIDO_SHORT)
    base = m[["시도", "시군구"]].copy()
    matcher = bm.Matcher(base)
    df["시군구"] = [matcher(s, n) for s, n in zip(df["시도"], df["시군구명"])]
    df = df[df["시군구"].notna()]
    wide = df.pivot_table(index=["시도", "시군구", "암호화된 요양기호", "요양기관명", "요양종별"], columns="key",
                          values="장비수", aggfunc="sum", fill_value=0).reset_index()
    for k in EQUIP:
        if k not in wide:
            wide[k] = 0
    # 기관 상세정보(06 스크립트, API) — 있으면 응급실·진료시간 붙임
    detail_path = os.path.join(ROOT, "pdata", "기관상세_응급실_진료시간.csv")
    if USE_ER_DETAIL and os.path.exists(detail_path):
        det = pd.read_csv(detail_path, encoding="utf-8-sig", dtype=str).fillna("")
        det = det.drop(columns=["요양기관명", "요양종별"]).drop_duplicates("암호화된 요양기호")
        wide = wide.merge(det, how="left", on="암호화된 요양기호").fillna("")
        print(f"  기관 상세정보 연결: {int((wide.get('응급실_주간', '') != '').sum())}/{len(wide)}곳")
    # 기관 위치·주소(07 스크립트, API) — 있으면 주소·전화·좌표 붙임
    loc_path = os.path.join(ROOT, "pdata", "기관위치_주소.csv")
    if os.path.exists(loc_path):
        loc = pd.read_csv(loc_path, encoding="utf-8-sig", dtype=str).fillna("")
        loc = loc.drop(columns=["요양기관명", "요양종별"]).drop_duplicates("암호화된 요양기호")
        wide = wide.merge(loc, how="left", on="암호화된 요양기호").fillna("")
        print(f"  기관 위치 연결: {int((wide.get('경도', '') != '').sum())}/{len(wide)}곳")
        fill_location_by_name(wide)
    for c in ["응급실_주간", "응급실_야간", "진료시간_평일", "진료시간_토요일", "평일야간진료", "주소", "전화번호", "경도", "위도"]:
        if c not in wide:
            wide[c] = ""

    def er(r):
        d, n = r["응급실_주간"] == "Y", r["응급실_야간"] == "Y"
        return "주간·야간" if d and n else "주간" if d else "야간" if n else ("없음" if r["응급실_주간"] else "")

    order = {"상급종합병원": 0, "종합병원": 1, "병원": 2, "요양병원": 3, "정신병원": 4, "한방병원": 5, "의원": 6}
    wide["o"] = wide["요양종별"].map(order).fillna(9)
    wide["tot"] = wide[list(EQUIP)].sum(axis=1)
    wide = wide.sort_values(["o", "tot"], ascending=[True, False])
    key2id = dict(zip(zip(m["시도"], m["시군구"]), m["id"]))
    out = {}
    for (s, g), grp in wide.groupby(["시도", "시군구"], sort=False):
        out[key2id[(s, g)]] = [[r["요양기관명"], r["요양종별"]] + [int(r[k]) for k in EQUIP]
                               + [er(r), r["진료시간_평일"], r["진료시간_토요일"], r["평일야간진료"],
                                  r["주소"], r["전화번호"], r["경도"], r["위도"]]   # [9]주소 [10]전화 [11]경도 [12]위도
                               for _, r in grp.iterrows()]
    # 검증: 기관 합계 = 마스터 합계
    for k, (label, col, _) in EQUIP.items():
        tot = sum(row[2 + list(EQUIP).index(k)] for rows in out.values() for row in rows)
        print(f"  기관 목록 {label}: {tot}대 (통계표 {int(m[col].sum())}대)")
    return out


# ---------------------------------------------------------------- 지도 (SVG path)
def simplify(pts, tol):
    """Douglas-Peucker."""
    if len(pts) < 3:
        return pts
    a, b = np.array(pts[0]), np.array(pts[-1])
    ab = b - a
    n = np.hypot(*ab)
    P = np.array(pts[1:-1])
    if n == 0:
        d = np.hypot(*(P - a).T)
    else:
        d = np.abs(ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])) / n
    i = int(np.argmax(d))
    if d[i] > tol:
        return simplify(pts[:i + 2], tol)[:-1] + simplify(pts[i + 1:], tol)
    return [pts[0], pts[-1]]


def centroids(m):
    """시군구 중심점(가장 큰 조각의 꼭짓점 평균, 위경도). 가까운 보유 지역 거리 계산용."""
    with open(os.path.join(ROOT, "pdata", "geo", "sigungu_226.geojson"), encoding="utf-8") as f:
        gj = json.load(f)
    name2id = dict(zip(m["지역명"], m["id"]))
    out = {}
    for ft in gj["features"]:
        rid = name2id.get(ft["properties"]["지역명"])
        if rid is None:
            continue
        g = ft["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        ring = max((p[0] for p in polys), key=len)
        out[rid] = (sum(p[1] for p in ring) / len(ring), sum(p[0] for p in ring) / len(ring))
    return out


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def nearest_holders(m, cen):
    """장비가 0대인 지역 → 그 장비를 가진 가장 가까운 시군구(중심점 직선거리)."""
    out = {}
    for key, (_, col, _) in EQUIP.items():
        have = [r["id"] for _, r in m.iterrows() if r[col] > 0 and r["id"] in cen]
        for _, r in m.iterrows():
            if r[col] > 0 or r["id"] not in cen:
                continue
            best = min(have, key=lambda h: km(cen[r["id"]], cen[h]))
            out[(r["id"], key)] = {"id": best, "km": round(km(cen[r["id"]], cen[best]))}
    return out


def load_map(m):
    with open(os.path.join(ROOT, "pdata", "geo", "sigungu_226.geojson"), encoding="utf-8") as f:
        gj = json.load(f)
    name2id = dict(zip(m["지역명"], m["id"]))
    lat0 = math.radians(36.0)
    W = 1000

    def proj(lon, lat):
        return lon * math.cos(lat0), -lat

    xs, ys = [], []
    for ft in gj["features"]:
        g = ft["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            for lon, lat in poly[0]:
                x, y = proj(lon, lat)
                xs.append(x)
                ys.append(y)
    x0, y0 = min(xs), min(ys)
    s = W / (max(xs) - x0)
    H = (max(ys) - y0) * s
    paths = {}
    for ft in gj["features"]:
        rid = name2id.get(ft["properties"]["지역명"])
        if rid is None:
            continue
        g = ft["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        d = []
        for poly in polys:
            ring = [((proj(*p)[0] - x0) * s, (proj(*p)[1] - y0) * s) for p in poly[0]]
            ring = simplify(ring, 0.6)
            if len(ring) < 4:
                continue
            d.append("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in ring) + "Z")
        paths[rid] = "".join(d)
    def to_xy(lon, lat):   # 위경도 → 지도 좌표 (기관 위치 점 찍기용)
        x, y = proj(lon, lat)
        return round((x - x0) * s, 2), round((y - y0) * s, 2)

    return {"w": W, "h": round(H, 1), "paths": paths}, to_xy


# ---------------------------------------------------------------- 가설 요약
def load_hypotheses():
    if not os.path.isdir(HYP_DIR):
        return None
    rd = lambda n: pd.read_csv(os.path.join(HYP_DIR, n), encoding="utf-8-sig")
    h1, h1c, h2 = rd("H1_lr_test.csv"), rd("H1_infra_coef.csv"), rd("H2_inequality.csv")
    h3, h4 = rd("H3_interaction_lr.csv"), rd("H4_bootstrap.csv")
    out = {"h1": [], "h1coef": [], "h2": [], "h3": [], "h4": [], "summary": []}
    sp = importlib.util.spec_from_file_location("hyp", os.path.join(ROOT, "src", "04_hypothesis_tests.py"))
    hyp = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(hyp)
    out["definitions"], out["limits"] = hyp.DEFINITIONS, hyp.LIMITS
    for _, r in rd("summary.csv").iterrows():
        out["summary"].append({"id": r["가설"], "text": r["가설문장"], "verdict": r["결과"], "plain": r["쉬운 해석"]})
    for _, r in h1.iterrows():
        out["h1"].append({"eq": r["장비"], "lr": rnd(r["LR_chi2"], 1), "df": int(r["df"]), "p": float(r["p값"])})
    for _, r in h1c.iterrows():
        out["h1coef"].append({"eq": r["장비"], "var": r["변수"], "irr": rnd(r["IRR"], 3), "p": float(r["p값"])})
    for eq in h2["장비"].unique():
        g = h2[h2["장비"] == eq].set_index(["지표", "비교"])
        out["h2"].append({"eq": eq,
                          "giniA": rnd(g.loc[("Gini", "A_인구10만당"), "값"], 3),
                          "giniB": rnd(g.loc[("Gini", "B_실제/기대(M2인프라)"), "값"], 3),
                          "lo": rnd(g.loc[("Gini", "차이 B-A"), "CI_하한"], 3),
                          "hi": rnd(g.loc[("Gini", "차이 B-A"), "CI_상한"], 3)})
    for _, r in h3.iterrows():
        out["h3"].append({"eq": r["장비"], "test": r["검정"], "p": float(r["p값"])})
    for _, r in h4.iterrows():
        out["h4"].append({"eq": r["장비"], "cmp": r["비교"], "how": r["방식"], "est": rnd(r["추정값"], 3),
                          "lo": rnd(r["CI_하한"], 3), "hi": rnd(r["CI_상한"], 3), "p": float(r["단측p(>0)"])})
    return out


def main():
    m = load_regions()
    print("유사 지역 계산 ...")
    sim = similar_regions(m)
    print("보유 기관 ...")
    inst = load_institutions(m)
    print("지도 ...")
    mp, to_xy = load_map(m)
    for rows in inst.values():
        for row in rows:
            try:
                row[11], row[12] = to_xy(float(row[11]), float(row[12]))
            except (TypeError, ValueError):
                row[11] = row[12] = None
    print("가까운 보유 지역 ...")
    near = nearest_holders(m, centroids(m))

    regions = []
    for _, r in m.iterrows():
        eq = {}
        for k in EQUIP:
            eq[k] = {"n": int(r[f"{k}_n"]), "per100k": rnd(r[f"{k}_per100k"]), "pct": rnd(r[f"{k}_pct"], 0),
                     "exp": rnd(r[f"{k}_exp"], 3), "expM1": rnd(r[f"{k}_expM1"], 1),
                     "ratio": rnd(r[f"{k}_ratio"]), "verdict": r[f"{k}_verdict"],
                     "pLow": rnd(r[f"{k}_pLow"], 4), "pHigh": rnd(r[f"{k}_pHigh"], 4),
                     "agreeLow": int(r[f"{k}_agreeLow"]), "agreeHigh": int(r[f"{k}_agreeHigh"]),
                     "near": near.get((r["id"], k))}
        regions.append({
            "id": r["id"], "sido": r["시도"], "name": r["시군구"], "full": r["지역명"], "kind": r["시군구유형"],
            "type": r["지역유형"], "capital": int(r["수도권"]), "pop": int(r["인구_총"]),
            "aged": rnd(r["고령인구비율"], 1), "fiscal": rnd(r["재정자립도_개편후"], 1),
            "beds": rnd(r["병상_천명당"], 1), "hosp": int(r["종합병원급_수"]),
            "docs": rnd(r["인구1천당_의사"], 2), "eq": eq, "similar": sim[r["id"]],
        })

    def avg(df):
        return {k: rnd(df[EQUIP[k][1]].sum() / df["인구_총"].sum() * 1e5) for k in EQUIP}

    def group(df):
        return {"pop": int(df["인구_총"].sum()), "regions": int(len(df)),
                **{k: {"n": int(df[EQUIP[k][1]].sum()), "per100k": rnd(df[EQUIP[k][1]].sum() / df["인구_총"].sum() * 1e5),
                       "zero": int((df[EQUIP[k][1]] == 0).sum()), "low": int((df[f"{k}_verdict"] == "과소").sum())}
                   for k in EQUIP}}

    summary = {"national": avg(m), "byType": {t: avg(g) for t, g in m.groupby("지역유형")},
               "all": group(m), "bySido": {s: group(g) for s, g in m.groupby("시도")},
               "typeStats": {t: group(g) for t, g in m.groupby("지역유형")},
               "counts": {k: {v: int((m[f"{k}_verdict"] == v).sum()) for v in ["과소", "적정범위", "과잉"]}
                          for k in EQUIP}}
    # 시뮬레이션용: 주 모형(M2)의 음이항 과산포 alpha (웹에서 '장비 n대 추가 시 판정' 재계산)
    coef = pd.read_csv(os.path.join(RES_DIR, "coefficients.csv"), encoding="utf-8-sig")
    coef = coef[(coef["변수"] == "[alpha]") & (coef["사양"] == "M2_인프라")].set_index("장비")["계수"]
    alpha = {k: float(coef[v[0]]) for k, v in EQUIP.items()}

    data = {"equip": {k: v[0] for k, v in EQUIP.items()}, "alpha": alpha, "regions": regions, "institutions": inst,
            "map": mp, "summary": summary, "hyp": load_hypotheses()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("window.APP_DATA = ")
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    print(f"완료 → {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
