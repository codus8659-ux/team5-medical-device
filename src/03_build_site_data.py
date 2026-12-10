"""웹사이트(site/)용 데이터 생성.

입력
- data/processed/master_sigungu_226.csv       (01_build_master.py)
- outputs/expected_model/residuals_*.csv       (02_expected_equipment_model.py)
- pdata/geo/sigungu_226.geojson                (01b_build_boundary.py)
- pdata/추가변수_시군구.csv                      (01c_build_beds.py, 병상 수)

출력
- site/data/regions.json   : 시군구 226개 레코드 배열 (지표 + 기대 모델 + 인접 시군구)
- site/data/sigungu.json: 지도용 간소화 경계 (속성: code)
- site/data/meta.json   : 자료 기준 시점, 가설 1(모형 비교·계수), 가설 2(불평등도·부트스트랩)

실행: python src/03_build_site_data.py
"""
import json
import math
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import stats

SEED = 20261210
N_BOOT = 2000
# 자료 기준 시점 (원자료 표의 머리행으로 확인)
DATA_DATES = [
    {"name": "의료장비 현황(시군구별)", "src": "건강보험심사평가원", "as_of": "2025년 4분기"},
    {"name": "의료장비 상세 현황(기관별)", "src": "건강보험심사평가원", "as_of": "2025-12-31"},
    {"name": "종별 요양기관 현황", "src": "건강보험심사평가원", "as_of": "2025년 4분기"},
    {"name": "의료인력 현황(의사·전문의)", "src": "건강보험심사평가원", "as_of": "2025년 4분기"},
    {"name": "5세 연령별 주민등록인구", "src": "행정안전부", "as_of": "2025년 12월"},
    {"name": "재정자립도", "src": "행정안전부 지방재정", "as_of": "2025 회계연도"},
    {"name": "시군구 경계", "src": "vuski/admdongkor 행정동 경계", "as_of": "2025-12-31"},
]
INFRA_VARS = {"log1p_종합병원급_수": "종합병원급 수", "log_병원밀도": "병원 밀도", "log_의원밀도": "의원 밀도",
              "인구1천당_병상": "인구 1천 명당 병상"}


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() > 0 else float("nan")


def cv(x):
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / x.mean())


def staffed_rate(m, cut_q):
    """인력 보정 장비 수(인구 10만 명당): 장비 1대당 전문의가 기준(분위수 cut_q)에 못 미치면 그 비율만큼 할인."""
    eq = m["장비_CT_MRI"].astype(float)
    per = m["전문의_총"] / eq.where(eq > 0)
    if cut_q is None:
        factor = pd.Series(1.0, index=m.index)
    else:
        ref = per.quantile(cut_q)
        factor = (per / ref).clip(upper=1).fillna(0)
    return eq * factor / m["인구_총"] * 1e5, factor


def inequality(m):
    """가설 2: 지표 A(인구 대비 장비)와 지표 B(인력 보정)의 지니·변이계수, 차이의 부트스트랩 95% CI."""
    a = (m["장비_CT_MRI"] / m["인구_총"] * 1e5).to_numpy()
    rng = np.random.default_rng(SEED)
    out = []
    for label, q in (("중앙값 기준", 0.5), ("하위 25% 기준", 0.25)):
        b = staffed_rate(m, q)[0].to_numpy()
        idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
        dg = np.array([gini(b[i]) - gini(a[i]) for i in idx])
        dc = np.array([cv(b[i]) - cv(a[i]) for i in idx])
        out.append({
            "label": label,
            "gini_a": round(gini(a), 3), "gini_b": round(gini(b), 3),
            "gini_diff_ci": [round(float(v), 3) for v in np.percentile(dg, [2.5, 97.5])],
            "cv_a": round(cv(a), 3), "cv_b": round(cv(b), 3),
            "cv_diff_ci": [round(float(v), 3) for v in np.percentile(dc, [2.5, 97.5])],
        })
    return out


def model_tests():
    """가설 1: 음이항 M1(수요) 대 M2(+인프라) 우도비 검정과 M2 인프라 변수 IRR."""
    d = os.path.join(ROOT, "outputs", "expected_model")
    comp = pd.read_csv(os.path.join(d, "model_comparison.csv"))
    coef = pd.read_csv(os.path.join(d, "coefficients.csv"))
    out = []
    for key, name in MODELS.items():
        aic = comp[comp["장비"] == name].groupby("사양")["AIC_음이항"].first()
        k = coef[coef["장비"] == name].groupby("사양").size()   # 계수 + alpha
        k1, k2 = int(k["M1_수요"]), int(k["M2_인프라"])
        lr = 2 * (k2 - k1) + aic["M1_수요"] - aic["M2_인프라"]  # AIC = 2k - 2LL
        c2 = coef[(coef["장비"] == name) & (coef["사양"] == "M2_인프라") & coef["변수"].isin(INFRA_VARS)]
        out.append({
            "eq": key,
            "aic": {s: round(float(aic[s]), 1) for s in ("M1_수요", "M2_인프라", "M3_인력")},
            "lr": round(float(lr), 1), "df": k2 - k1, "p": float(stats.chi2.sf(lr, k2 - k1)),
            "irr": [{"var": INFRA_VARS[r["변수"]], "irr": round(r["IRR"], 3), "lo": round(r["IRR_하한"], 3),
                     "hi": round(r["IRR_상한"], 3), "p": float(r["p값"])} for _, r in c2.iterrows()],
        })
    return out, coef


def m1_verdict(r, alpha):
    """수요 기준(M1) 음이항 기대분포로 과소·과잉 판정."""
    mu, y = r["기대_M1수요"], r["실제"]
    n = 1 / alpha
    p = n / (n + mu)
    lo, hi = stats.nbinom.cdf(y, n, p), stats.nbinom.sf(y - 1, n, p)
    return mu, lo, hi, ("과소" if lo < 0.05 else "과잉" if hi < 0.05 else "적정범위")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "site", "data")
# 분석 장비: CT, MRI(진단), 유방촬영(검진). 합계 지표는 CT+MRI만 쓴다(유방촬영은 수요층이 달라 따로 본다).
MODELS = {"CT": "CT", "MRI": "MRI", "MAMMO": "유방촬영"}


def num(v, nd=2):
    """NaN → None, 그 외 반올림한 숫자."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    v = float(v)
    return int(v) if nd == 0 else round(v, nd)


def main():
    os.makedirs(OUT, exist_ok=True)
    m = pd.read_csv(os.path.join(ROOT, "data", "processed", "master_sigungu_226.csv"))
    m["지역명"] = m["시도"] + " " + m["시군구"]
    m["장비_CT_MRI"] = m["장비_전산화단층촬영장치"] + m["장비_자기공명영상진단기"]
    beds = pd.read_csv(os.path.join(ROOT, "pdata", "추가변수_시군구.csv"))
    m = m.merge(beds[["시도", "시군구", "병상수"]], on=["시도", "시군구"], how="left")
    if m["병상수"].isna().any():
        raise SystemExit("병상 미매칭: " + ", ".join(m.loc[m["병상수"].isna(), "지역명"]))

    res = {}
    for key, fname in MODELS.items():
        r = pd.read_csv(os.path.join(ROOT, "outputs", "expected_model", f"residuals_{fname}.csv"))
        res[key] = r.set_index("자치단체코드")

    g = gpd.read_file(os.path.join(ROOT, "pdata", "geo", "sigungu_226.geojson"))
    name2code = dict(zip(m["지역명"], m["자치단체코드"]))
    g["code"] = g["지역명"].map(name2code)
    miss = g[g["code"].isna()]["지역명"].tolist()
    if miss:
        raise SystemExit(f"경계-마스터 미매칭: {miss}")
    g["code"] = g["code"].astype(int)

    # 인접 시군구: 경계가 맞닿은 곳 (50m 허용). 섬처럼 맞닿은 곳이 없으면 중심점 기준 가까운 3곳.
    gp = g.to_crs(5179)
    buf = gp.geometry.buffer(50)
    sidx = gp.sindex
    cent = gp.geometry.centroid
    neighbors = {}
    for i, row in gp.iterrows():
        cand = sidx.query(buf.iloc[i], predicate="intersects")
        nb = [int(gp.iloc[j]["code"]) for j in cand if j != i]
        kind = "touch"
        if not nb:
            d = cent.distance(cent.iloc[i]).drop(i).nsmallest(3)
            nb = [int(gp.loc[j, "code"]) for j in d.index]
            kind = "nearest"
        neighbors[int(row["code"])] = (sorted(nb), kind)

    # 지도용 경계 간소화: 0.5km² 미만 작은 섬은 빼고(시군구마다 가장 큰 조각은 유지),
    # 공유 경계를 함께 줄여 이웃 사이에 틈이 생기지 않게 함
    parts = gp[["code", "geometry"]].explode(index_parts=False)
    parts["a"] = parts.geometry.area
    keep = (parts["a"] >= 5e5) | (parts["a"] == parts.groupby("code")["a"].transform("max"))
    trimmed = parts[keep].dissolve(by="code").reindex(gp["code"]).geometry.values
    try:
        simp = shapely.coverage_simplify(trimmed, tolerance=500)
    except Exception:
        simp = shapely.simplify(trimmed, 500, preserve_topology=True)
    gs = gpd.GeoDataFrame({"code": g["code"]}, geometry=simp, crs=5179).to_crs(4326)
    gs["geometry"] = shapely.set_precision(gs.geometry.values, 0.0005)
    gs.to_file(os.path.join(OUT, "sigungu.json"), driver="GeoJSON", COORDINATE_PRECISION=4)

    tests, coef = model_tests()
    alpha_m1 = {k: float(coef[(coef["장비"] == n) & (coef["사양"] == "M1_수요") & (coef["변수"] == "[alpha]")]["계수"].iloc[0])
                for k, n in MODELS.items()}
    staffed, factor = staffed_rate(m, 0.5)
    m["staffed_p"], m["staff_factor"] = staffed, factor

    recs = []
    for _, x in m.iterrows():
        code = int(x["자치단체코드"])
        pop = x["인구_총"]

        rec = {
            "code": code,
            "sido": x["시도"],
            "name": x["시군구"],
            "full": x["지역명"],
            "kind": x["시군구유형"],
            "type": x["지역유형"],
            "capital": int(x["수도권"]),
            "pop": num(pop, 0),
            "old65": num(x["고령인구비율"], 1),
            "old75": num(x["후기고령인구비율"], 1),
            "ct": num(x["장비_전산화단층촬영장치"], 0),
            "mri": num(x["장비_자기공명영상진단기"], 0),
            "mammo": num(x["장비_유방촬영용장치"], 0),
            "ctmri": num(x["장비_CT_MRI"], 0),
            "ct_p": num(x["인구10만당_CT"]),
            "mri_p": num(x["인구10만당_MRI"]),
            "mammo_p": num(x["장비_유방촬영용장치"] / pop * 1e5),
            "ctmri_p": num(x["장비_CT_MRI"] / pop * 1e5),
            "beds_p": num(x["병상수"] / pop * 1e3, 1),
            "doc": num(x["의사_총"], 0),
            "spec": num(x["전문의_총"], 0),
            "doc_p": num(x["인구1천당_의사"]),
            "spec_p": num(x["인구10만당_전문의"], 1),
            "spec_gen_share": num(x["전문의_종합병원급비중"], 1),
            "gen": num(x["종합병원급_수"], 0),
            "tertiary": num(x["기관_상급종합병원"], 0),
            "hosp": num(x["병원_수"], 0),
            "clinic": num(x["의원_수"], 0),
            "big_ratio": num(x["대형병원비율"]),
            "health_center": int(x["보건의료원_유무"]),
            "fiscal": num(x["재정자립도_개편후"], 1),
            "ct_orgs": num(x["보유기관수_CT"], 0),
            "mri_orgs": num(x["보유기관수_MRI"], 0),
            "hhi_ct": num(x["HHI_CT"], 0),
            "hhi_mri": num(x["HHI_MRI"], 0),
            "cr1_ct": num(x["CR1_CT"], 1),
            "staffed_p": num(x["staffed_p"]),
            "staff_factor": num(x["staff_factor"], 3),
            "nb": neighbors[code][0],
            "nb_kind": neighbors[code][1],
        }
        for key, r in res.items():
            if code not in r.index:
                rec[key] = None
                continue
            y = r.loc[code]
            mu1, lo1, hi1, v1 = m1_verdict(y, alpha_m1[key])
            rec[key] = {
                "exp1": num(mu1, 2),
                "ratio1": num((y["실제"] + 0.5) / (mu1 + 0.5), 3),  # 02와 같은 정의 (0.5 보정)
                "verdict1": v1,
                "p_low1": num(lo1, 4),
                "obs": num(y["실제"], 0),
                "exp": num(y["기대_음이항"], 2),
                "ratio": num(y["비율(실제/기대)"], 3),
                "verdict": y["판정"],
                "p_low": num(y["P(Y<=실제)"], 4),
                "p_high": num(y["P(Y>=실제)"], 4),
                "agree_low": num(y["과소합의(0-3)"], 0),
                "agree_high": num(y["과잉합의(0-3)"], 0),
            }
        recs.append(rec)

    with open(os.path.join(OUT, "regions.json"), "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n]\n")

    meta = {"dates": DATA_DATES, "h1": tests, "h2": inequality(m), "n_boot": N_BOOT,
            "excluded": "세종특별자치시, 제주시, 서귀포시"}
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    kinds = pd.Series([v[1] for v in neighbors.values()]).value_counts().to_dict()
    print(f"regions.json {len(recs)}개, 인접 판정 {kinds}")
    for k in MODELS:
        vc = pd.Series([r[k]["verdict1"] for r in recs if r[k]]).value_counts().to_dict()
        print(f"M1 판정 {k}: {vc}")
    print(json.dumps({"h1": [{k: t[k] for k in ("eq", "aic", "lr", "p")} for t in tests], "h2": meta["h2"]}, ensure_ascii=False))
    for fn in ("regions.json", "sigungu.json", "meta.json"):
        print(fn, round(os.path.getsize(os.path.join(OUT, fn)) / 1024, 1), "KB")


if __name__ == "__main__":
    main()
