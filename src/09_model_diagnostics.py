"""모형 진단 (3순위 보완): 02 기대 장비 수 모델과 04 가설 검정의 가정 점검 → outputs/diagnostics/

1) VIF (다중공선성) : 설명변수끼리 너무 비슷해 계수가 불안정해지지 않는가
   - M1 수요 모형, M2 인프라 모형(주 모형) : 226개 시군구 전체
   - H3·H4 4변수(인구·고령·재정자립도·종합병원급 유무) : 전체 + 지역유형별
   - 기준: 10 이상이면 심각, 5~10이면 주의 (일반적 기준)
2) Moran's I (공간 자기상관) : 이웃 시군구끼리 값(잔차)이 비슷하게 몰려 있는가
   - 대상: ① 인구 10만당 대수(원자료) ② M1 잔차 log((실제+0.5)/(M1 기대+0.5)) ③ M2 Pearson 잔차(주 모형)
   - 이웃: 경계가 맞닿은 시군구(queen). 맞닿은 이웃이 없는 섬(울릉군 등)은 가장 가까운 1곳을 이웃으로
     민감도: 중심점 기준 가장 가까운 6곳(kNN 6)
   - 행 표준화 가중치, 무작위 순열 999회로 p값 (seed 고정)
   - 해석: 잔차에 공간 자기상관이 크면 '이웃 지역 효과'가 모형에 빠졌다는 뜻 → 표준오차가 작게 나올 수 있음
3) 0대 지역 점검 (ZINB 필요성) : 장비가 0대인 시군구가 음이항 모형이 예상하는 것보다 많은가
   - 기대 0대 수 = Σ P(Y=0 | 지역별 기대 대수, alpha)  — 02와 같은 음이항(NB2) 적합
   - p값: 적합된 음이항에서 226개 지역을 2,000번 모의 생성해 '0대 지역 수'가 실제 이상/이하인 비율
     (모수적 부트스트랩, 양쪽 각 0.025 기준)
   - 같은 변수로 영과잉 음이항(ZINB, 0대가 될 확률 = 상수)을 적합해 AIC 비교 (AIC가 작을수록 좋음)
   - 전체 + 초고령 농어촌형(0대가 많은 유형)
4) H4 전체 표본 상호작용 : 초고령 농어촌형 81곳만 따로 적합하는 대신, 226곳 전체에서
   4변수 × 지역유형 상호작용 음이항(H3 모형과 같음, 농어촌형을 기준범주로 둠)을 적합해 농어촌형의 기울기를 추정
   - 장점: 과산포(alpha)를 전체 표본에서 함께 추정 → 81곳만 쓸 때보다 안정적
   - 표준화 두 가지: ① 농어촌형 안의 SD (04의 H4와 같은 기준) ② 전국 226곳의 SD
     (②는 '고령 비율 범위가 좁아 고령 효과가 작게 나온다'는 H4 한계를 덜어 낸 비교: 전국 기준 1SD 차이의 효과)
   - 부트스트랩 1,000회(지역유형별로 따로 복원추출해 유형별 표본 수 유지), 04와 같은 대비·단측 p
출력: outputs/diagnostics/vif.csv, moran.csv, zeros.csv, h4_full_sample.csv
실행: python src/09_model_diagnostics.py   (02 실행 후)
"""
import importlib.util
import os
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools import add_constant

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "diagnostics")


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "src", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m02 = load_module("m02", "02_expected_equipment_model.py")

KO = {"log_인구": "인구 규모(log)", "고령인구비율": "고령인구 비율", "재정자립도_개편후": "재정자립도",
      "수도권": "수도권", "자치구": "자치구", "군": "군", "종합병원급_유무": "종합병원급 유무",
      "log1p_종합병원급_수": "종합병원급 수(log)", "log_병원밀도": "병원 밀도(log)",
      "log_의원밀도": "의원 밀도(log)", "인구1천당_병상": "인구 천명당 병상",
      "log_인구밀도": "인구밀도(log)", "인구감소지역": "인구감소지역"}
H34_VARS = ["log_인구", "고령인구비율", "재정자립도_개편후", "종합병원급_유무"]


def vif_table(X, model, group):
    Xc = add_constant(X.astype(float))
    rows = []
    for i, c in enumerate(Xc.columns):
        if c == "const":
            continue
        rows.append({"모형": model, "대상": group, "n": len(X), "변수": KO.get(c, c),
                     "VIF": round(variance_inflation_factor(Xc.values, i), 2)})
    return rows


GEO = os.path.join(ROOT, "pdata", "geo", "sigungu_226.geojson")
RES = os.path.join(ROOT, "outputs", "expected_model", "residuals_{}.csv")
EQS = {"CT": "인구10만당_CT", "MRI": "인구10만당_MRI", "유방촬영": None}


def weights(gdf, kind):
    """행 표준화 공간 가중치 행렬 (n×n). kind = 'queen' | 'knn6'"""
    n = len(gdf)
    g = gdf.to_crs(5179)                                   # 미터 단위 좌표(한국 TM)
    cent = np.c_[g.geometry.centroid.x, g.geometry.centroid.y]
    dist = np.sqrt(((cent[:, None, :] - cent[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    W = np.zeros((n, n))
    if kind == "queen":
        geom = g.geometry.buffer(50)                       # 50m 버퍼: 경계 파일의 미세한 틈 보정
        for i in range(n):
            W[i, geom.intersects(geom.iloc[i]).values] = 1
        np.fill_diagonal(W, 0)
        lonely = np.where(W.sum(1) == 0)[0]
        for i in lonely:                                   # 맞닿은 이웃이 없는 섬 → 가장 가까운 1곳
            W[i, np.argmin(dist[i])] = 1
    else:
        for i in range(n):
            W[i, np.argsort(dist[i])[:6]] = 1
        lonely = np.array([], dtype=int)
    return W / W.sum(1, keepdims=True), [gdf["지역명"].iloc[i] for i in lonely]


def moran(x, W, rng, perm=999):
    z = x - x.mean()
    I = len(x) / W.sum() * (z @ W @ z) / (z @ z)
    sims = np.array([(lambda p: len(x) / W.sum() * (p @ W @ p) / (p @ p))(rng.permutation(z)) for _ in range(perm)])
    p = (np.sum(sims >= I) + 1) / (perm + 1) if I >= sims.mean() else (np.sum(sims <= I) + 1) / (perm + 1)
    return I, sims.mean(), p


def run_moran(df):
    gdf = gpd.read_file(GEO)
    rows, rng = [], np.random.default_rng(20251231)
    Ws = {k: weights(gdf, k) for k in ("queen", "knn6")}
    print("맞닿은 이웃이 없어 최근접 1곳을 이웃으로 둔 지역:", Ws["queen"][1])
    for eq in EQS:
        r = pd.read_csv(RES.format(eq), encoding="utf-8-sig")
        r = gdf[["지역명"]].merge(r, on="지역명", how="left")
        assert r["실제"].notna().all(), "경계와 잔차 파일의 지역명이 맞지 않음"
        vals = {"인구 10만당 대수(원자료)": r["실제"] / r["인구_총"] * 1e5,
                "M1 잔차(수요 모형)": np.log((r["실제"] + 0.5) / (r["기대_M1수요"] + 0.5)),
                "M2 잔차(인프라 모형, 주 모형)": r["Pearson잔차"]}
        for name, v in vals.items():
            for k, (W, _) in Ws.items():
                I, EI, p = moran(v.to_numpy(float), W, rng)
                rows.append({"장비": eq, "대상": name, "이웃 정의": {"queen": "경계 맞닿음", "knn6": "가장 가까운 6곳"}[k],
                             "Moran_I": round(I, 3), "기대값(무작위)": round(EI, 3), "p값(순열 999)": round(p, 3)})
    out = pd.DataFrame(rows)
    out["판단"] = np.where(out["p값(순열 999)"] < 0.05,
                         np.where(out["Moran_I"] > 0, "유의한 군집(이웃끼리 비슷)", "유의한 분산(이웃끼리 반대)"), "공간 패턴 없음")
    out.to_csv(os.path.join(OUT, "moran.csv"), index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


def p_zero(mu, alpha):
    return np.exp(-mu) if alpha <= 1e-5 else (1 + alpha * mu) ** (-1 / alpha)


def fit_zinb(X, y):
    """영과잉 음이항(0대 확률 = 상수). 수렴 실패 시 None."""
    from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP
    Xc = sm.add_constant(X)
    try:
        r = ZeroInflatedNegativeBinomialP(y, Xc, exog_infl=np.ones((len(y), 1)), p=2).fit(disp=0, maxiter=2000, method="bfgs")
        ok = r.mle_retvals.get("converged", False) and np.isfinite(r.llf)
        return r if ok else None
    except Exception:
        return None


def run_zeros(df, specs):
    rng, rows = np.random.default_rng(20251231), []
    rural = (df["지역유형"] == "초고령농어촌형").to_numpy()
    for label, col in m02.TARGETS.items():
        y = df[col].astype(float)
        for spec in ("M1_수요", "M2_인프라"):
            X = df[specs[spec]].astype(float)
            nb = m02.fit_nb(X, y)
            mu, a = m02.predict_glm(nb, X), m02.nb_alpha(nb)
            p0 = p_zero(mu, a)
            # 모수적 부트스트랩: 적합된 음이항에서 0대 지역 수의 분포
            if a <= 1e-5:
                sim = rng.poisson(mu, size=(2000, len(mu)))
            else:
                sim = rng.negative_binomial(1 / a, 1 / (1 + a * mu), size=(2000, len(mu)))
            z = zinb_aic = None
            if spec == "M2_인프라":
                z = fit_zinb(X, y)
            for grp, mask in (("전체", np.ones(len(y), bool)), ("초고령농어촌형", rural)):
                obs = int((y[mask] == 0).sum())
                sim0 = (sim[:, mask] == 0).sum(1)
                rows.append({"장비": label, "모형": spec, "대상": grp, "n": int(mask.sum()),
                             "실제 0대 지역": obs, "모형 기대 0대": round(p0[mask].sum(), 1),
                             "모의 95% 범위": f"{int(np.percentile(sim0, 2.5))}~{int(np.percentile(sim0, 97.5))}",
                             "p값(실제 이상)": round((np.sum(sim0 >= obs) + 1) / 2001, 3),
                             "p값(실제 이하)": round((np.sum(sim0 <= obs) + 1) / 2001, 3),
                             "AIC_음이항": round(nb.aic, 1) if grp == "전체" else None,
                             "AIC_ZINB": (round(z.aic, 1) if z is not None else "수렴 실패") if (spec == "M2_인프라" and grp == "전체") else None})
    out = pd.DataFrame(rows)
    out["판단"] = np.select([out["p값(실제 이상)"] < 0.025, out["p값(실제 이하)"] < 0.025],
                          ["0대가 모형보다 많음(영과잉 의심)", "0대가 모형보다 적음(영과잉 아님)"], "모형 예상 범위 안")
    out.to_csv(os.path.join(OUT, "zeros.csv"), index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


def run_h4_full(df):
    m04 = load_module("m04", "04_hypothesis_tests.py")
    V, RURAL, others = m04.H34_VARS, m04.RURAL, [t for t in m04.TYPES if t != m04.RURAL]

    def design(d):
        X = d[V].astype(float) - df[V].astype(float).mean()        # 전국 평균으로 중심화 (기울기는 불변)
        cols = {v: X[v] for v in V}
        for t in others:                                            # 농어촌형 = 기준범주 → 주효과가 농어촌형 기울기
            dm = (d["지역유형"] == t).astype(float)
            cols[f"유형_{t}"] = dm
            for v in V:
                cols[f"{v}×{t}"] = X[v] * dm
        return pd.DataFrame(cols)

    sd_rural = df.loc[df["지역유형"] == RURAL, V].astype(float).std(ddof=1)
    sd_all = df[V].astype(float).std(ddof=1)
    rng, rows = np.random.default_rng(m04.SEED), []
    groups = [np.where(df["지역유형"].to_numpy() == t)[0] for t in m04.TYPES]
    for label, col in m04.TARGETS.items():
        y = df[col].astype(float)
        r = m04.fit_nb(design(df), y)
        b = r.params[V]
        draws = []
        for _ in range(m04.N_BOOT):
            idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
            bs = df.iloc[idx].reset_index(drop=True)
            if bs.loc[bs["지역유형"] == RURAL, "종합병원급_유무"].nunique() < 2:
                continue
            rb = m04.fit_nb(design(bs), bs[col].astype(float))
            if rb is not None:
                draws.append(rb.params[V])
        draws = pd.DataFrame(draws)
        for sdname, sd in (("농어촌형 안의 SD(04와 같음)", sd_rural), ("전국 SD", sd_all)):
            beta, bd = b * sd, draws * sd
            for a, c in m04.H4_CONTRASTS:
                for kind, fn in [("절대값 차이", np.abs), ("부호 포함 차이", lambda z: z)]:
                    est = fn(beta[a]) - fn(beta[c])
                    s = m04.boot_summary(est, fn(bd[a]) - fn(bd[c]))
                    rows.append({"장비": label, "표준화 기준": sdname, "비교": f"{m04.VAR_KO[a]} − {m04.VAR_KO[c]}",
                                 "방식": kind, "표준화계수_앞": round(beta[a], 3), "표준화계수_뒤": round(beta[c], 3),
                                 "추정값": round(est, 3), "CI_하한": round(s["CI_하한"], 3), "CI_상한": round(s["CI_상한"], 3),
                                 "단측p(>0)": round(s["단측p(>0)"], 3), "유효반복": s["유효반복"],
                                 "판정(α=.05)": "지지" if (est > 0 and s["단측p(>0)"] < 0.05) else "기각",
                                 "모형": m04.family(r)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "h4_full_sample.csv"), index=False, encoding="utf-8-sig")
    print("SD 농어촌형:", sd_rural.round(3).to_dict(), "/ 전국:", sd_all.round(3).to_dict())
    print(out.drop(columns=["유효반복"]).to_string(index=False))


def main():
    os.makedirs(OUT, exist_ok=True)
    df, optional = m02.load_data()          # 02와 같은 변수 변환(log 등)·병상 결합
    specs = m02.build_specs(optional)
    m1, m2 = specs["M1_수요"], specs["M2_인프라"]

    rows = vif_table(df[m1], "M1 수요", "전체")
    rows += vif_table(df[m2], "M2 인프라(주 모형)", "전체")
    rows += vif_table(df[H34_VARS], "H3·H4 4변수", "전체")
    for t in ["대도시형", "지방중소도시형", "초고령농어촌형"]:
        sub = df[df["지역유형"] == t]
        rows += vif_table(sub[H34_VARS], "H3·H4 4변수", t)
    out = pd.DataFrame(rows)
    out["판단"] = np.select([out["VIF"] >= 10, out["VIF"] >= 5], ["심각(≥10)", "주의(5~10)"], "문제 없음(<5)")
    out.to_csv(os.path.join(OUT, "vif.csv"), index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    print()
    run_moran(df)
    print()
    run_zeros(df, specs)
    print()
    run_h4_full(df)


if __name__ == "__main__":
    main()
