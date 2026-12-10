"""가설 1~4 검정

입력: data/processed/master_sigungu_226.csv (src/01_build_master.py 결과)
      변수 정의·모형 사양은 src/02_expected_equipment_model.py 의 load_data / build_specs 재사용
대상 장비: CT, MRI, 유방촬영 (연구 설계서 기준)

가설
  H1 의료 인프라 수준이 높은 지역일수록, 인구 규모·고령화 등 수요 요인을 통제한 후에도
     장비 보유량이 유의하게 많다.
     → 음이항 M1(수요) vs M2(M1 + 인프라) 우도비(LR) 검정 + 인프라 변수 IRR
  H2 지니계수·변이계수는 '인구 대비 보유량' 기준보다 '인프라 여건 반영' 기준에서 더 크다.
     → 기준 A: 인구 10만명당 대수
       기준 B: 실제/기대(M2 인프라 모형)   ← 주 비교
       기준 C: 실제/기대(M1 수요 모형)     ← 참고
       지역 단위 부트스트랩(모형 재적합 포함)으로 차이(B-A, C-A)의 95% CI와 단측 p
  H3 인구 규모·고령인구 비율·재정자립도·종합병원급 유무의 효과는 지역 유형에 따라 다르다.
     → 음이항: 4개 변수 + 지역유형 더미 (+ 4개 변수 × 지역유형 상호작용) LR 검정 (전체, 변수별)
  H4 초고령 농어촌형에서 재정자립도·종합병원급 유무의 표준화 계수 > 고령인구 비율의 표준화 계수
     → 농어촌형(81개)만으로 음이항, 표준화 계수 = 계수 × 표준편차(x)
       |β| 차이를 부트스트랩해 95% CI와 단측 p

출력: outputs/hypothesis/
  H1_lr_test.csv, H1_infra_coef.csv, H2_inequality.csv, H3_interaction_lr.csv,
  H3_by_type_coef.csv, H4_std_coef.csv, H4_bootstrap.csv, report.md
실행: .venv\\Scripts\\python.exe src/04_hypothesis_tests.py
"""
import importlib.util
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "hypothesis")

_spec = importlib.util.spec_from_file_location(
    "expected_model", os.path.join(ROOT, "src", "02_expected_equipment_model.py"))
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)

SEED = 42
N_BOOT = 1000
TARGETS = {
    "CT": "장비_전산화단층촬영장치",
    "MRI": "장비_자기공명영상진단기",
    "유방촬영": "장비_유방촬영용장치",
}
TYPES = ["대도시형", "지방중소도시형", "초고령농어촌형"]   # 첫 번째가 기준범주
RURAL = "초고령농어촌형"
H34_VARS = ["log_인구", "고령인구비율", "재정자립도_개편후", "종합병원급_유무"]
VAR_KO = {"log_인구": "인구 규모(log)", "고령인구비율": "고령인구 비율", "재정자립도_개편후": "재정자립도",
          "종합병원급_유무": "종합병원급 유무"}


# ---------------------------------------------------------------- 공통
FALLBACKS = {"포아송대체": 0, "실패": 0}


def fit_nb(X, y):
    """NB2 적합. 과산포가 없어 alpha가 0 경계로 가며 수렴하지 않으면 포아송 GLM(= NB alpha→0)으로 대체.
    둘 다 실패하면 None."""
    Xc = sm.add_constant(X, has_constant="add")
    try:
        res = sm.NegativeBinomial(y, Xc, loglike_method="nb2").fit(disp=0, maxiter=500)
        if np.isfinite(res.llf) and res.mle_retvals.get("converged", True) and np.all(np.isfinite(res.bse)):
            return res
    except Exception:
        pass
    try:
        res = sm.GLM(y, Xc, family=sm.families.Poisson()).fit()
        if np.isfinite(res.llf):
            FALLBACKS["포아송대체"] += 1
            return res
    except Exception:
        pass
    FALLBACKS["실패"] += 1
    return None


def n_coef(res):
    return sum(1 for k in res.params.index if k != "alpha")


def lr_test(small, big):
    """중첩 모형 LR 검정. 자유도는 alpha를 제외한 회귀계수 개수 차이."""
    stat = max(2 * (big.llf - small.llf), 0.0)
    df = n_coef(big) - n_coef(small)
    return stat, df, stats.chi2.sf(stat, df)


def family(res):
    return "포아송" if "alpha" not in res.params.index else "음이항"


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if x.sum() == 0:
        return np.nan
    return (2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())) - (n + 1) / n


def cv(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / x.mean()


def boot_summary(est, draws, alt="greater"):
    """draws: 부트스트랩 분포. alt='greater'면 H: 값>0 의 단측 p = P(draw<=0)."""
    draws = np.asarray(draws)
    draws = draws[np.isfinite(draws)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = np.mean(draws <= 0) if alt == "greater" else np.mean(draws >= 0)
    return {"추정값": est, "CI_하한": lo, "CI_상한": hi, "단측p(>0)": max(p, 1 / len(draws)),
            "유효반복": len(draws)}


def md_table(df, floatfmt="{:.3f}"):
    def f(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return ""
            return "<0.001" if 0 < abs(v) < 0.001 else floatfmt.format(v)
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f(r[c]) for c in cols) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- H1
def run_h1(df, specs):
    m1, m2 = specs["M1_수요"], specs["M2_인프라"]
    infra = [v for v in m2 if v not in m1]
    lr_rows, coef_rows = [], []
    for label, col in TARGETS.items():
        y = df[col].astype(float)
        r1, r2 = fit_nb(df[m1].astype(float), y), fit_nb(df[m2].astype(float), y)
        stat, d, p = lr_test(r1, r2)
        wald = r2.wald_test(" = 0, ".join(infra) + " = 0", scalar=True)
        lr_rows.append({"장비": label, "LR_chi2": stat, "df": d, "p값": p,
                        "Wald_chi2": float(wald.statistic), "Wald_p": float(wald.pvalue),
                        "AIC_M1": r1.aic, "AIC_M2": r2.aic, "판정(α=.05)": "지지" if p < 0.05 else "기각"})
        for v in infra:
            b, se = r2.params[v], r2.bse[v]
            coef_rows.append({"장비": label, "변수": v, "IRR": np.exp(b), "IRR_하한": np.exp(b - 1.96 * se),
                              "IRR_상한": np.exp(b + 1.96 * se), "p값": r2.pvalues[v]})
    return pd.DataFrame(lr_rows), pd.DataFrame(coef_rows)


# ---------------------------------------------------------------- H2
def inequality_bases(d, specs, col):
    """세 기준의 지역별 값. 모형 적합 실패 시 None."""
    y = d[col].astype(float).values
    r1 = fit_nb(d[specs["M1_수요"]].astype(float), y)
    r2 = fit_nb(d[specs["M2_인프라"]].astype(float), y)
    if r1 is None or r2 is None:
        return None
    mu1 = em.predict_glm(r1, d[specs["M1_수요"]].astype(float))
    mu2 = em.predict_glm(r2, d[specs["M2_인프라"]].astype(float))
    # 실제/기대는 02와 같은 (y+0.5)/(mu+0.5): 기대가 0에 가까운 지역(예: 울릉군 CT 기대 0.03대)의 비율 폭주 방지
    return {"A_인구10만당": y / d["인구_총"].values * 1e5,
            "B_실제/기대(M2인프라)": (y + 0.5) / (mu2 + 0.5),
            "C_실제/기대(M1수요)": (y + 0.5) / (mu1 + 0.5)}


def ineq_stats(bases):
    out = {}
    for k, v in bases.items():
        out[("Gini", k)] = gini(v)
        out[("CV", k)] = cv(v)
    return out


def run_h2(df, specs, rng):
    rows = []
    n = len(df)
    for label, col in TARGETS.items():
        point = ineq_stats(inequality_bases(df, specs, col))
        boots = []
        for _ in range(N_BOOT):
            b = inequality_bases(df.iloc[rng.integers(0, n, n)].reset_index(drop=True), specs, col)
            if b is not None:
                boots.append(ineq_stats(b))
        boots = pd.DataFrame(boots)
        for metric in ["Gini", "CV"]:
            for k in ["A_인구10만당", "B_실제/기대(M2인프라)", "C_실제/기대(M1수요)"]:
                rows.append({"장비": label, "지표": metric, "비교": k, "값": point[(metric, k)]})
            for k, tag in [("B_실제/기대(M2인프라)", "B-A"), ("C_실제/기대(M1수요)", "C-A")]:
                est = point[(metric, k)] - point[(metric, "A_인구10만당")]
                draws = boots[(metric, k)] - boots[(metric, "A_인구10만당")]
                s = boot_summary(est, draws)
                rows.append({"장비": label, "지표": metric, "비교": f"차이 {tag}", "값": est,
                             "CI_하한": s["CI_하한"], "CI_상한": s["CI_상한"], "단측p(>0)": s["단측p(>0)"],
                             "유효반복": s["유효반복"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- H3
def h3_design(df):
    X = df[H34_VARS].astype(float).copy()
    X = X - X.mean()                       # 중심화: 주효과 해석·수치 안정 (LR 검정값은 불변)
    dummies = pd.DataFrame({f"유형_{t}": (df["지역유형"] == t).astype(float) for t in TYPES[1:]})
    inter = {}
    for v in H34_VARS:
        for t in TYPES[1:]:
            inter[f"{v}×{t}"] = X[v] * dummies[f"유형_{t}"]
    return pd.concat([X, dummies], axis=1), pd.DataFrame(inter)


def run_h3(df):
    base, inter = h3_design(df)
    lr_rows, coef_rows = [], []
    for label, col in TARGETS.items():
        y = df[col].astype(float)
        r0 = fit_nb(base, y)
        rf = fit_nb(pd.concat([base, inter], axis=1), y)
        stat, d, p = lr_test(r0, rf)
        lr_rows.append({"장비": label, "검정": "상호작용 전체", "LR_chi2": stat, "df": d, "p값": p})
        for v in H34_VARS:
            keep = [c for c in inter if not c.startswith(v + "×")]
            rr = fit_nb(pd.concat([base, inter[keep]], axis=1), y)
            stat, d, p = lr_test(rr, rf)
            lr_rows.append({"장비": label, "검정": f"{VAR_KO[v]} × 지역유형", "LR_chi2": stat, "df": d, "p값": p})
        # 유형별 분리 적합 (해석용)
        for t in TYPES:
            sub = df[df["지역유형"] == t]
            r = fit_nb(sub[H34_VARS].astype(float), sub[col].astype(float))
            for v in H34_VARS:
                coef_rows.append({"장비": label, "지역유형": t, "n": len(sub),
                                  "모형": family(r) if r is not None else "실패", "변수": VAR_KO[v],
                                  "IRR": np.exp(r.params[v]) if r is not None else np.nan,
                                  "p값": r.pvalues[v] if r is not None else np.nan})
    lr = pd.DataFrame(lr_rows)
    lr["판정(α=.05)"] = np.where(lr["p값"] < 0.05, "유의", "비유의")
    return lr, pd.DataFrame(coef_rows)


# ---------------------------------------------------------------- H4
def std_coefs(sub, col):
    X = sub[H34_VARS].astype(float)
    r = fit_nb(X, sub[col].astype(float))
    if r is None:
        return None, None
    sd = X.std(ddof=1)
    return {v: r.params[v] * sd[v] for v in H34_VARS}, r


H4_CONTRASTS = [("재정자립도_개편후", "고령인구비율"), ("종합병원급_유무", "고령인구비율")]


def run_h4(df, rng):
    sub = df[df["지역유형"] == RURAL].reset_index(drop=True)
    n = len(sub)
    coef_rows, boot_rows = [], []
    for label, col in TARGETS.items():
        beta, r = std_coefs(sub, col)
        for v in H34_VARS:
            coef_rows.append({"장비": label, "모형": family(r), "변수": VAR_KO[v], "계수": r.params[v],
                              "SD(x)": sub[v].std(ddof=1),
                              "표준화계수": beta[v], "표준화계수_절대값": abs(beta[v]), "p값": r.pvalues[v]})
        draws = []
        for _ in range(N_BOOT):
            bs = sub.iloc[rng.integers(0, n, n)].reset_index(drop=True)
            if bs["종합병원급_유무"].nunique() < 2:
                continue
            b, _ = std_coefs(bs, col)
            if b is not None:
                draws.append(b)
        draws = pd.DataFrame(draws)
        for a, c in H4_CONTRASTS:
            for kind, fn in [("절대값 차이", np.abs), ("부호 포함 차이", lambda z: z)]:
                est = fn(beta[a]) - fn(beta[c])
                s = boot_summary(est, fn(draws[a]) - fn(draws[c]))
                boot_rows.append({"장비": label, "비교": f"{VAR_KO[a]} − {VAR_KO[c]}", "방식": kind, **s,
                                  "판정(α=.05)": "지지" if (est > 0 and s["단측p(>0)"] < 0.05) else "기각"})
    return pd.DataFrame(coef_rows), pd.DataFrame(boot_rows), n


# ---------------------------------------------------------------- 리포트
def write_report(h1, h1c, h2, h3, h3c, h4c, h4b, n_rural, specs):
    m1, m2 = specs["M1_수요"], specs["M2_인프라"]
    infra = [v for v in m2 if v not in m1]
    h2_main = h2[h2["비교"].str.startswith("차이")]
    h2_vals = h2[~h2["비교"].str.startswith("차이")].pivot_table(
        index=["장비", "지표"], columns="비교", values="값").reset_index()
    parts = [
        "# 가설 검정 결과",
        f"- 표본: 226개 시군구(세종·제주 제외), 모형: 음이항(NB2), 부트스트랩 {N_BOOT}회(지역 재표본·모형 재적합)",
        "- 대상 장비: " + ", ".join(TARGETS),
        "",
        "## H1 인프라 효과 (수요 통제 후)",
        f"- M1(수요): {', '.join(m1)}",
        f"- M2 = M1 + 인프라: {', '.join(infra)}",
        "- 귀무가설: 인프라 변수 계수가 모두 0",
        "",
        md_table(h1),
        "",
        "인프라 변수 IRR (M2):",
        "",
        md_table(h1c),
        "",
        "## H2 분포 불평등도",
        "- A: 인구 10만명당 대수 / B: 실제÷기대(M2 인프라 모형) / C: 실제÷기대(M1 수요 모형)",
        "- 실제÷기대는 (실제+0.5)÷(기대+0.5)로 계산(기대가 0에 가까운 지역의 비율 폭주 방지)",
        "- 가설 방향: B > A (차이 B-A > 0). C는 참고.",
        "",
        md_table(h2_vals),
        "",
        md_table(h2_main[["장비", "지표", "비교", "값", "CI_하한", "CI_상한", "단측p(>0)"]]),
        "",
        "## H3 지역 유형별 효과 차이",
        f"- 변수: {', '.join(VAR_KO[v] for v in H34_VARS)} + 지역유형 더미(기준: {TYPES[0]})",
        "- 귀무가설: 변수 × 지역유형 상호작용이 모두 0",
        "",
        md_table(h3),
        "",
        "유형별 분리 적합 IRR:",
        "",
        md_table(h3c.pivot_table(index=["장비", "변수"], columns="지역유형", values="IRR").reset_index()),
        "",
        f"## H4 초고령 농어촌형 표준화 계수 (n={n_rural})",
        "- 표준화 계수 = 계수 × SD(x) (x 1표준편차 변화당 log 기대 대수 변화)",
        "- 가설: 재정자립도·종합병원급 유무의 표준화 계수가 고령인구 비율보다 크다",
        "- '절대값 차이'는 영향의 크기만, '부호 포함 차이'는 방향까지 비교 (어느 쪽으로 해석할지 팀 합의 필요)",
        "",
        md_table(h4c),
        "",
        md_table(h4b[["장비", "비교", "방식", "추정값", "CI_하한", "CI_상한", "단측p(>0)", "판정(α=.05)"]]),
        "",
        "## 해석 시 주의",
        "- H2의 '인프라 반영 기준'은 연구설계서에 정의가 없어 실제÷기대(M2)로 조작적 정의함. 팀 합의 필요.",
        "- H3·H4: 초고령 농어촌형은 고령인구 비율이 30% 이상으로 잘려 있어(범위 제한) 고령 효과가 작게 추정되기 쉬움.",
        "- H3: 지방중소도시형은 43개뿐이라 유형별 계수의 불확실성이 큼.",
        "- 종합병원급 유무는 이진 변수라 SD 표준화 비교는 관례적 근사임.",
        f"- 음이항 alpha가 0 경계로 가 수렴하지 않은 적합은 포아송으로 대체함(부트스트랩 포함 "
        f"{FALLBACKS['포아송대체']}회, 실패 {FALLBACKS['실패']}회). 해당 표의 '모형' 열 참고.",
    ]
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(parts) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    df, optional = em.load_data()
    specs = em.build_specs(optional)
    rng = np.random.default_rng(SEED)

    print("H1 ...")
    h1, h1c = run_h1(df, specs)
    print("H2 ... (부트스트랩)")
    h2 = run_h2(df, specs, rng)
    print("H3 ...")
    h3, h3c = run_h3(df)
    print("H4 ... (부트스트랩)")
    h4c, h4b, n_rural = run_h4(df, rng)

    for name, t in [("H1_lr_test", h1), ("H1_infra_coef", h1c), ("H2_inequality", h2),
                    ("H3_interaction_lr", h3), ("H3_by_type_coef", h3c),
                    ("H4_std_coef", h4c), ("H4_bootstrap", h4b)]:
        t.to_csv(os.path.join(OUT, f"{name}.csv"), index=False, encoding="utf-8-sig")
    write_report(h1, h1c, h2, h3, h3c, h4c, h4b, n_rural, specs)
    print(f"완료 → {OUT}")


if __name__ == "__main__":
    main()
