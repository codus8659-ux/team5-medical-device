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
# 최종 가설 문구 (연구 설계서 수정본)
HYPOTHESES = {
    "H1": "의료 인프라 수준이 높은 지역(시·군·구)일수록, 인구 규모와 고령화 수준 등 수요 요인을 통제한 후에도 "
          "의료장비 보유량이 유의하게 많을 것이다.",
    "H2": "시군구별 의료장비의 분포 불평등도(지니계수 및 변이계수)는 인구 대비 보유량을 기준으로 산출할 때보다 "
          "인구 구조와 의료 인프라 여건을 함께 반영한 기대 보유량 대비 실제 보유량을 기준으로 산출할 때 "
          "통계적으로 유의하게 더 크게 나타날 것이다.",
    "H3": "인구 규모, 고령인구 비율, 재정자립도, 종합병원급 의료기관 유무가 의료장비 보유량에 미치는 영향은 "
          "지역 유형에 따라 유의하게 다를 것이다.",
    "H4": "초고령 농어촌형에서는 재정자립도와 종합병원급 의료기관 유무의 표준화 회귀계수 크기(절대값)가 "
          "고령인구 비율의 표준화 회귀계수 크기보다 클 것이다.",
}
DEFINITIONS = [
    "의료장비 보유량: 시군구별 CT·MRI·유방촬영장치 대수 (건강보험심사평가원, 2025.12)",
    "의료 인프라 수준: 종합병원급 의료기관 유무 및 수, 인구 10만명당 병원·의원 수, 인구 천명당 병상 수",
    "수요 요인: 인구 규모(로그), 고령인구 비율(65세 이상)",
    "기대 보유량: 수요 요인·재정자립도·지역 특성·의료 인프라를 넣은 음이항 회귀모형의 예측값 "
    "(비슷한 조건 지역의 평균 수준이며, 적정 수급 기준을 뜻하지 않음)",
    "인프라 반영 기준(H2): 실제 장비 수 ÷ 기대 보유량",
    "표준화 회귀계수(H4): 회귀계수 × 해당 변수의 표준편차 "
    "(각 요인이 보통 차이 나는 만큼 변할 때 장비 수가 얼마나 달라지는지)",
]
LIMITS = [
    "의료 인프라와 장비는 함께 분포하므로, 가설 1의 결과는 인과가 아닌 연관으로 해석한다.",
    "가설 2의 기준은 인프라를 기대값에 포함하므로, 인프라와 함께 분포하는 격차가 보정되어 불평등도가 작게 나타날 수 있다.",
    "초고령 농어촌형은 고령인구 비율 30% 이상 지역으로 정의되어 고령 비율의 범위가 좁으므로, "
    "가설 4에서 고령의 효과가 작게 추정될 수 있다.",
    "지방중소도시형은 43개 지역뿐이라 유형별 추정의 불확실성이 크다.",
    "기대 보유량은 비슷한 조건 지역의 평균 수준이며, 적정 수급 기준을 의미하지 않는다.",
]


def verdicts(h1, h2, h3, h4b):
    """결과 표에서 가설별 판정과 쉬운 해석을 만든다 (재실행해도 자동으로 맞춰짐)."""
    out = {}
    k = int((h1["p값"] < 0.05).sum())
    out["H1"] = ("지지" if k == len(h1) else "부분 지지" if k else "기각",
                 "병원·의원·병상이 많은 지역은 인구와 고령화를 감안해도 장비가 많았다.")
    d = h2[h2["비교"] == "차이 B-A"]
    if ((d["단측p(>0)"] < 0.05)).all():
        out["H2"] = ("지지", "인프라를 반영하면 지역 간 불평등이 더 크게 나타났다.")
    elif (d["CI_상한"] < 0).all():
        out["H2"] = ("기각 (반대 방향)", "인프라를 반영하면 불평등이 오히려 줄었다. "
                     "지역 간 장비 격차의 상당 부분은 병원·의원이 어디에 있느냐로 설명된다.")
    else:
        out["H2"] = ("기각", "인프라 반영 기준과 인구 기준의 불평등도에 일관된 차이가 없었다.")
    allr = h3[h3["검정"] == "상호작용 전체"]
    var = h3[h3["검정"] != "상호작용 전체"]
    sig_vars = var[var["p값"] < 0.05]["검정"].str.replace(" × 지역유형", "").unique()
    if (allr["p값"] < 0.05).all() and len(sig_vars) >= 2:
        out["H3"] = ("지지", "변수들의 영향이 지역유형마다 달랐다.")
    elif (allr["p값"] < 0.05).any():
        # 장비마다 유의한 변수가 다를 수 있으므로 장비별로 묶어서 쓴다
        groups = {}
        for e in allr["장비"]:
            s = var[(var["장비"] == e) & (var["p값"] < 0.05)]["검정"].str.replace(" × 지역유형", "")
            groups.setdefault("·".join(v.replace("(log)", "").strip() for v in s), []).append(e)
        clauses = []
        for i, (vs, es) in enumerate(groups.items()):
            end = "다" if i == len(groups) - 1 else "고"
            who = "·".join(es) + josa(es[-1], "은", "는")
            if vs:
                clauses.append(f"{who} {vs}의 영향{'만' if '·' not in vs else '이'} 유형별로 뚜렷하게 달랐{end}")
            else:
                clauses.append(f"{who} 어느 한 변수의 차이로 좁혀지지 않았{end}")
        out["H3"] = ("부분 지지", "변수들의 영향이 지역유형마다 달랐다. 다만 변수를 하나씩 따로 보면, "
                     + ", ".join(clauses) + ".")
    else:
        out["H3"] = ("기각", "변수들의 영향이 지역유형에 따라 유의하게 다르지 않았다.")
    a = h4b[h4b["방식"] == "절대값 차이"]
    k = int(((a["추정값"] > 0) & (a["단측p(>0)"] < 0.05)).sum())
    out["H4"] = ("지지" if k == len(a) else "부분 지지" if k else "기각",
                 "농어촌형에서 재정자립도·종합병원급의 영향이 고령인구 비율보다 뚜렷하게 크다고 보기 어려웠다. "
                 "이 유형은 고령 비율이 30% 이상인 지역만 모여 있어 비교가 어려웠다." if k == 0 else
                 "농어촌형에서 재정자립도·종합병원급의 영향이 고령인구 비율보다 컸다.")
    if k < len(a):
        # 판정 기준(크기)과 별도로, 방향까지 본 참고 결과를 덧붙인다.
        # 표준화 기준(농어촌형 SD/전국 SD)에 따라 강도가 달라지므로(09 진단 4) p값 대신 그 점을 풀어 써서 보조 결과로 표기
        sgn = h4b[(h4b["방식"] == "부호 포함 차이") & (h4b["추정값"] > 0) & (h4b["단측p(>0)"] < 0.05)]
        n_eq = h4b["장비"].nunique()
        for cmp_, g in sgn.groupby("비교", sort=False):
            where = "세 장비 모두" if len(g) == n_eq == 3 else "·".join(g["장비"]) + "에서"
            v = cmp_.split(" − ")[0]
            out["H4"] = (out["H4"][0], out["H4"][1] + " 다만 영향의 크기만이 아니라 방향(장비를 늘리는 쪽인지)까지 함께 보면, "
                         f"{where} {v}{josa(v, '이', '가')} 고령인구 비율보다 장비를 늘리는 쪽으로 더 크게 작용했다. "
                         "이 차이는 비교 기준(표준화 방식)에 따라 강도가 달라져, 가설 판정과는 별도의 보조 결과로 본다.")
    return out


def josa(word, with_final, without_final):
    """받침 유무로 조사 선택 (예: 은/는, 이/가). 영문 약어 CT·MRI는 받침 없음으로 본다."""
    ch = word[-1]
    if "가" <= ch <= "힣":
        return with_final if (ord(ch) - 0xAC00) % 28 else without_final
    return without_final


def write_report(h1, h1c, h2, h3, h3c, h4c, h4b, n_rural, specs):
    m1, m2 = specs["M1_수요"], specs["M2_인프라"]
    infra = [v for v in m2 if v not in m1]
    h2_main = h2[h2["비교"].str.startswith("차이")]
    h2_vals = h2[~h2["비교"].str.startswith("차이")].pivot_table(
        index=["장비", "지표"], columns="비교", values="값").reset_index()
    v = verdicts(h1, h2, h3, h4b)
    summary = pd.DataFrame([{"가설": k, "결과": v[k][0], "쉬운 해석": v[k][1]} for k in HYPOTHESES])
    summary.assign(가설문장=[HYPOTHESES[k] for k in HYPOTHESES]).to_csv(
        os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")
    parts = [
        "# 가설 검정 결과",
        f"- 표본: 226개 시군구(세종·제주 제외), 모형: 음이항(NB2), 부트스트랩 {N_BOOT}회(지역 재표본·모형 재적합)",
        "- 대상 장비: " + ", ".join(TARGETS),
        "",
        "## 요약",
        "",
        md_table(summary),
        "",
        "## 가설",
        "",
        *[f"{i}) {t}" for i, t in enumerate(HYPOTHESES.values(), 1)],
        "",
        "## 변수의 조작적 정의",
        "",
        *[f"- {t}" for t in DEFINITIONS],
        "",
        "## 연구의 한계",
        "",
        *[f"- {t}" for t in LIMITS],
        "",
        "---",
        "아래는 가설별 세부 결과",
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
        "- 가설: 재정자립도·종합병원급 유무의 표준화 계수 크기(절대값)가 고령인구 비율보다 크다",
        "- 판정은 '절대값 차이' 기준. '부호 포함 차이'는 방향까지 본 참고 결과",
        "",
        md_table(h4c),
        "",
        md_table(h4b[["장비", "비교", "방식", "추정값", "CI_하한", "CI_상한", "단측p(>0)", "판정(α=.05)"]]),
        "",
        "## 기술 참고",
        "- 표준화 계수는 Long & Freese의 x-표준화 계수(bStdX) 방식. 종합병원급 유무는 0/1 변수라 SD 표준화 비교는 근사임.",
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
