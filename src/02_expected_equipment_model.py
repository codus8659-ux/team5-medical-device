"""기대 장비 수 모델: 잔차로 과잉·과소 지역 찾기 (프로토타입)

질문: 인구 구조·의료 인프라로 보면 이 정도 장비가 있어야 하는데,
      실제 보유 대수가 그보다 유독 많거나 적은 시군구는 어디인가?

입력: data/processed/master_sigungu_226.csv  (src/01_build_master.py 결과)
선택 입력(있으면 자동 반영):
  - pdata/추가변수_시군구.csv : 시도, 시군구 + [병상수, 면적_km2, 인구감소지역] 중 일부
  - pdata/geo/sigungu_226.geojson : 시군구 경계 (src/01b_build_boundary.py 결과) → 지도 생성

모델
  - 포아송 GLM, 음이항(NB2) 회귀 : 주 모델 (과산포가 커서 음이항이 기본)
  - 랜덤포레스트, XGBoost(Poisson 목적함수) : 비교용, 5-fold 교차검증 out-of-fold 예측 사용
  - 사양(spec) 3개를 중첩 비교
      M1 수요   : 인구 규모·고령화·지역 특성 (인구 구조만 보면 있어야 할 대수)
      M2 인프라 : M1 + 종합병원급 유무/수, 병원·의원 밀도  ← 주 사양
      M3 인력   : M2 + 인구 1천명당 의사 수 (장비와 동시결정 가능성 有 → 참고용)
  (밀도 변수는 log1p 변환해 극단값 지역의 기대치 과대추정을 막음)

출력: outputs/expected_model/
  - residuals_<장비>.csv     시군구별 실제·기대 대수, 비율, 유의확률, 판정, 모델 간 합의
  - model_comparison.csv     모델·사양별 교차검증 성능 (포아송 deviance, MAE, Spearman)
  - coefficients.csv         음이항 계수 (IRR, 95% CI, p)
  - dashboard.html           인터랙티브 결과 화면
실행: .venv\\Scripts\\python.exe src/02_expected_equipment_model.py
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import statsmodels.api as sm
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASTER = os.path.join(ROOT, "data", "processed", "master_sigungu_226.csv")
EXTRA = os.path.join(ROOT, "pdata", "추가변수_시군구.csv")
GEO_FILE = os.path.join(ROOT, "pdata", "geo", "sigungu_226.geojson")
OUT = os.path.join(ROOT, "outputs", "expected_model")

SEED = 42
N_FOLDS = 5
ALPHA_SIG = 0.05          # 음이항 예측분포 기준 유의수준 (단측)
AGREE_PCT = 0.10          # 모델 간 합의: 각 모델 잔차 하위/상위 10%

TARGETS = {               # 라벨: 마스터 컬럼
    "CT": "장비_전산화단층촬영장치",
    "MRI": "장비_자기공명영상진단기",
    "유방촬영": "장비_유방촬영용장치",
}
MAIN_SPEC = "M2_인프라"


# ---------------------------------------------------------------- 데이터
def load_data():
    df = pd.read_csv(MASTER, encoding="utf-8-sig")
    df["코드5"] = df["자치단체코드"].astype(str).str[:5]
    df["지역명"] = df["시도"] + " " + df["시군구"]
    df["log_인구"] = np.log(df["인구_총"])
    df["자치구"] = (df["시군구유형"] == "자치구").astype(int)
    df["군"] = (df["시군구유형"] == "군").astype(int)
    df["log1p_종합병원급_수"] = np.log1p(df["종합병원급_수"])
    # 밀도 변수는 로그: 로그링크에서 선형항이면 강남구(의원 379개/10만) 같은 극단값의 기대치가 지수적으로 부풀려짐
    df["log_병원밀도"] = np.log1p(df["인구10만당_병원"])
    df["log_의원밀도"] = np.log1p(df["인구10만당_의원"])
    df["log_의사밀도"] = np.log1p(df["인구1천당_의사"])

    optional = []
    if os.path.exists(EXTRA):
        ex = pd.read_csv(EXTRA, encoding="utf-8-sig")
        df = df.merge(ex, how="left", on=["시도", "시군구"])
        if "병상수" in df:
            df["인구1천당_병상"] = df["병상수"] / df["인구_총"] * 1e3
            optional.append("인구1천당_병상")
        if "면적_km2" in df:
            df["log_인구밀도"] = np.log(df["인구_총"] / df["면적_km2"])
            optional.append("log_인구밀도")
        if "인구감소지역" in df:
            df["인구감소지역"] = df["인구감소지역"].fillna(0).astype(int)
            optional.append("인구감소지역")
    return df, optional


def build_specs(optional):
    m1 = ["log_인구", "고령인구비율", "재정자립도_개편후", "수도권", "자치구", "군"]
    m1 += [c for c in optional if c in ("log_인구밀도", "인구감소지역")]
    m2 = m1 + ["종합병원급_유무", "log1p_종합병원급_수", "log_병원밀도", "log_의원밀도"]
    m2 += [c for c in optional if c == "인구1천당_병상"]
    m3 = m2 + ["log_의사밀도"]
    return {"M1_수요": m1, "M2_인프라": m2, "M3_인력": m3}


# ---------------------------------------------------------------- 모델
def fit_poisson(X, y):
    return sm.GLM(y, sm.add_constant(X), family=sm.families.Poisson()).fit()


ALPHA_MIN = 1e-6  # 과산포가 사실상 없을 때(alpha→0) 쓰는 값: 음이항 = 포아송


class _PoissonAsNB:
    """과산포가 없어 음이항 추정이 수렴하지 않을 때, 같은 모형인 포아송 결과를 음이항 결과처럼 쓰기 위한 감싸개."""

    def __init__(self, pois):
        self._p = pois
        self.params = pd.concat([pois.params, pd.Series({"alpha": ALPHA_MIN})])
        self.bse, self.pvalues = pois.bse, pois.pvalues
        self.llf, self.aic = pois.llf, pois.aic + 2  # 음이항은 모수가 1개 많음
        self.mle_retvals = {"converged": True, "fallback": "poisson"}

    def predict(self, Xc):
        return self._p.predict(Xc)


def _nb_ok(res):
    a = float(res.params["alpha"])
    return (res.mle_retvals.get("converged", False) and np.isfinite(res.llf)
            and np.all(np.isfinite(res.params)) and a >= ALPHA_MIN)


def fit_nb(X, y):
    """NB2 (분산 = mu + alpha*mu^2), alpha 동시추정.

    유방촬영처럼 과산포가 거의 없으면(alpha→0) 추정이 수렴하지 않고 계수가 발산할 수 있어
    ① 기본 추정 → ② 포아송 계수에서 출발해 BFGS로 재추정 → ③ 그래도 안 되면 포아송(= alpha 0인 음이항) 사용.
    정상적으로 수렴하는 경우(CT·MRI)는 ①의 결과가 그대로 쓰임.
    """
    Xc = sm.add_constant(X)
    mod = sm.NegativeBinomial(y, Xc, loglike_method="nb2")
    try:
        res = mod.fit(disp=0, maxiter=500)
        if _nb_ok(res):
            return res
    except Exception:
        pass
    pois = sm.GLM(y, Xc, family=sm.families.Poisson()).fit()
    try:
        res = mod.fit(start_params=np.append(pois.params.values, 0.05), method="bfgs", disp=0, maxiter=2000)
        if _nb_ok(res):
            return res
    except Exception:
        pass
    return _PoissonAsNB(pois)


def predict_glm(res, X):
    Xc = sm.add_constant(X, has_constant="add")
    return np.asarray(res.predict(Xc))


def nb_alpha(res):
    return float(res.params["alpha"])


def make_rf():
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=SEED, n_jobs=-1)


def make_xgb():
    return XGBRegressor(objective="count:poisson", n_estimators=400, max_depth=3, learning_rate=0.03,
                        subsample=0.8, colsample_bytree=0.8, min_child_weight=3, random_state=SEED)


def oof_predict(kind, X, y):
    """5-fold out-of-fold 예측 (모든 모델 공통 분할)."""
    pred = np.zeros(len(y))
    for tr, te in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(X):
        Xtr, Xte, ytr = X.iloc[tr], X.iloc[te], y.iloc[tr]
        if kind == "포아송":
            pred[te] = predict_glm(fit_poisson(Xtr, ytr), Xte)
        elif kind == "음이항":
            pred[te] = predict_glm(fit_nb(Xtr, ytr), Xte)
        elif kind == "랜덤포레스트":
            pred[te] = make_rf().fit(Xtr, ytr).predict(Xte)
        elif kind == "XGBoost":
            pred[te] = make_xgb().fit(Xtr, ytr).predict(Xte)
    return np.clip(pred, 1e-6, None)


def metrics(y, mu):
    return {
        "포아송_deviance": mean_poisson_deviance(y, mu),
        "MAE": mean_absolute_error(y, mu),
        "Spearman": stats.spearmanr(y, mu).correlation,
    }


# ---------------------------------------------------------------- 잔차 판정
def nb_tail_probs(y, mu, alpha):
    """실제 대수가 기대분포에서 얼마나 극단적인지: P(Y<=y), P(Y>=y)."""
    n = 1.0 / alpha
    p = n / (n + mu)
    p_low = stats.nbinom.cdf(y, n, p)
    p_high = stats.nbinom.sf(y - 1, n, p)
    return p_low, p_high


def classify(p_low, p_high):
    out = np.full(len(p_low), "적정범위", dtype=object)
    out[p_low < ALPHA_SIG] = "과소"
    out[p_high < ALPHA_SIG] = "과잉"
    return out


def run_target(df, label, col, specs):
    y = df[col].astype(float)
    comp_rows, coef_rows = [], []

    # 1) 모든 사양 × 모델의 교차검증 성능
    oof = {}
    for spec, feats in specs.items():
        X = df[feats].astype(float)
        for kind in ["포아송", "음이항", "랜덤포레스트", "XGBoost"]:
            mu = oof_predict(kind, X, y)
            oof[(spec, kind)] = mu
            comp_rows.append({"장비": label, "사양": spec, "모델": kind, **metrics(y, mu)})

    # 2) 사양별 GLM 적합 (전체 표본) → 계수, 과산포 검정
    fits = {}
    for spec, feats in specs.items():
        X = df[feats].astype(float)
        po, nb = fit_poisson(X, y), fit_nb(X, y)
        fits[spec] = (po, nb)
        disp = po.pearson_chi2 / po.df_resid
        for name in feats + ["const"]:
            b, se, pv = nb.params[name], nb.bse[name], nb.pvalues[name]
            coef_rows.append({"장비": label, "사양": spec, "변수": name, "계수": b, "IRR": np.exp(b),
                              "IRR_하한": np.exp(b - 1.96 * se), "IRR_상한": np.exp(b + 1.96 * se), "p값": pv})
        coef_rows.append({"장비": label, "사양": spec, "변수": "[alpha]", "계수": nb_alpha(nb)})
        for r in comp_rows:
            if r["장비"] == label and r["사양"] == spec:
                r["포아송_분산비(Pearson)"] = disp
                r["AIC_포아송"] = po.aic
                r["AIC_음이항"] = nb.aic

    # 3) 주 사양 음이항으로 기대 대수·유의확률
    feats = specs[MAIN_SPEC]
    po, nb = fits[MAIN_SPEC]
    X = df[feats].astype(float)
    mu = predict_glm(nb, X)
    alpha = nb_alpha(nb)
    p_low, p_high = nb_tail_probs(y.values, mu, alpha)

    res = df[["자치단체코드", "코드5", "시도", "시군구", "지역명", "시군구유형", "지역유형", "인구_총",
              "고령인구비율", "종합병원급_수"]].copy()
    res["실제"] = y.values
    res["기대_음이항"] = mu
    res["차이(실제-기대)"] = y.values - mu
    res["비율(실제/기대)"] = (y.values + 0.5) / (mu + 0.5)
    res["log비율"] = np.log(res["비율(실제/기대)"])
    res["Pearson잔차"] = (y.values - mu) / np.sqrt(mu + alpha * mu ** 2)
    res["P(Y<=실제)"] = p_low
    res["P(Y>=실제)"] = p_high
    res["판정"] = classify(p_low, p_high)
    res["기대_M1수요"] = predict_glm(fits["M1_수요"][1], df[specs["M1_수요"]].astype(float))
    res["기대_포아송"] = predict_glm(po, X)
    res["기대_RF(OOF)"] = oof[(MAIN_SPEC, "랜덤포레스트")]
    res["기대_XGB(OOF)"] = oof[(MAIN_SPEC, "XGBoost")]
    res["기대_음이항(OOF)"] = oof[(MAIN_SPEC, "음이항")]

    # 4) 모델 간 합의: 음이항(OOF)·RF·XGB 각각 log비율 하위/상위 10%에 드는 횟수
    lo_cnt = np.zeros(len(res), int)
    hi_cnt = np.zeros(len(res), int)
    for c in ["기대_음이항(OOF)", "기대_RF(OOF)", "기대_XGB(OOF)"]:
        lr = np.log((y.values + 0.5) / (res[c].values + 0.5))
        lo_cnt += lr <= np.quantile(lr, AGREE_PCT)
        hi_cnt += lr >= np.quantile(lr, 1 - AGREE_PCT)
    res["과소합의(0-3)"] = lo_cnt
    res["과잉합의(0-3)"] = hi_cnt
    res = res.sort_values("Pearson잔차").reset_index(drop=True)
    return res, comp_rows, coef_rows, alpha


# ---------------------------------------------------------------- 시각화
COLORS = {"과소": "#d1495b", "적정범위": "#b8b8b8", "과잉": "#2e86ab"}


def fig_scatter(res, label):
    fig = go.Figure()
    for k in ["적정범위", "과소", "과잉"]:
        s = res[res["판정"] == k]
        fig.add_trace(go.Scatter(
            x=s["기대_음이항"] + 0.5, y=s["실제"] + 0.5, mode="markers", name=k,
            marker=dict(color=COLORS[k], size=np.clip(np.sqrt(s["인구_총"]) / 45, 5, 22), opacity=0.8,
                        line=dict(width=0.5, color="white")),
            customdata=np.c_[s["지역명"], s["인구_총"], s["고령인구비율"].round(1), s["종합병원급_수"],
                             s["P(Y<=실제)"].round(3), s["P(Y>=실제)"].round(3)],
            text=s["실제"], hovertext=s["기대_음이항"].round(1),
            hovertemplate="<b>%{customdata[0]}</b><br>실제 %{text:.0f}대 / 기대 %{hovertext}대<br>"
                          "인구 %{customdata[1]:,}명 · 고령 %{customdata[2]}% · 종합병원급 %{customdata[3]}개<br>"
                          "P(Y≤실제)=%{customdata[4]} · P(Y≥실제)=%{customdata[5]}<extra></extra>"))
    mx = max(res["실제"].max(), res["기대_음이항"].max()) * 1.1
    fig.add_trace(go.Scatter(x=[0.5, mx], y=[0.5, mx], mode="lines", name="실제=기대",
                             line=dict(color="#555", dash="dash", width=1), hoverinfo="skip"))
    fig.update_layout(title=f"{label}: 기대 대수 vs 실제 대수 (음이항, {MAIN_SPEC})",
                      xaxis=dict(title="기대 대수 (+0.5, 로그축)", type="log"),
                      yaxis=dict(title="실제 대수 (+0.5, 로그축)", type="log"),
                      height=520, template="simple_white", legend=dict(orientation="h", y=-0.15))
    return fig


def fig_rank(res, label, n=15):
    lo = res.nsmallest(n, "Pearson잔차")
    hi = res.nlargest(n, "Pearson잔차").iloc[::-1]
    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"과소 상위 {n} (실제 < 기대)", f"과잉 상위 {n} (실제 > 기대)"),
                        horizontal_spacing=0.22)
    for i, s in enumerate([lo.iloc[::-1], hi], start=1):
        fig.add_trace(go.Bar(
            y=s["지역명"], x=s["Pearson잔차"], orientation="h",
            marker_color=[COLORS[k] for k in s["판정"]],
            customdata=np.c_[s["실제"], s["기대_음이항"].round(1), s[f"{'과소' if i == 1 else '과잉'}합의(0-3)"]],
            hovertemplate="<b>%{y}</b><br>Pearson 잔차 %{x:.2f}<br>실제 %{customdata[0]:.0f} / 기대 %{customdata[1]}"
                          "<br>모델 합의 %{customdata[2]}/3<extra></extra>", showlegend=False), row=1, col=i)
    fig.update_layout(title=f"{label}: 잔차 순위 (색 = 음이항 예측분포 기준 단측 {ALPHA_SIG} 유의)",
                      height=520, template="simple_white")
    return fig


def fig_sido_strip(res, label):
    """경계 파일이 없을 때의 대체 '지도': 시도별 잔차 분포."""
    order = res.groupby("시도")["Pearson잔차"].median().sort_values().index.tolist()
    fig = go.Figure()
    for k in ["적정범위", "과소", "과잉"]:
        s = res[res["판정"] == k]
        fig.add_trace(go.Box(
            x=s["Pearson잔차"], y=s["시도"], name=k, orientation="h", boxpoints="all", jitter=0.5, pointpos=0,
            fillcolor="rgba(0,0,0,0)", line=dict(color="rgba(0,0,0,0)"), marker=dict(color=COLORS[k], size=7),
            text=s["시군구"], hovertemplate="<b>%{y} %{text}</b><br>잔차 %{x:.2f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="#555", dash="dash", width=1))
    fig.update_layout(title=f"{label}: 시도별 시군구 잔차 분포", height=560, template="simple_white",
                      yaxis=dict(categoryorder="array", categoryarray=order), xaxis_title="Pearson 잔차",
                      legend=dict(orientation="h", y=-0.12))
    return fig


def load_geojson():
    """src/01b_build_boundary.py 가 만든 226개 시군구 경계 (속성 '지역명')."""
    if not os.path.exists(GEO_FILE):
        return None
    with open(GEO_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def fig_map(res, label, gj):
    """Pearson 잔차 단계구분도. 색 범위는 ±3에서 자름 (종로·부산 서구 등 극단값이 색을 독점하지 않도록).

    배경 지도(타일)·외부 스크립트 없이 시군구 경계를 x=경도, y=위도 평면에 직접 그림
    → 인터넷이 막힌 곳(오프라인, Claude 미리보기 등)에서도 GitHub Pages와 똑같이 보임.
    """
    from plotly.colors import sample_colorscale
    zmax = 3
    flag = {"과소": "▼ 과소(유의)", "과잉": "▲ 과잉(유의)"}
    r = res.set_index("지역명")
    fig = go.Figure()
    for f in gj["features"]:
        name = f["properties"]["지역명"]
        if name not in r.index:
            continue
        row = r.loc[name]
        z = float(np.clip(row["Pearson잔차"], -zmax, zmax))
        color = sample_colorscale("RdBu", [(z + zmax) / (2 * zmax)])[0]
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        xs, ys = [], []
        for poly in polys:
            xs += [pt[0] for pt in poly[0]] + [None]
            ys += [pt[1] for pt in poly[0]] + [None]
        sig = row["판정"] != "적정범위"  # 유의 판정 지역은 테두리 강조
        hover = (f"<b>{name}</b><br>실제 {row['실제']:.0f}대 / 기대 {row['기대_음이항']:.1f}대"
                 f"<br>잔차 {row['Pearson잔차']:.2f} · {flag.get(row['판정'], '적정범위')}")
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=color,
                                 line=dict(color="#222" if sig else "white", width=2.2 if sig else 0.4),
                                 hoveron="fills", hoverinfo="name", name=hover, showlegend=False))
    fig.add_trace(go.Scatter(  # 색 막대 표시용
        x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(color=[-zmax, zmax], colorscale="RdBu", cmin=-zmax, cmax=zmax,
                    colorbar=dict(title="Pearson<br>잔차", tickvals=[-3, -2, -1, 0, 1, 2, 3],
                                  ticktext=["≤-3 과소", "-2", "-1", "0", "1", "2", "≥3 과잉"]))))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1.24)  # 위도 36° 부근 가로세로 비율 보정
    fig.update_layout(title=f"{label}: 기대 대비 과잉(파랑)·과소(빨강) — 굵은 테두리 = 유의 판정 지역",
                      height=760, margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="white",
                      hoverlabel=dict(namelength=-1))
    keys = {f["properties"]["지역명"] for f in gj["features"]}
    return fig, int((~res["지역명"].isin(keys)).sum())


# ---------------------------------------------------------------- 리포트
def html_table(df, cols, fmt=None):
    fmt = fmt or {}
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = ""
    for _, r in df[cols].iterrows():
        cells = ""
        for c in cols:
            v = r[c]
            cells += f"<td>{fmt[c](v) if c in fmt else v}</td>"
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_dashboard(all_res, comp, coef, specs, optional, alphas, gj):
    parts, first = [], True

    def add(fig):
        nonlocal first
        parts.append(pio.to_html(fig, include_plotlyjs="inline" if first else False, full_html=False))
        first = False

    missing = [v for v in ["병상 수", "면적·인구밀도", "인구감소지역 여부"]
               if not any(k in optional for k in {"병상 수": ["인구1천당_병상"], "면적·인구밀도": ["log_인구밀도"],
                                                       "인구감소지역 여부": ["인구감소지역"]}[v])]
    _tot = {lab: int(res["실제"].sum()) for lab, res in all_res.items()}
    totals = ", ".join(f"{k} {v:,}대" for k, v in _tot.items())
    parts.append(f"""
<h1>기대 장비 수 모델 — 잔차로 과잉·과소 지역 찾기 <small>(프로토타입)</small></h1>
<p>대상: 226개 자치 시군구 (세종·제주 제외) · 주 모델: 음이항(NB2) 회귀, 사양 <b>{MAIN_SPEC}</b> ·
비교: 포아송, 랜덤포레스트, XGBoost (5-fold out-of-fold)</p>
<div class="note"><b>분석 장비</b>: <b>진단 장비</b> — CT(전산화단층촬영장치), MRI(자기공명영상진단기) /
<b>검진 장비</b> — 유방촬영(유방촬영용장치, 국가 유방암 검진에 사용). (226개 시군구 합계: {totals})<br>
<b>같은 기준</b>: 세 장비 모두 같은 변수(총인구·고령인구비율·재정자립도·지역특성, M2는 의료 인프라 추가)로 기대 대수를 계산.
유방촬영의 검진 대상인 40세 이상 여성 인구를 수요로 넣어 시험해도 결과가 거의 같아(2025.12 자료, 교차검증 오차 1.77 → 1.73;
40세 이상 여성 비율과 고령인구비율의 상관 0.96) 장비 간 비교를 위해 같은 기준을 사용.<br>
<b>사용 변수({MAIN_SPEC})</b>: {", ".join(specs[MAIN_SPEC])}<br>
<b>아직 데이터가 없어 빠진 변수</b>: {", ".join(missing) if missing else "없음"}
→ <code>pdata/추가변수_시군구.csv</code>(시도, 시군구, 병상수, 면적_km2, 인구감소지역)를 넣으면 자동 반영.<br>
<b>판정</b>: 음이항 기대분포에서 P(Y≤실제)&lt;{ALPHA_SIG} → 과소, P(Y≥실제)&lt;{ALPHA_SIG} → 과잉.
<b>모델 합의</b>: 음이항·RF·XGB(OOF) 중 몇 개 모델에서 잔차 하위/상위 {int(AGREE_PCT * 100)}%에 드는지.</div>
""")

    # 모델 비교 표
    c = comp.copy()
    c = c.pivot_table(index=["장비", "사양"], columns="모델", values="포아송_deviance").reset_index()
    parts.append("<h2>모델 비교 — 교차검증 평균 포아송 deviance (낮을수록 좋음)</h2>")
    parts.append(html_table(c, list(c.columns), {k: (lambda v: f"{v:.2f}") for k in c.columns[2:]}))
    od = comp.drop_duplicates(["장비", "사양"])[["장비", "사양", "포아송_분산비(Pearson)", "AIC_포아송", "AIC_음이항"]]
    parts.append("<p>과산포 확인 (Pearson χ²/df, 1이면 포아송 가정 충족) 및 AIC</p>")
    parts.append(html_table(od, list(od.columns), {k: (lambda v: f"{v:,.1f}") for k in od.columns[2:]}))

    for label, res in all_res.items():
        parts.append(f"<h2 id='{label}'>{label}{' (유방촬영용장치 · 검진 장비)' if label == '유방촬영' else ''}</h2>")
        vc = res["판정"].value_counts()
        parts.append(f"<p>과소 <b style='color:{COLORS['과소']}'>{vc.get('과소', 0)}</b>곳 · 과잉 "
                     f"<b style='color:{COLORS['과잉']}'>{vc.get('과잉', 0)}</b>곳 · 적정범위 {vc.get('적정범위', 0)}곳"
                     f" · 음이항 alpha={alphas[label]:.3f}"
                     + (" (과산포가 거의 없어 포아송과 사실상 같음)" if alphas[label] < 1e-3 else "") + "</p>")
        if gj is not None:
            mf, unmatched = fig_map(res, label, gj)
            add(mf)
            if unmatched:
                parts.append(f"<p class='warn'>경계 파일과 연결되지 않은 시군구 {unmatched}개</p>")
        add(fig_scatter(res, label))
        add(fig_rank(res, label))
        add(fig_sido_strip(res, label))
        under = res[(res["판정"] == "과소")].copy()
        if len(under):
            parts.append("<h3>과소 판정 지역</h3>")
            parts.append(html_table(under, ["지역명", "지역유형", "인구_총", "고령인구비율", "종합병원급_수", "실제",
                                            "기대_음이항", "기대_M1수요", "P(Y<=실제)", "과소합의(0-3)"],
                                    {"인구_총": lambda v: f"{v:,.0f}", "고령인구비율": lambda v: f"{v:.1f}",
                                     "실제": lambda v: f"{v:.0f}", "기대_음이항": lambda v: f"{v:.1f}",
                                     "기대_M1수요": lambda v: f"{v:.1f}", "P(Y<=실제)": lambda v: f"{v:.3f}"}))

    k = coef[(coef["사양"] == MAIN_SPEC) & (coef["변수"] != "const") & (coef["변수"] != "[alpha]")].copy()
    k = k.pivot_table(index="변수", columns="장비", values=["IRR", "p값"])
    k.columns = [f"{b}_{a}" for a, b in k.columns]
    k = k.reset_index()
    parts.append(f"<h2>음이항 계수 ({MAIN_SPEC}) — IRR (1보다 크면 장비 수 증가 요인)</h2>")
    parts.append(html_table(k, list(k.columns), {c: (lambda v: f"{v:.3f}") for c in k.columns[1:]}))

    parts.append("""
<h2>해석 시 주의</h2><ul>
<li>과잉 지역 상당수는 대학병원·상급종합병원이 몰린 '거점'(예: 서울 종로구)으로, 주변 지역 환자 유입을 반영한 것이지 낭비를 뜻하지 않습니다. 환자 유입(관외 진료) 자료가 들어오면 보정 가능.</li>
<li>과소 판정은 '같은 조건의 다른 시군구보다 적다'는 상대적 의미입니다. 인접 거점 접근성(거리)이 좋으면 실제 문제는 작을 수 있습니다.</li>
<li>M2에 포함된 병원·의원 밀도는 장비와 함께 결정되는 측면이 있어, 인구 구조만으로 본 기대치(M1 수요)도 함께 표시했습니다.</li>
<li>226개 표본으로 RF·XGB는 과적합 위험이 있어 out-of-fold 예측으로만 비교합니다.</li></ul>""")

    css = """<style>body{font-family:'Malgun Gothic','Apple SD Gothic Neo',sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;color:#222}
h1 small{color:#888;font-size:.55em}h2{border-bottom:2px solid #eee;padding-bottom:4px;margin-top:40px}
table{border-collapse:collapse;font-size:13px;margin:8px 0 16px}th,td{border:1px solid #ddd;padding:4px 8px;text-align:right}
th{background:#f5f5f5}td:first-child,th:first-child{text-align:left}.note{background:#f7f9fb;border-left:4px solid #2e86ab;padding:10px 14px;font-size:14px}
.warn{color:#b35}</style>"""
    return f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>기대 장비 수 모델</title>{css}</head><body>{''.join(parts)}</body></html>"


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    df, optional = load_data()
    specs = build_specs(optional)
    print(f"시군구 {len(df)}개, 선택변수 {optional or '없음'}")

    all_res, comp_rows, coef_rows, alphas = {}, [], [], {}
    for label, col in TARGETS.items():
        res, comp, coef, alpha = run_target(df, label, col, specs)
        all_res[label], alphas[label] = res, alpha
        comp_rows += comp
        coef_rows += coef
        res.to_csv(os.path.join(OUT, f"residuals_{label}.csv"), index=False, encoding="utf-8-sig")
        vc = res["판정"].value_counts().to_dict()
        print(f"[{label}] alpha={alpha:.3f}  판정 {vc}")

    comp = pd.DataFrame(comp_rows)
    coef = pd.DataFrame(coef_rows)
    comp.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False, encoding="utf-8-sig")
    coef.to_csv(os.path.join(OUT, "coefficients.csv"), index=False, encoding="utf-8-sig")

    gj = load_geojson()
    print("경계 파일:", "있음 → 지도 포함" if gj else f"없음 (src/01b_build_boundary.py 실행 시 {GEO_FILE} 생성)")
    html = build_dashboard(all_res, comp, coef, specs, optional, alphas, gj)
    with open(os.path.join(OUT, "dashboard.html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    print("saved", OUT)
    print(comp.pivot_table(index=["장비", "사양"], columns="모델", values="포아송_deviance").round(2).to_string())


if __name__ == "__main__":
    main()
