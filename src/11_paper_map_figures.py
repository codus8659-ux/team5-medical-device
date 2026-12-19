"""3.6 그림: 판정 지도(3-7), 기대 대수-비율 깔때기 그림(3-8). 사용: python src/11_paper_map_figures.py [repo_root] [out_dir]  (기본: 저장소, outputs/figures). 소논문 23쪽본의 <그림 3-1> = fig3_7"""
import sys, os, json, math
import numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from shapely.geometry import shape

root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "outputs", "figures")
os.makedirs(out, exist_ok=True)
EQ = [("CT", "CT"), ("MRI", "MRI"), ("유방촬영", "유방촬영장치")]
FONT = dict(family="Malgun Gothic, 맑은 고딕, sans-serif", size=18, color="#222")
JC = {"과소": "#C8433A", "적정범위": "#E4E4E4", "과잉": "#2F6DB5"}
JN = {"과소": "과소 공급", "적정범위": "적정 범위", "과잉": "과잉 공급"}
R = {k: pd.read_csv(os.path.join(root, "outputs", "expected_model", f"residuals_{k}.csv")) for k, _ in EQ}
coef = pd.read_csv(os.path.join(root, "outputs", "expected_model", "coefficients.csv"))
ALPHA = {k: float(coef[(coef["장비"] == k) & (coef["사양"] == "M2_인프라") & (coef["변수"] == "[alpha]")]["계수"].iloc[0]) for k, _ in EQ}
print("alpha", ALPHA)

# ---------------------------------------------------------------- 지도용 좌표 (간단한 등장방형 투영, 단순화)
g = json.load(open(os.path.join(root, "pdata", "geo", "sigungu_226.geojson"), encoding="utf-8"))
K = math.cos(math.radians(36.5))
rings = {}
for f in g["features"]:
    geom = shape(f["geometry"]).simplify(0.003, preserve_topology=True)
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    xs, ys = [], []
    for pg in polys:
        x, y = pg.exterior.xy
        xs += [v * K for v in x] + [None]; ys += list(y) + [None]
    rings[f["properties"]["지역명"]] = (xs, ys)


def add_map(fig, r, row, col, names=None):
    j = dict(zip(r["지역명"], r["판정"]))
    for cat in ["적정범위", "과소", "과잉"]:
        xs, ys = [], []
        for n, (x, y) in rings.items():
            if (names is None or n.startswith(names)) and j.get(n) == cat:
                xs += x; ys += y
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", fillcolor=JC[cat], mode="lines",
                                     line=dict(color="white", width=0.6 if names is None else 1.2),
                                     hoverinfo="skip", showlegend=False), row=row, col=col)


fig = make_subplots(rows=2, cols=6, row_heights=[0.68, 0.32], vertical_spacing=0.07, horizontal_spacing=0.02,
                    specs=[[{"colspan": 2}, None, {"colspan": 2}, None, {"colspan": 2}, None], [{}, {}, {}, {}, {}, {}]],
                    subplot_titles=["CT", "MRI", "유방촬영장치", "서울", "부산", "서울", "부산", "서울", "부산"])
for j, (k, ko) in enumerate(EQ):
    add_map(fig, R[k], 1, 2 * j + 1)
    add_map(fig, R[k], 2, 2 * j + 1, "서울 ")
    add_map(fig, R[k], 2, 2 * j + 2, "부산 ")
for cat in ["과소", "적정범위", "과잉"]:
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=JN[cat],
                             marker=dict(symbol="square", size=18, color=JC[cat], line=dict(color="#999", width=0.5))))
fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
for i in range(1, 10):   # 축 비율 1:1
    ax = "" if i == 1 else str(i)
    fig.layout[f"yaxis{ax}"].update(scaleanchor=f"x{ax}", scaleratio=1)
fig.update_layout(width=1000, height=660, font=FONT, paper_bgcolor="white", plot_bgcolor="white",
                  margin=dict(l=10, r=10, t=95, b=5), legend=dict(orientation="h", x=0.5, xanchor="center", y=1.13))
for j in range(3):
    ax = "" if j == 0 else str(2 * j + 1) if False else ["", "2", "3"][j]
    fig.layout[f"xaxis{ax}"].update(range=[124.55 * K, 131.0 * K]); fig.layout[f"yaxis{ax}"].update(range=[33.95, 38.7])
for a in fig.layout.annotations:
    a.font = dict(family=FONT["family"], size=19 if a.text in ("CT", "MRI", "유방촬영장치") else 16, color="#222")
fig.write_html(os.path.join(out, "fig3_7.html"), include_plotlyjs=True, config={"staticPlot": True})

# ---------------------------------------------------------------- 깔때기 그림: 기대 대수 vs (실제+0.5)/(기대+0.5)
fig = make_subplots(rows=1, cols=3, subplot_titles=[ko for _, ko in EQ], horizontal_spacing=0.07, shared_yaxes=True)
grid = np.exp(np.linspace(np.log(0.3), np.log(220), 400))
for j, (k, ko) in enumerate(EQ):
    r = R[k]; a = max(ALPHA[k], 1e-6); n = 1 / a
    lo, hi = [], []
    for mu in grid:
        p = n / (n + mu)
        ys = np.arange(0, int(mu * 4 + 30))
        cdf = stats.nbinom.cdf(ys, n, p); sf = stats.nbinom.sf(ys - 1, n, p)   # P(Y<=y), P(Y>=y)
        yl = ys[cdf < 0.05]; yh = ys[sf < 0.05]
        lo.append((yl.max() + 0.5) / (mu + 0.5) if len(yl) else np.nan)
        hi.append((yh.min() + 0.5) / (mu + 0.5) if len(yh) else np.nan)
    fig.add_trace(go.Scatter(x=grid, y=lo, mode="lines", line=dict(color="#C8433A", width=1.5, dash="dot"), showlegend=False,
                             connectgaps=False), row=1, col=j + 1)
    fig.add_trace(go.Scatter(x=grid, y=hi, mode="lines", line=dict(color="#2F6DB5", width=1.5, dash="dot"), showlegend=False),
                  row=1, col=j + 1)
    fig.add_hline(y=1, line=dict(color="#777", width=1.2), row=1, col=j + 1)
    for cat in ["적정범위", "과소", "과잉"]:
        s = r[r["판정"] == cat]
        fig.add_trace(go.Scatter(x=s["기대_음이항"], y=(s["실제"] + 0.5) / (s["기대_음이항"] + 0.5), mode="markers",
                                 name=JN[cat], legendgroup=cat, showlegend=(j == 0),
                                 marker=dict(color=JC[cat] if cat != "적정범위" else "#9A9A9A", size=7 if cat == "적정범위" else 10,
                                             opacity=0.55 if cat == "적정범위" else 0.95, line=dict(width=0))), row=1, col=j + 1)
    fig.update_xaxes(type="log", tickvals=[0.1, 1, 10, 100], ticktext=["0.1", "1", "10", "100"], range=[np.log10(0.03), np.log10(220)],
                     title_text="기대 대수", row=1, col=j + 1)
fig.update_yaxes(type="log", tickvals=[0.1, 0.2, 0.5, 1, 2, 5, 10], ticktext=["0.1", "0.2", "0.5", "1", "2", "5", "10"], range=[np.log10(0.08), np.log10(12)])
fig.update_yaxes(title_text="실제÷기대", row=1, col=1)
fig.update_xaxes(showline=True, linecolor="#888", ticks="outside", gridcolor="#ECECEC", zeroline=False)
fig.update_yaxes(showline=True, linecolor="#888", ticks="outside", gridcolor="#ECECEC", zeroline=False)
fig.update_layout(width=1000, height=480, font=FONT, paper_bgcolor="white", plot_bgcolor="white",
                  margin=dict(l=80, r=25, t=95, b=70), legend=dict(orientation="h", x=0.5, xanchor="center", y=1.22))
for a in fig.layout.annotations:
    a.font = dict(family=FONT["family"], size=19, color="#222")
fig.write_html(os.path.join(out, "fig3_8.html"), include_plotlyjs=True, config={"staticPlot": True})
print("ok")
