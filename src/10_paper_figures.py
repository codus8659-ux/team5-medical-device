"""3장 결과 그래프(HTML)를 만든다. 이후 Edge headless로 PNG 저장 → outputs/figures/fig3_*.png.
사용: python src/10_paper_figures.py [repo_root] [out_dir]  (기본: 저장소, outputs/figures)"""
import sys, os, json, importlib.util
import numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "outputs", "figures")
os.makedirs(out, exist_ok=True)
spec = importlib.util.spec_from_file_location("ht", os.path.join(root, "src", "04_hypothesis_tests.py"))
ht = importlib.util.module_from_spec(spec); spec.loader.exec_module(ht)
df, opt = ht.em.load_data(); specs = ht.em.build_specs(opt)
HO = os.path.join(root, "outputs", "hypothesis")

EQ = [("CT", "장비_전산화단층촬영장치", "CT"), ("MRI", "장비_자기공명영상진단기", "MRI"), ("유방촬영", "장비_유방촬영용장치", "유방촬영장치")]
ECOL = {"CT": "#3B6EA5", "MRI": "#C0504D", "유방촬영": "#5B8C5A"}
TYPES = [("대도시형", "대도시형"), ("지방중소도시형", "지방중소도시형"), ("초고령농어촌형", "초고령 농어촌형")]
TCOL = {"대도시형": "#3B6EA5", "지방중소도시형": "#E0A030", "초고령농어촌형": "#6E9B4E"}
FONT = dict(family="Malgun Gothic, 맑은 고딕, sans-serif", size=18, color="#222")
stats = {}


def base_layout(fig, w, h, **kw):
    fig.update_layout(width=w, height=h, font=FONT, paper_bgcolor="white", plot_bgcolor="white",
                      margin=dict(l=70, r=25, t=60, b=60), **kw)
    fig.update_xaxes(showline=True, linecolor="#888", ticks="outside", gridcolor="#ECECEC", zeroline=False)
    fig.update_yaxes(showline=True, linecolor="#888", ticks="outside", gridcolor="#ECECEC", zeroline=False)
    for a in fig.layout.annotations:   # 부분 그림 제목
        a.font = dict(family=FONT["family"], size=19, color="#222")


def save(fig, name):
    fig.write_html(os.path.join(out, name + ".html"), include_plotlyjs=True, full_html=True,
                   config={"staticPlot": True})


# ---------------------------------------------------------------- 그림 3-1 지역 유형별 인구 10만 명당 대수 분포
fig = make_subplots(rows=1, cols=3, subplot_titles=[e[2] for e in EQ], horizontal_spacing=0.07)
for j, (k, col, ko) in enumerate(EQ):
    v = df[col] / df["인구_총"] * 1e5
    for t, tko in TYPES:
        s = v[df["지역유형"] == t]
        stats[f"med_{k}_{t}"] = round(float(s.median()), 2)
        stats[f"iqr_{k}_{t}"] = [round(float(s.quantile(.25)), 2), round(float(s.quantile(.75)), 2)]
        fig.add_trace(go.Box(y=s, name=tko.replace(" ", "<br>") if " " in tko else tko.replace("지방", "지방<br>"),
                             marker=dict(color=TCOL[t], size=4, opacity=0.55), line=dict(color=TCOL[t], width=2),
                             fillcolor="rgba(0,0,0,0)", boxpoints="all", jitter=0.45, pointpos=0, showlegend=False),
                      row=1, col=j + 1)
fig.update_yaxes(title_text="인구 10만 명당 대수", row=1, col=1)
base_layout(fig, 1000, 470)
save(fig, "fig3_1")

# ---------------------------------------------------------------- 그림 3-2 실제 대수 vs 기대 대수 (M1, M2)
TV = [0, 1, 2, 5, 10, 20, 50, 100]
fig = make_subplots(rows=2, cols=3, horizontal_spacing=0.07, vertical_spacing=0.13,
                    subplot_titles=[f"{e[2]} · M1 수요 모형" for e in EQ] + [f"{e[2]} · M2 인프라 모형" for e in EQ])
for j, (k, col, ko) in enumerate(EQ):
    r = pd.read_csv(os.path.join(root, "outputs", "expected_model", f"residuals_{k}.csv"))
    for i, c in enumerate(["기대_M1수요", "기대_음이항"]):
        x, y = r[c] + 1, r["실제"] + 1
        corr = np.corrcoef(np.log(x), np.log(y))[0, 1]
        stats[f"r_{k}_{'M1' if i == 0 else 'M2'}"] = round(float(corr), 3)
        mx = max(x.max(), y.max()) * 1.15
        fig.add_trace(go.Scatter(x=[1, mx], y=[1, mx], mode="lines", line=dict(color="#999", dash="dash", width=1.5),
                                 showlegend=False, hoverinfo="skip"), row=i + 1, col=j + 1)
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", showlegend=False,
                                 marker=dict(color=ECOL[k], size=6, opacity=0.55, line=dict(width=0))), row=i + 1, col=j + 1)
        fig.add_annotation(x=0.05, y=0.95, xref=f"x{i * 3 + j + 1 if i * 3 + j else ''} domain",
                           yref=f"y{i * 3 + j + 1 if i * 3 + j else ''} domain", text=f"상관계수 {corr:.2f}",
                           showarrow=False, xanchor="left", yanchor="top", font=dict(size=17, color="#222"),
                           bgcolor="rgba(255,255,255,0.8)")
        fig.update_xaxes(type="log", tickvals=[t + 1 for t in TV], ticktext=[str(t) for t in TV], range=[0, np.log10(mx)],
                         row=i + 1, col=j + 1)
        fig.update_yaxes(type="log", tickvals=[t + 1 for t in TV], ticktext=[str(t) for t in TV], range=[0, np.log10(mx)],
                         row=i + 1, col=j + 1)
for j in range(3):
    fig.update_xaxes(title_text="기대 대수", row=2, col=j + 1)
fig.update_yaxes(title_text="실제 대수", row=1, col=1); fig.update_yaxes(title_text="실제 대수", row=2, col=1)
base_layout(fig, 1000, 720)
save(fig, "fig3_2")

# ---------------------------------------------------------------- 그림 3-3 인프라 변수 IRR 숲그림
c = pd.read_csv(os.path.join(HO, "H1_infra_coef.csv"))
VARS = [("종합병원급_유무", "종합병원급 유무"), ("log1p_종합병원급_수", "종합병원급 수(로그)"), ("log_병원밀도", "병원 밀도(로그)"),
        ("log_의원밀도", "의원 밀도(로그)"), ("인구1천당_병상", "병상 밀도(인구 천 명당)")]
fig = go.Figure()
for j, (k, col, ko) in enumerate(EQ):
    s = c[c["장비"] == k].set_index("변수")
    ys = [len(VARS) - 1 - i + (0.22 - j * 0.22) for i in range(len(VARS))]
    irr = [s.loc[v, "IRR"] for v, _ in VARS]; lo = [s.loc[v, "IRR_하한"] for v, _ in VARS]; hi = [s.loc[v, "IRR_상한"] for v, _ in VARS]
    fig.add_trace(go.Scatter(x=irr, y=ys, mode="markers", name=ko,
                             marker=dict(color=ECOL[k], size=11, symbol=["circle", "square", "diamond"][j]),
                             error_x=dict(type="data", symmetric=False, array=np.array(hi) - irr, arrayminus=np.array(irr) - lo,
                                          color=ECOL[k], thickness=2.2, width=5)))
fig.add_vline(x=1, line=dict(color="#666", dash="dash", width=1.5))
fig.update_xaxes(type="log", title_text="발생률비(IRR, 로그 눈금)",
                 tickvals=[0.7, 0.8, 1, 1.25, 1.5, 2, 2.5], ticktext=["0.7", "0.8", "1", "1.25", "1.5", "2", "2.5"])
fig.update_yaxes(tickvals=list(range(len(VARS))), ticktext=[n for _, n in VARS][::-1], range=[-0.6, len(VARS) - 0.4])
base_layout(fig, 1000, 520, legend=dict(orientation="h", x=0.5, xanchor="center", y=1.1))
fig.update_layout(margin=dict(l=230, r=30, t=60, b=75))
save(fig, "fig3_3")

# ---------------------------------------------------------------- 그림 3-4 기준별 로렌츠 곡선
fig = make_subplots(rows=1, cols=3, subplot_titles=[e[2] for e in EQ], horizontal_spacing=0.07)
LS = [("A_인구10만당", "A 인구 10만 명당", "#888888", "solid"), ("C_실제/기대(M1수요)", "C 실제÷기대(M1)", "#E0A030", "dot"),
      ("B_실제/기대(M2인프라)", "B 실제÷기대(M2)", "#3B6EA5", "solid")]
for j, (k, col, ko) in enumerate(EQ):
    b = ht.inequality_bases(df, specs, col)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#BBB", width=1.2), showlegend=False), row=1, col=j + 1)
    for key, nm, colr, dash in LS:
        v = np.sort(np.asarray(b[key], float)); n = len(v)
        xs = np.concatenate([[0], np.arange(1, n + 1) / n]); ys = np.concatenate([[0], np.cumsum(v) / v.sum()])
        g = ht.gini(v); stats[f"gini_{k}_{key[0]}"] = round(float(g), 3)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=nm, legendgroup=nm, showlegend=(j == 0),
                                 line=dict(color=colr, width=2.6, dash=dash)), row=1, col=j + 1)
    fig.add_annotation(x=0.04, y=0.96, xref=f"x{j + 1 if j else ''} domain", yref=f"y{j + 1 if j else ''} domain", showarrow=False,
                       xanchor="left", yanchor="top", align="left", font=dict(size=16.5),
                       text=f"지니계수<br>A {stats[f'gini_{k}_A']:.3f}<br>C {stats[f'gini_{k}_C']:.3f}<br>B {stats[f'gini_{k}_B']:.3f}")
    fig.update_xaxes(title_text="지역 누적 비율", range=[0, 1], tickformat=".0%", row=1, col=j + 1)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", row=1, col=j + 1)
fig.update_yaxes(title_text="값의 누적 비율", row=1, col=1)
base_layout(fig, 1000, 470, legend=dict(orientation="h", x=0.5, xanchor="center", y=1.2))
fig.update_layout(margin=dict(l=70, r=25, t=95, b=60))
save(fig, "fig3_4")

# ---------------------------------------------------------------- 그림 3-5 지역 유형별 요인 IRR
c = pd.read_csv(os.path.join(HO, "H3_by_type_coef.csv"))
F = ["인구 규모(log)", "고령인구 비율", "재정자립도", "종합병원급 유무"]
FKO = ["인구 규모(로그)", "고령인구 비율", "재정자립도", "종합병원급 유무"]
fig = make_subplots(rows=1, cols=3, subplot_titles=[e[2] for e in EQ], horizontal_spacing=0.05, shared_yaxes=True)
for j, (k, col, ko) in enumerate(EQ):
    for ti, (t, tko) in enumerate(TYPES):
        s = c[(c["장비"] == k) & (c["지역유형"] == t)].set_index("변수")
        ys = [len(F) - 1 - i + (0.2 - ti * 0.2) for i in range(len(F))]
        sig = [s.loc[f, "p값"] < 0.05 for f in F]
        fig.add_trace(go.Scatter(x=[s.loc[f, "IRR"] for f in F], y=ys, mode="markers", name=tko, legendgroup=tko,
                                 showlegend=(j == 0),
                                 marker=dict(size=12, color=[TCOL[t] if g else "white" for g in sig],
                                             line=dict(color=TCOL[t], width=2.2))), row=1, col=j + 1)
    fig.add_vline(x=1, line=dict(color="#666", dash="dash", width=1.3), row=1, col=j + 1)
    fig.update_xaxes(type="log", tickvals=[0.8, 1, 1.5, 2, 3, 5], ticktext=["0.8", "1", "1.5", "2", "3", "5"], range=[np.log10(0.75), np.log10(6)],
                     title_text="발생률비(IRR)", row=1, col=j + 1)
fig.update_yaxes(tickvals=list(range(len(F))), ticktext=FKO[::-1], range=[-0.6, len(F) - 0.4])
base_layout(fig, 1000, 460, legend=dict(orientation="h", x=0.5, xanchor="center", y=1.22))
fig.update_layout(margin=dict(l=175, r=25, t=100, b=90))
save(fig, "fig3_5")

# ---------------------------------------------------------------- 그림 3-6 초고령 농어촌형 표준화 계수
c = pd.read_csv(os.path.join(HO, "H4_std_coef.csv"))
fig = go.Figure()
for j, (k, col, ko) in enumerate(EQ):
    s = c[c["장비"] == k].set_index("변수")
    vals = [s.loc[f, "표준화계수"] for f in F]; sig = [s.loc[f, "p값"] < 0.05 for f in F]
    fig.add_trace(go.Bar(y=FKO, x=vals, orientation="h", name=ko,
                         marker=dict(color=[ECOL[k] if g else "white" for g in sig], line=dict(color=ECOL[k], width=2)),
                         text=[f"{v:.2f}" for v in vals], textposition="outside", textfont=dict(size=16)))
fig.add_vline(x=0, line=dict(color="#444", width=1.5))
fig.update_yaxes(autorange="reversed")
fig.update_xaxes(title_text="표준화 계수", range=[-0.2, 0.68])
base_layout(fig, 1000, 470, barmode="group", bargap=0.25, legend=dict(orientation="h", x=0.5, xanchor="center", y=1.12))
fig.update_layout(margin=dict(l=175, r=30, t=60, b=75))
save(fig, "fig3_6")

print(json.dumps(stats, ensure_ascii=False))
