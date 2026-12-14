"""모형 진단 (3순위 보완): 02 기대 장비 수 모델과 04 가설 검정의 가정 점검 → outputs/diagnostics/

1) VIF (다중공선성) : 설명변수끼리 너무 비슷해 계수가 불안정해지지 않는가
   - M1 수요 모형, M2 인프라 모형(주 모형) : 226개 시군구 전체
   - H3·H4 4변수(인구·고령·재정자립도·종합병원급 유무) : 전체 + 지역유형별
   - 기준: 10 이상이면 심각, 5~10이면 주의 (일반적 기준)
   (다음 항목은 이후 단계에서 추가: Moran's I, 0대 지역 점검, H4 전체 표본 상호작용)

출력: outputs/diagnostics/vif.csv
실행: python src/09_model_diagnostics.py   (02 실행 후)
"""
import importlib.util
import os
import warnings

import numpy as np
import pandas as pd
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


if __name__ == "__main__":
    main()
