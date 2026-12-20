"""거리(생활권) 재판정 결과를 프로토타입용 데이터로 변환.

입력: outputs/catchment/sensitivity_{CT,MRI,유방촬영}.csv  (src/03b_catchment_sensitivity.py 결과)
출력: prototype/catchment.js  (window.CATCH_DATA = {ct: [...], mri: [...], mammo: [...]})

프로토타입의 '보완 분석: 생활권으로 다시 본 과소 지역' 챕터가 이 파일을 읽는다.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "catchment"
OUT = ROOT / "prototype" / "catchment.js"
EQUIP = {"ct": "CT", "mri": "MRI", "mammo": "유방촬영"}
METHODS = ["기본(30km)", "거리감쇠(가우시안 30km)", "등급별(상급종합 100km)"]


def num(v):
    return None if pd.isna(v) else round(float(v), 3)


def rows(eq_name):
    df = pd.read_csv(SRC / f"sensitivity_{eq_name}.csv", encoding="utf-8")
    out = []
    for _, r in df.iterrows():
        out.append({
            "name": r["지역명"],
            "n": num(r["행정_실제"]),
            "exp": num(r["기대"]),                       # 수요 기준(M1) 기대 대수
            "vM2": r["대시보드판정(M2)"],
            "vAdm": r["행정_판정"],                      # 행정구역 경계 안 장비 기준 판정
            "v20": r["판정_20km"],
            "c30": num(r["거리_30km"]),                  # 30km 생활권 장비(2SFCA 배분)
            "v45": r["판정_45km"],
            "vDist": r["거리_판정"],                     # 30km 생활권 판정
            "cat": r["분류"],
            "ratio": num(r["거리/기대"]),
            "island": num(r["비연륙섬_인구비율"]),
            "out": num(r["유출률_계"]),
            "net": num(r["순유입배수_계"]),
            "merged": int(r["일반구합산"]),
            "hub": num(r["거점거리_평균_km"]),
            "tert": num(r["상급종합거리_평균_km"]),
            "concern": bool(r["관심지역"]),
            "m": [r[f"분류|{m}"] for m in METHODS],    # 생활권 세 방식의 분류
        })
    return out


def main():
    data = {k: rows(v) for k, v in EQUIP.items()}
    js = ("// generated from outputs/catchment/sensitivity_*.csv by src/08_build_prototype_catchment.py\n"
          "window.CATCH_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    OUT.write_text(js, encoding="utf-8")
    for k, v in data.items():
        print(f"{EQUIP[k]}: {len(v)}개 시군구, 관심 지역 {sum(r['concern'] for r in v)}곳")


if __name__ == "__main__":
    main()
