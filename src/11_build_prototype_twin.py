"""트윈 시티 매칭 결과를 프로토타입용 데이터로 변환.

입력: outputs/twin/twin_pairs_{CT,MRI,유방촬영}.csv, twin_levers_*.csv, twin_balance_*.csv  (src/10_twin_city.py 결과)
      outputs/catchment/catchment_*.csv  (관심 지역 전체 목록: 트윈 후보가 하나도 없는 대상까지 세기 위해)
출력: prototype/twin.js  (window.TWIN_DATA = {ct: {...}, mri: {...}, mammo: {...}})

프로토타입의 '사례 비교: 조건이 비슷한 군과 무엇이 다른가' 섹션이 이 파일을 읽는다. 사례 비교이며 가설 검정이 아님.
"""
import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "twin"
OUT = ROOT / "prototype" / "twin.js"
EQUIP = {"ct": "CT", "mri": "MRI", "mammo": "유방촬영"}

# 카드 항목 이름은 10_twin_city.py 의 표시 이름을 그대로 쓴다 (두 파일이 어긋나지 않게 직접 읽어 옴)
_spec = importlib.util.spec_from_file_location("twin10", ROOT / "src" / "10_twin_city.py")
t10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t10)
SEC = {"cond": list(t10.COND), "result": list(t10.RESULT), "lever": list(t10.LEVER)}
ALL_ITEMS = SEC["cond"] + SEC["result"] + SEC["lever"]


def num(v):
    return None if pd.isna(v) else round(float(v), 4)


def build(label):
    pairs = pd.read_csv(SRC / f"twin_pairs_{label}.csv", encoding="utf-8-sig")
    lev = pd.read_csv(SRC / f"twin_levers_{label}.csv", encoding="utf-8-sig")
    bal = pd.read_csv(SRC / f"twin_balance_{label}.csv", encoding="utf-8-sig")
    cat = pd.read_csv(ROOT / "outputs" / "catchment" / f"catchment_{label}.csv", encoding="utf-8-sig")
    targets = sorted(cat.loc[cat["관심지역"].astype(bool), "지역명"])

    out_pairs = [{
        "t": r["대상"], "rank": int(r["순위"]), "w": r["트윈"], "dist": num(r["조건거리"]),
        "q": r["매칭품질"], "within": r["허용범위"],
        "tv": {k: num(r[f"대상|{k}"]) for k in ALL_ITEMS},   # 대상 값 (표시 이름 → 값)
        "wv": {k: num(r[f"트윈|{k}"]) for k in ALL_ITEMS},   # 트윈 값
    } for _, r in pairs.iterrows()]
    out_lev = [{
        "name": r["구조(바꿀 수 있는 것)"], "t": num(r["대상 중앙값"]), "w": num(r["트윈 중앙값"]),
        "more": r["트윈 평균이 더 많은 대상"],
        "p": None if str(r["Wilcoxon p"]) == "-" else num(r["Wilcoxon p"]),
    } for _, r in lev.iterrows()]
    out_bal = [{"cond": r["조건"], "before": num(r["매칭 전 SMD"]), "after": num(r["매칭 후 SMD"])}
               for _, r in bal.iterrows()]
    none = sorted(pairs.loc[pairs["허용범위"] != "안", "대상"].unique())
    usable = sorted(pairs.loc[(pairs["매칭품질"] != "참고용") & (pairs["허용범위"] == "안"), "대상"].unique())
    return {"targets": targets, "usable": usable, "pairs": out_pairs, "levers": out_lev,
            "balance": out_bal, "none": none, "sec": SEC}


def main():
    data = {k: build(v) for k, v in EQUIP.items()}
    js = ("// generated from outputs/twin/twin_*.csv by src/11_build_prototype_twin.py\n"
          "window.TWIN_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    OUT.write_text(js, encoding="utf-8")
    for k, v in data.items():
        print(f"{EQUIP[k]}: 관심 지역(대상) {len(v['targets'])}곳, 짝 {len(v['pairs'])}개, "
              f"비교 가능(품질 좋음·보통) {len(v['usable'])}곳, 같은 조건의 우수 군 없음 {', '.join(v['none']) or '없음'}")


if __name__ == "__main__":
    main()
