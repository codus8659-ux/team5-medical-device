"""시군구별 병상수 → pdata/추가변수_시군구.csv (02 모델의 선택 입력).

원자료: pdata/3.의료기관별상세정보서비스_01_시설정보_2025.12..xlsx
        (건강보험심사평가원 의료기관별 상세정보서비스 - 시설정보, 2025년 12월 기준, 기관 1곳 = 1행)

- 기관별 병상을 01_build_master.py 와 같은 Matcher 로 226개 시군구에 붙여 합산
  (일반구는 소속 시로 합산, 세종·제주는 기준 시군구에 없으므로 제외)
- 병상수 = 입원 병상만 합산
    포함: 일반입원실(상급·일반), 중환자실(성인·소아·신생아), 정신과(폐쇄·개방 × 상급·일반),
          격리병실, 무균치료실
    제외: 분만실·수술실·응급실·물리치료실 (입원 병상이 아니라 시설 내 베드)
- 참고 열(모델에는 들어가지 않음): 병상수_급성기(요양병원·정신병원 제외), 병상수_종합병원급

출력: pdata/추가변수_시군구.csv  (시도, 시군구, 병상수, ... / UTF-8 BOM)
      data/processed/beds_build_report.txt  (매칭 기록)
실행: python src/01c_build_beds.py   (01_build_master.py 다음, 02 모델 전에 실행)
"""
import importlib.util
import os
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_FILE = os.path.join(ROOT, "pdata", "3.의료기관별상세정보서비스_01_시설정보_2025.12..xlsx")
OUT = os.path.join(ROOT, "pdata", "추가변수_시군구.csv")
REPORT = os.path.join(ROOT, "data", "processed", "beds_build_report.txt")

INPATIENT_COLS = [
    "일반입원실상급병상수", "일반입원실일반병상수",
    "성인중환자병상수", "소아중환자병상수", "신생아중환자병상수",
    "정신과폐쇄상급병상수", "정신과폐쇄일반병상수", "정신과개방상급병상수", "정신과개방일반병상수",
    "격리병실병상수", "무균치료실병상수",
]
NOT_ACUTE = {"요양병원", "정신병원"}

# 모델에 들어갈 '병상수' 정의: "전체" = 모든 입원병상, "급성기" = 요양병원·정신병원 제외
# (급성기는 적합도가 더 좋지만 장비와 함께 결정되는 성격이 강함 → 팀에서 결정)
BED_DEF = "전체"
BIG_HOSP = {"상급종합", "종합병원"}


def load_master_module():
    """파일명이 숫자로 시작해 import 문을 쓸 수 없으므로 경로로 불러옴 (Matcher·기준 시군구 재사용)."""
    path = os.path.join(ROOT, "src", "01_build_master.py")
    spec = importlib.util.spec_from_file_location("build_master", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    bm = load_master_module()
    base = bm.load_fiscal()
    assert len(base) == 226, f"기준 시군구 수 {len(base)} != 226"
    matcher = bm.Matcher(base)
    report = []

    df = pd.read_excel(RAW_FILE, dtype=str)
    for c in INPATIENT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["입원병상"] = df[INPATIENT_COLS].sum(axis=1)
    n_all = len(df)
    df = df[df["입원병상"] > 0].copy()
    report.append(f"[원자료] 전체 {n_all}개 기관 중 입원병상 보유 {len(df)}개, "
                  f"병상 합계 {df['입원병상'].sum():,.0f}")

    df["시도"] = df["시도코드명"].str.strip()
    df["급성기"] = df["입원병상"].where(~df["종별코드명"].isin(NOT_ACUTE), 0)
    df["종합병원급"] = df["입원병상"].where(df["종별코드명"].isin(BIG_HOSP), 0)
    # 원자료 지역 단위(일반구 포함)로 먼저 합산 → 지역명 매칭 기록이 지역당 한 줄씩 남도록
    by_area = df.groupby(["시도", "시군구코드명"], as_index=False).agg(
        입원병상=("입원병상", "sum"), 급성기=("급성기", "sum"),
        종합병원급=("종합병원급", "sum"), 기관수=("입원병상", "size"))
    k = bm.attach_key(by_area, matcher, "시도", "시군구코드명", "병상", report)
    lost = by_area["입원병상"].sum() - k["입원병상"].sum()
    report.append(f"[병상] 기준 시군구 밖(세종·제주)으로 제외된 병상 {lost:,.0f}")

    agg = k.groupby(["시도", "시군구"], as_index=False).agg(
        병상수=("입원병상", "sum"),
        병상수_급성기=("급성기", "sum"),
        병상수_종합병원급=("종합병원급", "sum"),
        병상보유기관수=("기관수", "sum"),
    )

    out = base[["시도", "시군구"]].merge(agg, how="left", on=["시도", "시군구"])
    missing = out[out["병상수"].isna()]
    for _, r in missing.iterrows():
        report.append(f"[병상] 입원병상 0 (원자료에 병상 보유기관 없음): {r['시도']} {r['시군구']}")
    num = ["병상수", "병상수_급성기", "병상수_종합병원급", "병상보유기관수"]
    out[num] = out[num].fillna(0).astype(int)
    assert len(out) == 226
    if BED_DEF == "급성기":
        out = out.rename(columns={"병상수": "병상수_전체"}).rename(columns={"병상수_급성기": "병상수"})
    report.append(f"[정의] 모델에 쓰는 병상수 = {BED_DEF}")

    report.append(f"[결과] 226개 시군구, 병상수 합계 {out['병상수'].sum():,}, "
                  f"급성기 {out['병상수_급성기'].sum():,}, 종합병원급 {out['병상수_종합병원급'].sum():,}")
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    print(f"saved {OUT} shape={out.shape}")
    print("\n".join(r for r in report if not r.startswith("[병상] 일반구")))


if __name__ == "__main__":
    main()
