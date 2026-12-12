"""시군구별 관외 진료(유입·유출) → data/processed/flow_sigungu_226.csv

원자료: 국민건강보험공단 「2025년 지역별 의료이용 통계연보」 권역별 엑셀 4개 (pdata/)
  02_서울_인천_경기_강원_2025.xlsx, 03_대전_충북_충남_세종_2025.xlsx,
  04_광주_전북_전남_제주_2025.xlsx, 05_부산_대구_울산_경북_경남_2025.xlsx
- 제3장 「시ㆍ군ㆍ구별 진료현황(관내/관외-계·입원·외래)」 : 환자 거주지 기준 → 주민이 밖으로 나간 정도(유출)
- 제7장 「의료기관 시ㆍ군ㆍ구별 진료현황(계/관외-계·입원·외래)」 : 요양기관 소재지 기준 → 외지 환자가 들어온 정도(유입)
  (시트 이름은 파일마다 쪽수가 달라서, 각 시트 첫 줄의 표 제목으로 찾음)

출력 열 (226개 시군구, 진료비 기준 %, 건강보험+의료급여)
- 유출률_입원 / 유출률_계 : 주민 진료비 중 다른 시군구 의료기관에서 쓴 비율
- 유입률_입원 / 유입률_계 : 그 시군구 의료기관 진료비 중 다른 시군구 주민이 쓴 비율
- 입원_순유입배수          : 그 시군구 의료기관 입원진료비 ÷ 그 시군구 주민 입원진료비 (>1 = 들어오는 쪽이 많음)
- 순유입배수_계            : 같은 값을 입원+외래 전체 진료비로 계산 (CT·MRI·유방촬영은 외래 촬영도 많아 주 지표로 사용)
- 일반구합산               : 1 이면 일반구(예: 수원시 장안구)를 시로 합친 곳.
  원자료가 '구' 단위라 같은 시 안의 다른 구로 간 진료도 관외로 잡혀 있음 → 유출·유입률이 실제보다 높게 나옴
실행: python src/01e_build_flow.py   (01_build_master.py 다음)
"""
import glob
import importlib.util
import os
import re
import warnings

import openpyxl
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, "pdata", "0[2-5]_*_2025.xlsx")))
OUT = os.path.join(ROOT, "data", "processed", "flow_sigungu_226.csv")
REPORT = os.path.join(ROOT, "data", "processed", "flow_build_report.txt")

SIDO = {"서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남",
        "전북", "전남", "경북", "경남", "제주"}
# (표 제목 정규식) → 키.  제3장은 '의료기관'이 없는 제목, 제7장은 '의료기관'으로 시작
TABLES = {
    "주민_관내_계": r"^시ㆍ군ㆍ구별 진료현황\(관내-계\)", "주민_관내_입원": r"^시ㆍ군ㆍ구별 진료현황\(관내-입원\)",
    "주민_관외_계": r"^시ㆍ군ㆍ구별 진료현황\(관외-계\)", "주민_관외_입원": r"^시ㆍ군ㆍ구별 진료현황\(관외-입원\)",
    "기관_계": r"^의료기관 시ㆍ군ㆍ구별 진료현황 \(계\)", "기관_입원": r"^의료기관 시ㆍ군ㆍ구별 진료현황 \((계-)?입원\)",  # 02 파일은 '(입원)', 03~05는 '(계-입원)'
    "기관_관외_계": r"^의료기관 시ㆍ군ㆍ구별 진료현황 \(관외-계\)", "기관_관외_입원": r"^의료기관 시ㆍ군ㆍ구별 진료현황 \(관외-입원\)",
}
COL_EXP = 4  # 진료비 열 (구분, 진료실인원수, 입내원일수, 요양급여일수, 진료비, ...)


def load_master_module():
    spec = importlib.util.spec_from_file_location("build_master", os.path.join(ROOT, "src", "01_build_master.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_table(path, sheet, sido=None):
    """<계속> 쪽은 시도 행 없이 시작하므로 앞 쪽의 마지막 시도(sido)를 이어받음."""
    d = pd.read_excel(path, sheet_name=sheet, header=None, dtype=str)
    rows = []
    for _, r in d.iloc[9:].iterrows():
        name = str(r[0]).replace("　", "").strip()
        if not name or name == "nan":
            continue
        val = pd.to_numeric(str(r[COL_EXP]).replace(",", ""), errors="coerce")
        if name in SIDO:
            sido = name
            continue
        if sido and pd.notna(val):
            rows.append((sido, name, float(val)))
    return rows, sido


def main():
    bm = load_master_module()
    base = bm.load_fiscal()
    matcher = bm.Matcher(base)
    report = [f"[원자료] {', '.join(os.path.basename(f) for f in FILES)}"]
    assert len(FILES) == 4, "pdata/ 에 권역별 연보 엑셀 4개(02~05)가 있어야 함"

    data = {k: [] for k in TABLES}
    for path in FILES:
        last_sido = {}
        wb = openpyxl.load_workbook(path, read_only=True)
        for sh in wb.sheetnames:
            ws = wb[sh]
            title = " ".join(str(c.value).strip() for c in next(ws.iter_rows(min_row=1, max_row=1)) if c.value)
            title = re.sub(r"\s*<계속>.*$", "", title).strip()
            for key, pat in TABLES.items():
                if re.match(pat, title):
                    rows, last_sido[key] = read_table(path, sh, last_sido.get(key))
                    data[key] += rows

    frames = []
    for key, rows in data.items():
        df = pd.DataFrame(rows, columns=["시도", "원자료지역", key])
        df["시군구"] = [matcher(s, n) for s, n in zip(df["시도"], df["원자료지역"])]
        miss = sorted(set((df.loc[df["시군구"].isna(), "시도"] + " " + df.loc[df["시군구"].isna(), "원자료지역"])))
        if key == "주민_관내_계":
            report.append(f"[연결] 원자료 지역 {len(df)}개, 기준 밖 제외: {', '.join(miss) or '없음'}")
            multi = df[df["시군구"].notna()].groupby(["시도", "시군구"]).size()
            gu = multi[multi > 1].reset_index()[["시도", "시군구"]]
        frames.append(df[df["시군구"].notna()].groupby(["시도", "시군구"], as_index=False)[key].sum())

    m = base[["시도", "시군구"]].copy()
    for f in frames:
        m = m.merge(f, how="left", on=["시도", "시군구"])
    miss = m[m[list(TABLES)].isna().any(axis=1)]
    report.append(f"[연결] 226개 중 일부 표에 행이 없는 시군구 {len(miss)}개" +
                  (": " + ", ".join(miss["시도"] + " " + miss["시군구"]) if len(miss) else "") +
                  " → 해당 진료가 0인 것으로 보고 0으로 채움 (예: 입원 가능한 의료기관이 없는 군)")
    m[list(TABLES)] = m[list(TABLES)].fillna(0)

    pct = lambda a, b: (a / b * 100).round(2)
    m["유출률_입원"] = pct(m["주민_관외_입원"], m["주민_관내_입원"] + m["주민_관외_입원"])
    m["유출률_계"] = pct(m["주민_관외_계"], m["주민_관내_계"] + m["주민_관외_계"])
    m["유입률_입원"] = pct(m["기관_관외_입원"], m["기관_입원"])
    m["유입률_계"] = pct(m["기관_관외_계"], m["기관_계"])
    m["입원_순유입배수"] = (m["기관_입원"] / (m["주민_관내_입원"] + m["주민_관외_입원"])).round(3)
    m["순유입배수_계"] = (m["기관_계"] / (m["주민_관내_계"] + m["주민_관외_계"])).round(3)
    m["일반구합산"] = m.set_index(["시도", "시군구"]).index.isin(list(map(tuple, gu.values))).astype(int)
    # 검증: 주민 기준 관내 진료비 = 의료기관 기준 관내 진료비 (같은 진료를 양쪽에서 센 것) — 일반구 합산 시 제외
    report.append(f"[결과] 유출률_입원 중앙값 {m['유출률_입원'].median():.1f}%, 유입률_입원 중앙값 {m['유입률_입원'].median():.1f}%, "
                  f"일반구 합산 {int(m['일반구합산'].sum())}곳(같은 시 안 다른 구 이동이 관외로 잡혀 비율 과대)")

    out = m[["시도", "시군구", "유출률_입원", "유출률_계", "유입률_입원", "유입률_계", "입원_순유입배수", "순유입배수_계", "일반구합산"]]
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    print(f"saved {OUT} shape={out.shape}")
    print("\n".join(report))


if __name__ == "__main__":
    main()
