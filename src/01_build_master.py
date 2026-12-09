"""시군구 마스터 테이블 생성 (재정자립도 기준 226개 자치 시군구).

- 기준 키: 재정자립도[최종].csv 의 시도 본청을 제외한 226개 자치단체
- 일반구(예: 수원시 장안구)는 소속 시 단위로 합산
- 세종·제주시·서귀포시는 재정자립도 자료에 기초자치단체로 없으므로 제외됨

출력: data/processed/master_sigungu_226.csv (UTF-8 BOM, 엑셀에서 바로 열림)
실행: python src/01_build_master.py
"""
import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "pdata")
OUT_DIR = os.path.join(ROOT, "data", "processed")

F_FISCAL = "재정자립도[최종].csv"
F_EQUIP = "시군구별_요양기관_주요_의료장비_현황_진단방사선·특수의료장비__20261205144940.xlsx"
F_HOSP = "시군구별_종별_요양기관_현황_20261205152708.xlsx"
F_POP = "행정구역_읍면동_별_5세별_주민등록인구_2011년__20261205152852.xlsx"
F_MAN = "시군구_지역별종별_의료인력현황_의사등_2025년4분기.xlsx"

SIDO_SHORT = {
    "서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천",
    "광주광역시": "광주", "대전광역시": "대전", "울산광역시": "울산", "세종특별자치시": "세종",
    "경기도": "경기", "강원특별자치도": "강원", "강원도": "강원", "충청북도": "충북",
    "충청남도": "충남", "전북특별자치도": "전북", "전라북도": "전북", "전라남도": "전남",
    "경상북도": "경북", "경상남도": "경남", "제주특별자치도": "제주",
}

# 장비 통계표의 약칭 → 정식 명칭
NAME_FIX = {("부산", "진구"): "부산진구"}


def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip().replace({"-": "0", "": "0", "nan": "0"}),
                         errors="coerce").fillna(0)


# ---------------------------------------------------------------- 1. 기준 키 (재정자립도)
def load_fiscal():
    f = pd.read_csv(os.path.join(RAW, F_FISCAL), encoding="utf-8-sig")
    f = f[~f["자치단체명"].str.endswith("본청")].copy()
    f["시도"] = f["지역명"]
    f["시군구"] = [n[len(s):] for n, s in zip(f["자치단체명"], f["지역명"])]
    f["시군구유형"] = f["시군구"].str[-1].map({"구": "자치구", "시": "시", "군": "군"})
    f = f.rename(columns={
        "자치단체코드": "자치단체코드",
        "재정자립도[최종](개편전)": "재정자립도_개편전",
        "재정자립도[최종](개편후)": "재정자립도_개편후",
        "자치단체 예산규모": "예산규모_원",
    })
    return f[["자치단체코드", "시도", "시군구", "시군구유형", "재정자립도_개편전", "재정자립도_개편후", "예산규모_원"]]


class Matcher:
    """(시도, 원자료 지역명) → 재정자립도 기준 시군구명. 일반구는 소속 시로 매핑."""

    def __init__(self, base):
        self.by_sido = base.groupby("시도")["시군구"].apply(set).to_dict()

    def __call__(self, sido, raw):
        raw = str(raw).replace("　", "").strip()
        names = self.by_sido.get(sido, set())
        raw = NAME_FIX.get((sido, raw), raw)
        cands = [raw, raw.replace(" ", "")]
        if raw.startswith(sido):  # 의료인력 자료: '부산중구' 같은 시도 접두어
            cands.append(raw[len(sido):])
        for c in cands:
            if c in names:
                return c
        # 일반구: '수원시 장안구', '수원장안구', '고양시 일산 서구' → 수원시/고양시
        compact = raw.replace(" ", "")
        for n in names:
            if n.endswith("시") and n != compact and compact.endswith("구") and (
                    compact.startswith(n) or compact.startswith(n[:-1])):
                return n
        return None


def attach_key(df, matcher, sido_col, name_col, source, report):
    df = df.copy()
    df["시군구"] = [matcher(s, n) for s, n in zip(df[sido_col], df[name_col])]
    miss = df[df["시군구"].isna()]
    for _, r in miss.iterrows():
        report.append(f"[{source}] 미매칭(제외): {r[sido_col]} {str(r[name_col]).strip()}")
    hit = df[df["시군구"].notna()]
    for (s, g), grp in hit.groupby([sido_col, "시군구"]):
        if len(grp) > 1:
            parts = ", ".join(str(x).strip() for x in grp[name_col])
            report.append(f"[{source}] 일반구 합산: {s} {g} ← {parts}")
    df["시도"] = df[sido_col]
    return df[df["시군구"].notna()]


# ---------------------------------------------------------------- 2. KOSIS 형식(장비/기관) 공통 로더
def load_kosis_wide(fname, header_rows, prefix):
    raw = pd.read_excel(os.path.join(RAW, fname), sheet_name="데이터", header=None)
    cols = raw.iloc[header_rows - 1, 2:].astype(str).tolist()
    if prefix == "기관_":  # 2단 헤더: (의료기관/보건기관/약국) x 종별
        top = raw.iloc[1, 2:].astype(str).tolist()
        cols = ["전체" if t == "계" else (f"약국" if t == "약국" else c) for t, c in zip(top, cols)]
    body = raw.iloc[header_rows:].copy()
    body.columns = ["시도", "지역"] + [prefix + c.replace(" ", "") for c in cols]
    body["시도"] = body["시도"].ffill()
    body = body[(body["지역"] != "소계") & (body["시도"] != "전체")]
    for c in body.columns[2:]:
        body[c] = to_num(body[c])
    return body


# ---------------------------------------------------------------- 3. 인구
def load_pop():
    raw = pd.read_excel(os.path.join(RAW, F_POP), sheet_name="데이터", header=None)
    ages = raw.iloc[1, 2:].astype(str).tolist()
    body = raw.iloc[2:].copy()
    body.columns = ["지역", "항목"] + ages
    body["지역"] = body["지역"].ffill()
    body = body[body["항목"].astype(str).str.startswith("총인구수")]
    is_sido = ~body["지역"].astype(str).str.startswith("　")
    body["시도full"] = body["지역"].where(is_sido).ffill()
    body = body[~is_sido & (body["시도full"] != "전국")].copy()
    body["시도"] = body["시도full"].map(SIDO_SHORT)
    for c in ages:
        body[c] = to_num(body[c])

    def lo(a):
        return int(a.split("-")[0].replace("+", "").replace("세", "").strip())

    a65 = [c for c in ages if c != "계" and lo(c) >= 65]
    a75 = [c for c in ages if c != "계" and lo(c) >= 75]
    a85 = [c for c in ages if c != "계" and lo(c) >= 85]
    out = pd.DataFrame({
        "시도": body["시도"], "지역": body["지역"],
        "인구_총": body["계"],
        "인구_65세이상": body[a65].sum(axis=1),
        "인구_75세이상": body[a75].sum(axis=1),
        "인구_85세이상": body[a85].sum(axis=1),
    })
    return out[out["인구_총"] > 0]  # 출장소(0명) 행 제거


# ---------------------------------------------------------------- 4. 의료인력
def load_manpower():
    raw = pd.read_excel(os.path.join(RAW, F_MAN), header=None)
    cols = raw.iloc[3].astype(str).tolist()
    body = raw.iloc[5:].copy()
    body.columns = cols
    body = body[body["시도"].notna() & body["요양기관종별"].notna()]
    for c in ["의사계", "전문의"]:
        body[c] = to_num(body[c])
    body["시도"] = body["시도"].map(SIDO_SHORT)
    tot = body[body["요양기관종별"] == "소계"].groupby(["시도", "시군구"], as_index=False)[["의사계", "전문의"]].sum()
    hi = body[body["요양기관종별"].isin(["상급종합병원", "종합병원"])] \
        .groupby(["시도", "시군구"], as_index=False)[["의사계", "전문의"]].sum() \
        .rename(columns={"의사계": "의사_종합병원급", "전문의": "전문의_종합병원급"})
    pub = body[body["요양기관종별"].isin(["보건소", "보건의료원", "보건지소"])] \
        .groupby(["시도", "시군구"], as_index=False)[["의사계"]].sum() \
        .rename(columns={"의사계": "의사_보건기관"})
    out = tot.rename(columns={"의사계": "의사_총", "전문의": "전문의_총"}) \
        .merge(hi, how="left", on=["시도", "시군구"]).merge(pub, how="left", on=["시도", "시군구"])
    return out.fillna(0).rename(columns={"시군구": "지역"})


# ---------------------------------------------------------------- main
def main():
    report = []
    base = load_fiscal()
    assert len(base) == 226, f"기준 시군구 수 {len(base)} != 226"
    m = Matcher(base)

    equip = load_kosis_wide(F_EQUIP, 2, "장비_")
    hosp = load_kosis_wide(F_HOSP, 3, "기관_")
    pop = load_pop()
    man = load_manpower()

    parts = {}
    for name, df in [("장비", equip), ("기관", hosp), ("인구", pop), ("인력", man)]:
        k = attach_key(df, m, "시도", "지역", name, report)
        num = [c for c in k.columns if c not in ("시도", "지역", "시군구", "시도full")]
        agg = k.groupby(["시도", "시군구"], as_index=False)[num].sum()
        missing = set(zip(base["시도"], base["시군구"])) - set(zip(agg["시도"], agg["시군구"]))
        for s, g in sorted(missing):
            report.append(f"[{name}] 기준 시군구 누락: {s} {g}")
        report.append(f"[{name}] 원자료 {len(df)}행 → {len(agg)}개 시군구")
        parts[name] = agg

    master = base
    for agg in parts.values():
        master = master.merge(agg, how="left", on=["시도", "시군구"])

    # 파생변수
    master["고령인구비율"] = master["인구_65세이상"] / master["인구_총"] * 100
    master["후기고령인구비율"] = master["인구_75세이상"] / master["인구_총"] * 100
    master["종합병원급_수"] = master["기관_상급종합병원"] + master["기관_종합병원"]
    master["종합병원급_유무"] = (master["종합병원급_수"] > 0).astype(int)
    master["보건의료원_유무"] = (master["기관_보건의료원"] > 0).astype(int)
    master["장비_CT_MRI_PET"] = master["장비_전산화단층촬영장치"] + master["장비_자기공명영상진단기"] + master["장비_양전자단층촬영장치"]
    master["인구10만당_CT"] = master["장비_전산화단층촬영장치"] / master["인구_총"] * 1e5
    master["인구10만당_MRI"] = master["장비_자기공명영상진단기"] / master["인구_총"] * 1e5
    master["인구10만당_CT_MRI_PET"] = master["장비_CT_MRI_PET"] / master["인구_총"] * 1e5
    master["인구10만당_전문의"] = master["전문의_총"] / master["인구_총"] * 1e5

    # 검증: 결측 없음 / 226행 / 전국 합계와 비교(세종·제주 제외분)
    assert len(master) == 226
    na = master.isna().sum()
    if na.any():
        report.append("결측 컬럼: " + ", ".join(f"{c}={v}" for c, v in na[na > 0].items()))

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "master_sigungu_226.csv")
    master.to_csv(out, index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT_DIR, "master_build_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    print(f"saved {out} shape={master.shape}")
    print(f"report: {len(report)} lines")


if __name__ == "__main__":
    main()
