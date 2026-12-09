"""시군구 경계(226개 자치 시군구) 생성 — 대시보드 지도용

원자료: pdata/geo/raw/HangJeongDong_ver20251231.geojson
        (github.com/vuski/admdongkor, 통계청 행정동 경계 2025-12-31 기준)
처리  : 행정동 → 시군구로 합치기(dissolve). 일반구(수원시장안구 등)는 소속 시로 합침.
        마스터의 자치단체코드(행안부 코드)는 경계의 시군구코드(SIG_CD)와 체계가 달라 '시도+시군구명'으로 연결.
출력  : pdata/geo/sigungu_226.geojson  (속성: 지역명 = '서울 종로구' 형식, 웹용으로 단순화)
실행  : .venv\\Scripts\\python.exe src/01b_build_boundary.py
"""
import os
import sys

import geopandas as gpd
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "pdata", "geo", "raw", "HangJeongDong_ver20251231.geojson")
MASTER = os.path.join(ROOT, "data", "processed", "master_sigungu_226.csv")
OUT = os.path.join(ROOT, "pdata", "geo", "sigungu_226.geojson")
SIMPLIFY_M = 150  # 단순화 허용오차(미터) — 시군구 단위 지도에 충분, 파일 크기 축소

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SIDO_SHORT = __import__("01_build_master").SIDO_SHORT


def main():
    master = pd.read_csv(MASTER, encoding="utf-8-sig")
    names = master.groupby("시도")["시군구"].apply(set).to_dict()

    g = gpd.read_file(RAW)
    g["시도"] = g["sidonm"].map(SIDO_SHORT)

    def match(sido, sgg):
        cands = names.get(sido, set())
        if sgg in cands:
            return sgg
        for n in cands:  # 일반구: '수원시장안구' → '수원시'
            if n.endswith("시") and sgg.startswith(n) and sgg != n:
                return n
        return None

    g["시군구"] = [match(s, n) for s, n in zip(g["시도"], g["sggnm"])]
    miss = g[g["시군구"].isna()][["sidonm", "sggnm"]].drop_duplicates()
    print("경계 미연결(제외):", ", ".join(miss["sidonm"] + " " + miss["sggnm"]) or "없음")
    g = g[g["시군구"].notna()]
    g["지역명"] = g["시도"] + " " + g["시군구"]

    d = g[["지역명", "geometry"]].dissolve(by="지역명").reset_index()
    d["geometry"] = d.to_crs(5179).simplify(SIMPLIFY_M).to_crs(4326).buffer(0)
    missing = set(master["시도"] + " " + master["시군구"]) - set(d["지역명"])
    print(f"시군구 경계 {len(d)}개 / 마스터 226개, 경계 없는 시군구: {sorted(missing) or '없음'}")
    d.to_file(OUT, driver="GeoJSON", COORDINATE_PRECISION=5)
    print("saved", OUT, f"{os.path.getsize(OUT) / 1e6:.1f}MB")


if __name__ == "__main__":
    main()
