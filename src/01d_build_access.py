"""시군구별 거점병원 접근성(직선거리) → data/processed/access_sigungu_226.csv

원자료 (모두 2025년 12월 기준)
- pdata/1.병원정보서비스2025.12..xlsx                 : 심평원 전국 병의원 현황, 기관별 좌표(X=경도, Y=위도)
- pdata/건강보험심사평가원_의료장비 상세 현황_20251231.zip : 기관별 보유 장비 (요양기호로 연결)
- pdata/geo/raw/HangJeongDong_ver20251231.geojson     : 행정동 경계 (01b와 같은 파일, git 제외 → README 참고해 받기)

정의
- 거점 = 종합병원급(상급종합·종합병원) 중 CT 보유 기관
- 출발점 = 시군구 안 행정동들의 중심점 (사람 사는 곳은 행정동이 잘게 나뉘므로 시군구 면적 중심보다 현실적)
- 거리 = 직선거리(km). 도로 거리가 아니므로 섬·산악 지역은 실제 이동거리보다 짧게 나옴

출력 열 (시군구별, 행정동 중심점 기준)
- 거점거리_평균_km     : 가장 가까운 거점까지 거리의 평균 (시군구 안 거점 포함)
- 거점거리_최대_km     : 가장 먼 행정동의 거점까지 거리 (시군구 안 사각지대)
- 관외거점거리_평균_km : 다른 시군구(세종·제주 포함)에 있는 가장 가까운 거점까지 평균 거리 = '인접 거점 접근성'
- 거점수_30km          : 30km 안에 있는 거점 수의 평균
- MRI거리_평균_km      : 가장 가까운 MRI 보유기관(종별 무관)까지 평균 거리
- 상급종합거리_평균_km : 가장 가까운 상급종합병원까지 평균 거리 (권역 거점 접근성, 장거리 진료 의존도 해석용)
- 관내거점수           : 시군구 안 거점 수
실행: python src/01d_build_access.py   (01_build_master.py 다음)
"""
import importlib.util
import os
import warnings
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_HOSP = os.path.join(ROOT, "pdata", "1.병원정보서비스2025.12..xlsx")
F_EQUIP = os.path.join(ROOT, "pdata", "건강보험심사평가원_의료장비 상세 현황_20251231.zip")
F_DONG = os.path.join(ROOT, "pdata", "geo", "raw", "HangJeongDong_ver20251231.geojson")
OUT = os.path.join(ROOT, "data", "processed", "access_sigungu_226.csv")
REPORT = os.path.join(ROOT, "data", "processed", "access_build_report.txt")

BIG_HOSP = {"상급종합", "종합병원"}
CT, MRI = "B108", "B301"
RADIUS_KM = 30
CRS_M = 5179  # 미터 단위 좌표계 (Korea 2000 / Unified CS)


def load_master_module():
    spec = importlib.util.spec_from_file_location("build_master", os.path.join(ROOT, "src", "01_build_master.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_xy(lon, lat):
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(CRS_M)
    return np.c_[pts.x, pts.y]


def main():
    bm = load_master_module()
    base = bm.load_fiscal()
    matcher = bm.Matcher(base)
    report = []

    # ---- 1. 기관 좌표 + 보유 장비
    h = pd.read_excel(F_HOSP, dtype=str, usecols=["암호화요양기호", "요양기관명", "종별코드명", "시도코드명",
                                                  "시군구코드명", "좌표(X)", "좌표(Y)"])
    h["x"] = pd.to_numeric(h["좌표(X)"], errors="coerce")
    h["y"] = pd.to_numeric(h["좌표(Y)"], errors="coerce")
    with zipfile.ZipFile(F_EQUIP) as z:
        name = [i.filename for i in z.infolist() if i.filename.lower().endswith(".csv")][0]
        e = pd.read_csv(z.open(name), encoding="cp949", dtype=str, usecols=["암호화된 요양기호", "장비대분류코드"])
    has = e.groupby("암호화된 요양기호")["장비대분류코드"].apply(set)
    h["CT"] = h["암호화요양기호"].map(lambda k: CT in has.get(k, set()))
    h["MRI"] = h["암호화요양기호"].map(lambda k: MRI in has.get(k, set()))
    n_ct_equip = e.loc[e["장비대분류코드"] == CT, "암호화된 요양기호"].nunique()
    report.append(f"[장비 연결] CT 보유기관 장비자료 {n_ct_equip}곳 중 좌표자료와 연결 {int(h['CT'].sum())}곳")

    hub = h[h["종별코드명"].isin(BIG_HOSP) & h["CT"] & h["x"].notna()].copy()
    mri = h[h["MRI"] & h["x"].notna()].copy()
    tert = h[(h["종별코드명"] == "상급종합") & h["x"].notna()].copy()
    hub["시도"] = hub["시도코드명"].str.strip()
    hub["시군구"] = [matcher(s, n) for s, n in zip(hub["시도"], hub["시군구코드명"])]
    hub["지역명"] = (hub["시도"] + " " + hub["시군구"]).where(hub["시군구"].notna(), "기준밖")
    report.append(f"[상급종합] {len(tert)}곳")
    report.append(f"[거점] 종합병원급 CT 보유 {len(hub)}곳 (세종·제주 등 기준밖 {int((hub['지역명'] == '기준밖').sum())}곳도 거리 계산에는 포함), "
                  f"MRI 보유기관 {len(mri)}곳")

    # ---- 2. 행정동 중심점 → 226개 시군구
    names = base.groupby("시도")["시군구"].apply(set).to_dict()
    g = gpd.read_file(F_DONG)
    g["시도"] = g["sidonm"].map(bm.SIDO_SHORT)

    def match(sido, sgg):  # 01b_build_boundary.py 와 같은 규칙
        cands = names.get(sido, set())
        if sgg in cands:
            return sgg
        for n in cands:
            if n.endswith("시") and sgg.startswith(n) and sgg != n:
                return n
        return None

    g["시군구"] = [match(s, n) for s, n in zip(g["시도"], g["sggnm"])]
    g = g[g["시군구"].notna()].copy()
    g["지역명"] = g["시도"] + " " + g["시군구"]
    cen = g.to_crs(CRS_M).representative_point()  # 동 안에 반드시 들어가는 점
    dong_xy = np.c_[cen.x, cen.y]
    report.append(f"[출발점] 행정동 {len(g)}개 → 시군구 {g['지역명'].nunique()}개")

    # ---- 3. 거리 계산 (km)
    hub_xy = to_xy(hub["x"], hub["y"])
    mri_xy = to_xy(mri["x"], mri["y"])
    t_hub, t_mri = cKDTree(hub_xy), cKDTree(mri_xy)
    g["상급종합거리"] = cKDTree(to_xy(tert["x"], tert["y"])).query(dong_xy)[0] / 1000
    g["거점거리"] = t_hub.query(dong_xy)[0] / 1000
    g["MRI거리"] = t_mri.query(dong_xy)[0] / 1000
    g["거점수_30km"] = [len(x) for x in t_hub.query_ball_point(dong_xy, RADIUS_KM * 1000)]

    # 관외 거점: 자기 시군구 밖의 가장 가까운 거점 (가까운 순 20곳 안에서 찾고, 없으면 전체 탐색)
    hub_area = hub["지역명"].to_numpy()
    k = min(20, len(hub))
    dist, idx = t_hub.query(dong_xy, k=k)
    out = []
    for i, area in enumerate(g["지역명"].to_numpy()):
        ok = hub_area[idx[i]] != area
        if ok.any():
            out.append(dist[i][ok.argmax()] / 1000)
        else:
            d_all = np.hypot(*(hub_xy - dong_xy[i]).T)
            out.append(d_all[hub_area != area].min() / 1000)
    g["관외거점거리"] = out

    agg = g.groupby("지역명").agg(
        거점거리_평균_km=("거점거리", "mean"), 거점거리_최대_km=("거점거리", "max"),
        관외거점거리_평균_km=("관외거점거리", "mean"), 거점수_30km=("거점수_30km", "mean"),
        MRI거리_평균_km=("MRI거리", "mean"), 상급종합거리_평균_km=("상급종합거리", "mean"),
        행정동수=("거점거리", "size")).reset_index()
    agg["관내거점수"] = agg["지역명"].map(hub["지역명"].value_counts()).fillna(0).astype(int)

    base["지역명"] = base["시도"] + " " + base["시군구"]
    res = base[["시도", "시군구", "지역명"]].merge(agg, how="left", on="지역명")
    miss = res[res["거점거리_평균_km"].isna()]
    for _, r in miss.iterrows():
        report.append(f"[누락] 행정동 경계 없음: {r['지역명']}")
    assert len(res) == 226
    num = ["거점거리_평균_km", "거점거리_최대_km", "관외거점거리_평균_km", "거점수_30km", "MRI거리_평균_km", "상급종합거리_평균_km"]
    res[num] = res[num].round(2)
    report.append(f"[결과] 226개 시군구, 거점거리 평균 중앙값 {res['거점거리_평균_km'].median():.1f}km, "
                  f"최대 {res['거점거리_평균_km'].max():.1f}km ({res.loc[res['거점거리_평균_km'].idxmax(), '지역명']})")

    res.drop(columns=["지역명"]).to_csv(OUT, index=False, encoding="utf-8-sig")
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    print(f"saved {OUT} shape={res.shape}")
    print("\n".join(report))


if __name__ == "__main__":
    main()
