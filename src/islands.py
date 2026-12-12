"""다리로 육지와 연결되지 않은 섬(비연륙 섬) 처리 — 03·03b·01d 공통

직선거리로는 바다 건너 병원도 30km 안에 들어가므로, 비연륙 섬 행정동 주민은 '같은 섬 안' 의료기관만 이용 가능,
육지(다리·방조제로 연결된 섬 포함) 주민은 비연륙 섬 안 의료기관을 이용하지 않는 것으로 본다.

- 섬 판별: 행정동 경계를 조각(섬 하나 = 조각 하나)으로 나누고, 30m 안에 붙은 조각끼리 같은 땅덩어리로 묶음
- 비연륙 여부: 땅덩어리 간 간격만으로는 다리 유무를 가를 수 없어(예: 한산도 1.7km·다리 없음 / 원산도 1.3km·다리 있음)
  2025년 12월 기준 다리가 없는 섬 읍·면을 아래 목록으로 명시
- 섬과 육지가 섞인 읍·면(예: 보령 오천면, 여수 화정면, 태안 근흥면, 군산 옥도면)은 대표점이 연륙 쪽이므로 육지로 둠
- 인천 옹진군 북도면(신도·시도·모도)은 영종도 연결 도로 개통 시점 확인이 필요해 일단 비연륙으로 둠
"""
import geopandas as gpd
import numpy as np

UNBRIDGED = {
    "인천광역시 옹진군": ["북도면", "연평면", "백령면", "대청면", "덕적면", "자월면"],
    "인천광역시 강화군": ["서도면"],
    "전북특별자치도 부안군": ["위도면"],
    "전라남도 영광군": ["낙월면"],
    "전라남도 신안군": ["비금면", "도초면", "하의면", "신의면", "장산면", "흑산면"],
    "전라남도 진도군": ["조도면"],
    "전라남도 완도군": ["노화읍", "보길면", "소안면", "청산면", "금일읍", "생일면", "금당면"],
    "전라남도 여수시": ["남면", "삼산면"],
    "경상남도 통영시": ["한산면", "욕지면", "사량면"],
    "경상북도 울릉군": ["울릉읍", "서면", "북면"],
    "제주특별자치도 제주시": ["우도면", "추자면"],
}
CRS_M = 5179


def unbridged_names():
    return {f"{sgg} {d}" for sgg, ds in UNBRIDGED.items() for d in ds}


def landmass(dong):
    """행정동 GeoDataFrame(adm_nm, geometry) → 조각 GeoDataFrame(comp 열 = 땅덩어리 번호)과 비연륙 땅덩어리 번호 집합."""
    parts = dong[["adm_nm", "geometry"]].to_crs(CRS_M).explode(index_parts=False).reset_index(drop=True)
    buf = parts.buffer(30)
    sidx = buf.sindex
    parent = list(range(len(parts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, geom in enumerate(buf):
        for j in sidx.query(geom, predicate="intersects"):
            if j > i:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
    parts["comp"] = [find(i) for i in range(len(parts))]
    names = unbridged_names()
    island_comps = set(parts.loc[parts["adm_nm"].isin(names), "comp"])
    # 비연륙 읍·면과 같은 땅덩어리에 육지 행정동이 붙어 있으면(목록 오류) 섬으로 보지 않음
    mixed = set(parts.loc[parts["comp"].isin(island_comps) & ~parts["adm_nm"].isin(names), "comp"])
    return parts, island_comps - mixed


def comp_of_points(parts, x, y, crs=CRS_M):
    """점들이 속한 땅덩어리 번호 (경계 밖 해상 점은 가장 가까운 조각)."""
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=crs).to_crs(CRS_M)
    j = gpd.sjoin_nearest(pts, parts[["comp", "geometry"]], how="left")
    j = j[~j.index.duplicated()]
    return j["comp"].to_numpy()


def allowed_mask(pop_comp, sup_comp, island_comps):
    """pop i 가 sup j 를 이용할 수 있는지: 섬 주민은 같은 섬만, 육지 주민은 비연륙 섬 기관 제외."""
    pop_is = np.isin(pop_comp, list(island_comps))
    sup_is = np.isin(sup_comp, list(island_comps))

    def ok(i, js):
        js = np.asarray(js, dtype=int)
        if len(js) == 0:
            return js
        if pop_is[i]:
            return js[sup_comp[js] == pop_comp[i]]
        return js[~sup_is[js]]
    return ok
