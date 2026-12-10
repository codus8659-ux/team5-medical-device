# team5-medical-device

## 실행

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe src\01_build_master.py              # pdata → data/processed/master_sigungu_226.csv
.venv\Scripts\python.exe src\01b_build_boundary.py           # 행정동 경계 → pdata/geo/sigungu_226.geojson (지도용)
.venv\Scripts\python.exe src\01c_build_beds.py               # 기관별 병상 → pdata/추가변수_시군구.csv (병상수)
.venv\Scripts\python.exe src\02_expected_equipment_model.py  # 기대 장비 수 모델 → outputs/expected_model/
```

`01b`는 원본 경계 파일이 필요합니다(35MB라 git 제외). 처음 한 번 받아 두세요:

```powershell
New-Item -ItemType Directory -Force pdata\geo\raw; curl.exe -L -o pdata\geo\raw\HangJeongDong_ver20251231.geojson https://raw.githubusercontent.com/vuski/admdongkor/master/ver20251231/HangJeongDong_ver20251231.geojson
```

경계 출처: [vuski/admdongkor](https://github.com/vuski/admdongkor) 2025-12-31 행정동 경계. 마스터의 자치단체코드(행안부)는 경계의 시군구코드와 체계가 달라 '시도+시군구명'으로 연결하며, 226개 모두 연결됩니다.

## 02 기대 장비 수 모델 (잔차로 과잉·과소 지역 찾기)

- 대상: CT, MRI, 영상3종(CT+MRI+PET) 시군구별 대수 (226개 자치 시군구, 세종·제주 제외)
- 주 모델: 음이항(NB2) 회귀 / 비교: 포아송, 랜덤포레스트, XGBoost (5-fold out-of-fold)
- 사양: M1 수요(인구·고령화·지역특성) → **M2 인프라(주 사양, +종합병원급·병원/의원 밀도)** → M3 인력(+의사 밀도)
- 판정: 음이항 기대분포에서 P(Y≤실제)<0.05 → 과소, P(Y≥실제)<0.05 → 과잉
- 결과: `outputs/expected_model/dashboard.html` (`.claude/launch.json`의 `dashboard`로 로컬 서버 실행 후 열기)

선택 입력 (파일을 넣으면 자동 반영)
- `pdata/추가변수_시군구.csv`: `시도, 시군구, 병상수, 면적_km2, 인구감소지역(0/1)` 중 일부
  - 병상수: `01c`가 심평원 의료기관별 상세정보(시설정보, 2025.12) 원자료에서 입원병상을 시군구별로 합산해 만듦
    (일반입원실·중환자실·정신과·격리·무균치료실 포함, 분만실·수술실·응급실·물리치료실 제외).
    `01c`의 `BED_DEF`로 전체/급성기(요양·정신병원 제외) 선택. 면적·인구감소지역 열은 아직 없음
    — 빈 열을 넣으면 모델이 멈추므로 값이 있을 때만 열을 추가할 것
- `pdata/geo/sigungu_226.geojson`: `01b`가 만드는 시군구 경계 → 대시보드에 잔차 지도 추가
