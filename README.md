# team5-medical-device

## 실행

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe src\01_build_master.py              # pdata → data/processed/master_sigungu_226.csv
.venv\Scripts\python.exe src\01b_build_boundary.py           # 행정동 경계 → pdata/geo/sigungu_226.geojson (지도용)
.venv\Scripts\python.exe src\02_expected_equipment_model.py  # 기대 장비 수 모델 → outputs/expected_model/
.venv\Scripts\python.exe src\04_build_interactive_dashboard.py # 02 결과 → outputs/expected_model/dashboard_interactive.html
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
- 인터랙티브 대시보드: `outputs/expected_model/dashboard_interactive.html` (`src/04_build_interactive_dashboard.py`가 02 결과 CSV·경계 파일을 `src/templates/interactive_dashboard.html`에 넣어 만듦, 파일 하나라 더블클릭으로 열림)
  - 장비(CT·MRI·유방촬영) 전환, 지도 색(잔차·실제÷기대·인구당 대수), 기대치 모델 선택, 시도 필터
  - 판정 유의수준 α 슬라이더: 움직이면 과소·과잉 판정과 개수가 바로 다시 계산됨
  - 지도·막대·산점도·표에 커서를 올리면 수치, 누르면 상세(모델별 기대 대수, 같은 지역의 세 장비 비교)

선택 입력 (파일을 넣으면 자동 반영)
- `pdata/추가변수_시군구.csv`: `시도, 시군구, 병상수, 면적_km2, 인구감소지역(0/1)` 중 일부
- `pdata/geo/sigungu_226.geojson`: `01b`가 만드는 시군구 경계 → 대시보드에 잔차 지도 추가
