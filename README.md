# team5-medical-device

## 실행

위에서부터 순서대로 실행합니다. 앞 단계의 결과를 다음 단계가 읽으므로 순서를 바꾸지 마세요.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 1) 자료 만들기
.venv\Scripts\python.exe src\01_build_master.py              # pdata → data/processed/master_sigungu_226.csv
.venv\Scripts\python.exe src\01b_build_boundary.py           # 행정동 경계 → pdata/geo/sigungu_226.geojson (지도용)
.venv\Scripts\python.exe src\01c_build_beds.py               # 병상수 → pdata/추가변수_시군구.csv (02의 M2 병상 변수)
.venv\Scripts\python.exe src\01d_build_access.py             # 거점병원·상급종합까지 거리 → data/processed/access_sigungu_226.csv
.venv\Scripts\python.exe src\01e_build_flow.py               # 관외 진료 유입·유출률 → data/processed/flow_sigungu_226.csv

# 2) 기대 장비 수 모델 (M1 수요 / M2 인프라)
.venv\Scripts\python.exe src\02_expected_equipment_model.py  # → outputs/expected_model/ (residuals_*.csv, coefficients.csv 등)

# 3) 보완 분석: 거리(생활권) 재판정  ※ 01d·01e·02 결과 필요
.venv\Scripts\python.exe src\03_catchment_check.py           # 30km 생활권 판정 → outputs/catchment/catchment_*.csv
.venv\Scripts\python.exe src\03b_catchment_sensitivity.py    # 생활권 정의 3가지 민감도 → outputs/catchment/sensitivity_*.csv

# 4) 가설 검정
.venv\Scripts\python.exe src\04_hypothesis_tests.py          # 가설 H1~H4 → outputs/hypothesis/report.md (부트스트랩 포함 약 6분)

.venv\Scripts\python.exe src\09_model_diagnostics.py         # 모형 진단(VIF·Moran's I 등) → outputs/diagnostics/ (01b 경계 필요)

# 5) 프로토타입 웹사이트 데이터
.venv\Scripts\python.exe src\07_fetch_hospital_location.py   # (선택) API로 장비 보유 기관 주소·전화·좌표 → pdata/기관위치_주소.csv
.venv\Scripts\python.exe src\05_build_prototype_data.py      # 본문 데이터 → prototype/data.js (02·04 결과 사용)
.venv\Scripts\python.exe src\08_build_prototype_catchment.py # 보완 분석 챕터 데이터 → prototype/catchment.js (03b 결과 사용)

# 6) 소논문 그림·추가 검정 (02·04 결과 사용)
.venv\Scripts\python.exe src\10_paper_figures.py          # 3장 그래프 → outputs/figures/fig3_1~6.html (PNG는 브라우저로 저장)
.venv\Scripts\python.exe src\11_paper_map_figures.py      # 과소·과잉 지도·깔때기 그림 → outputs/figures/fig3_7·8.html (01b 경계 필요)
.venv\Scripts\python.exe src\12_h3_population_contrast.py # H3 인구 효과의 유형 간 직접 비교(Wald) → 화면 출력
```

| 단계 | 필요한 앞 단계 | 원자료 (pdata/) |
|---|---|---|
| 01 | – | KOSIS 장비·기관·인구·의료인력, 재정자립도, 심평원 장비 상세(zip) |
| 01b | 01 | 행정동 경계 원본(아래에서 받기) |
| 01c | 01 | 심평원 의료기관별 상세정보 시설정보(xlsx) |
| 01d | 01 | 심평원 병원정보(좌표), 장비 상세(zip), 행정동 경계 원본 |
| 01e | 01 | 건보공단 2025 지역별 의료이용 통계연보 권역별 xlsx 4개(`02_`~`05_`) |
| 02 | 01, 01c (01b가 있으면 대시보드에 지도 추가) | – |
| 03 | 01b, 01d, 01e, 02 | 행정동 주민등록인구(csv), 병원정보, 장비 상세, 행정동 경계 원본 |
| 03b | 03 | 03과 같음 |
| 04 | 02 | – |
| 05 | 02, 04 (07 선택) | – |
| 08 | 03b | – |

`01b`·`01d`·`03`·`03b`는 원본 경계 파일이 필요합니다(35MB라 git 제외). 처음 한 번 받아 두세요:

```powershell
New-Item -ItemType Directory -Force pdata\geo\raw; curl.exe -L -o pdata\geo\raw\HangJeongDong_ver20251231.geojson https://raw.githubusercontent.com/vuski/admdongkor/master/ver20251231/HangJeongDong_ver20251231.geojson
```

경계 출처: [vuski/admdongkor](https://github.com/vuski/admdongkor) 2025-12-31 행정동 경계. 마스터의 자치단체코드(행안부)는 경계의 시군구코드와 체계가 달라 '시도+시군구명'으로 연결하며, 226개 모두 연결됩니다.

## 02 기대 장비 수 모델 (잔차로 과잉·과소 지역 찾기)

- 대상: CT, MRI, 유방촬영(유방촬영용장치) 시군구별 대수 (226개 자치 시군구, 세종·제주 제외)
- 주 모델: 음이항(NB2) 회귀 / 비교: 포아송, 랜덤포레스트, XGBoost (5-fold out-of-fold)
- 사양: M1 수요(인구·고령화·재정자립도·지역특성) → **M2 인프라(주 사양, +종합병원급·병원/의원 밀도·병상)** → M3 인력(+의사 밀도)
  - M2 = "병원·병상 규모에 비해 장비를 덜 갖췄는가" (본 분석·지도·점검 목록의 판정)
  - M1 = "주민 규모와 고령화에 비해 이용할 수 있는 장비가 부족한가" (03 보완 분석의 기준)
- 판정: 음이항 기대분포에서 P(Y≤실제)<0.05 → 과소, P(Y≥실제)<0.05 → 과잉
- 결과: `outputs/expected_model/dashboard.html` (`.claude/launch.json`의 `dashboard`로 로컬 서버 실행 후 열기)

## 03 보완 분석: 거리(생활권) 재판정

- 질문: 행정구역 경계 안 장비로 본 판정이, 주민이 30km 안에서 이용할 수 있는 장비로 보면 어떻게 바뀌는가
- 방법: 2SFCA(행정동 인구 ↔ 기관 장비, 직선 30km), 다리 없는 섬은 같은 섬 안 기관만 이용(`src/islands.py`)
- 기준 기대 대수: M1 수요 모형 (M2는 경계 안 병원 수가 기대치에 들어가 병원 없는 지역의 부족이 가려짐)
- 공급·수요 계산에는 세종·제주도 포함(경계 효과 방지), 결과는 226개 시군구만 보고
- 민감도(`03b`): 30km 균등 / 거리감쇠(가우시안) / 상급종합병원만 100km
- 관심 지역: 생활권÷기대 하위 25% + 관외 유출률 상위 25% + 거점 거리 상위 25% (상대 기준)
- 한계와 해석: `docs/한계와_보완.md`

## 04 가설 검정 (CT, MRI, 유방촬영)

- H1: 음이항 M1(수요) vs M2(+인프라) 우도비 검정
- H2: 지니·변이계수, 인구 10만당 vs 실제÷기대(M2) — 지역 부트스트랩 1000회(모형 재적합)
- H3: 4개 변수(인구·고령·재정자립도·종합병원급 유무) × 지역유형 상호작용 LR 검정
- H4: 초고령 농어촌형(81개) 표준화 계수(계수×SD) 차이 부트스트랩
- 결과 요약: `outputs/hypothesis/report.md`, 세부 표는 같은 폴더의 CSV

## 웹 화면은 두 가지

| 폴더 | 무엇 | 상태 |
|---|---|---|
| `prototype/` | 이전 프로토타입: 연구 내용을 한 페이지에 모두 담은 연구용 화면 | 그대로 보존 |
| `website/` | 새 웹사이트: 일반인용, 탭(우리 지역·부족한 지역·연구 결과·생활권·연구 방법)으로 나누고 지도를 눌러 보는 화면 | 만드는 중 |

두 화면은 같은 데이터 파일(`prototype/data.js`, `prototype/catchment.js`)을 써서 숫자가 같습니다.
`website/index.html`도 더블클릭하면 서버 없이 열립니다(단, `prototype/` 폴더가 옆에 있어야 함).

## 05 이전 프로토타입 (`prototype/`)

`prototype/index.html`을 더블클릭하면 서버 없이 열립니다(데이터는 같은 폴더의 `data.js`, `catchment.js`).
GitHub에 올린 뒤에는 `https://htmlpreview.github.io/?` 뒤에 파일의 GitHub 주소를 붙이면 링크로 공유할 수 있습니다.

- 시군구 검색 → CT·MRI·유방촬영 보유 대수, 인구 10만명당, 기대 대수(M2, 병상 반영), 과소/과잉 판정
- 같은 지역유형 안에서 조건이 비슷한 5개 지역 비교, 장비 보유 의료기관 목록(심평원 상세 현황)
- 지도(실제÷기대 색), 기대보다 유의하게 적은 지역 목록, 가설 H1~H4 결과 요약
- 보완 분석 챕터: 생활권(30km) 재판정 지도·판정이 바뀐 지역·관심 지역 (`08`이 만드는 `catchment.js`)
- 주소 끝에 `#시군구코드`(예: `#46820`)를 붙이면 해당 지역이 바로 열림
- (선택) `07`을 먼저 실행하면 기관 목록에 주소·전화번호와 위치 지도가 붙음.
  `06`(응급실·진료시간)은 연구 초점(의료장비)과 거리가 있어 현재 웹사이트에서 제외(`05`의 `USE_ER_DETAIL = False`).
  두 스크립트 모두 공공데이터포털 인증키 필요:
  `.env.example`을 복사해 `.env`를 만들고 `DATA_GO_KR_KEY=본인 인증키`(Decoding 키) 입력. `.env`는 git에 올라가지 않음.
  중간에 끊기거나 서버 오류로 일부 실패해도 다시 실행하면 이어서 받음

선택 입력 (파일을 넣으면 자동 반영)
- `pdata/추가변수_시군구.csv`: `시도, 시군구, 병상수, 면적_km2, 인구감소지역(0/1)` 중 일부
- `pdata/geo/sigungu_226.geojson`: `01b`가 만드는 시군구 경계 → 대시보드에 잔차 지도 추가

## 문서 (`docs/`)

| 파일 | 내용 |
|---|---|
| `소논문_23쪽.docx` | 소논문 (서론~결론, 23쪽). 3장 그림은 `outputs/figures/fig3_7.png` |
| `발표자료_15분.pptx` | 발표 자료 22장 (본 발표 15분 + 시연 5분), 장마다 슬라이드 노트에 대본과 시간 |
| `포스터_A1_네이비.pptx`, `포스터_A1_그린.pptx` | A1 포스터 (색만 다른 두 안) |
| `보고서_반영_메모.md` | 분석 결과를 보고서에 옮길 때의 숫자·문장 메모 |
| `한계와_보완.md` | 생활권 분석의 한계와 해석 |
