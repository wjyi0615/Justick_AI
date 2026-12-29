# 운영 상세

README에서 옮긴 운영 세부 사항입니다. 구조 전체는 [아키텍처](architecture.md)에 있습니다.

## 직접 실행

로컬 데모 (2025 스냅샷, 외부 호출 없음):

```bash
docker compose up --build   # http://localhost:8080
```

공공 API 데이터로 직접 실행:

```bash
pip install -r app/requirements.txt -r rebuild/requirements-mlflow.txt -r rebuild/requirements-xgboost.txt
export DATA_GO_KR_KEY=...   # data.go.kr 인증키. Git에 커밋하지 않습니다.
python -m app.ingest.kat_sale --out-dir app-state/market
python -m app.backend.batch --source-dir app-state/market \
  --model hist-gradient-boosting --model xgboost --mlflow-uri sqlite:///mlflow.db
```

테스트: `OMP_NUM_THREADS=2 python -m pytest rebuild/tests app/tests -q`

## 데이터 수집

출처는 공공데이터포털 「한국농수산식품유통공사_전국 공영도매시장 정산정보」(`katSale/trades`)입니다. 가격은 kg 단위 거래의 총가격을 총물량으로 나눈 값에 화면 단위(배추·고구마 10kg, 양파 1kg, 감자·무 20kg, 토마토 5kg)를 곱합니다. 대파(10kg)·양배추(8kg)·풋고추(10kg)·상추(4kg)는 [품목 조사](../.github/workflows/item-survey.yml)로 골라 2026-12-17부터 학습·게시합니다. 등급 특은 `SPECIAL`, 상은 `HIGH`입니다. 금액이나 물량이 0 이하인 정정 거래는 제외합니다. 이 값은 2025년 농넷 기반 `data/Data_250610` 스냅샷과 집계 기준이 달라 두 출처를 한 시계열에 섞지 않습니다. 개발계정 일일 호출 한도는 10,000건입니다.

## 매일 자동 갱신

워크플로는 품목마다 저장된 마지막 날짜의 1주일 전부터 어제까지 받아 `market-data` 브랜치에 쌓고(없으면 2018-01-01부터), 학습·승격 후 프론트를 정적 사이트로 빌드합니다. 받을 품목이 13개 이상이면 품목별 대신 하루치 전체를 받아 나눕니다([결정 0006](decisions/0006-fetch-by-day.md)). 과거를 채울 품목은 맨 나중에 받아, 호출 한도에 걸려도 다른 품목의 오늘 가격은 들어옵니다. 사이트는 FastAPI 응답을 그대로 JSON으로 내보낸 파일을 읽으므로([`export_static.py`](../app/backend/export_static.py)) API와 사이트의 응답 형식이 같습니다. 수집 전에 10초 동안 공공 API 서버 연결을 확인하고 러너 IP와 위치를 로그에 남깁니다. 일부 러너는 IP 때문에 아예 연결되지 않으므로([결정 0005](decisions/0005-blocked-runners.md)), 연결이 안 되거나 수집이 실패하면 학습 없이 끝내고 새 러너에서 워크플로를 다시 실행합니다(최대 2번). 마지막 시도까지 실패하면 저장된 데이터로 학습·배포를 계속하고, 3번 연속 실패하면 알림 이슈를 엽니다. 요청 하나는 20초·40초 간격으로 3번까지 시도합니다.

처음 한 번 필요한 설정: Settings → Secrets and variables → Actions에 `DATA_GO_KR_KEY` 등록, Settings → Pages → Source를 **GitHub Actions**로 설정. 수동 실행(Run workflow)에서는 기간과 `publish` 여부를 지정할 수 있습니다.

검색 등록: `app/frontend/public/google3d920e2ef7ea9b71.html`은 Google Search Console 소유권 확인 파일입니다. 지우면 확인이 풀립니다. 사이트맵은 배포할 때마다 `sitemap.xml`로 새로 만듭니다.

방문 통계: `app/frontend/src/lib/visits.js`가 페이지별 방문과 유입 경로를 GoatCounter(`justick.goatcounter.com`)로 보냅니다. `CODE`가 비어 있으면 아무것도 보내지 않습니다. 내 방문을 빼려면 쓰는 브라우저마다 사이트 주소 뒤에 `#toggle-goatcounter`를 붙여 한 번 엽니다. 다시 열면 풀립니다.

## 실행 메타데이터 (MLflow)

S3 버킷(`s3://<MLFLOW_BUCKET>/mlflow/mlflow.db`)의 SQLite 파일 하나에 모든 값이 들어 있습니다. 워크플로가 실행 시작에 내려받고, 학습 뒤 보관 정책을 적용해 다시 올립니다. S3에 접근하지 못하면 기록 없이 학습과 배포를 계속하고 `[알림] 실험 기록 저장 실패` 이슈를 엽니다. 내려받지 못한 실행은 올리지도 않으므로 S3의 기록을 덮어쓰지 않습니다. 모델 파일과 artifact는 저장하지 않습니다(MLflow가 artifact 위치를 절대 경로로 저장해 실행 서버 밖에서 깨지기 때문).

- 태그: `market_data_commit`, `code_commit`, `workflow_run`, `trigger`, `source`, `version.*`
- 파라미터: 품목·등급, 모델 키와 하이퍼파라미터, 데이터·학습 코드 SHA-256, walk-forward 구간 설정과 기준일
- 지표: 예측 기간(`h1`~`h7`, `h14`, `h28`)별 모델과 persistence의 MAE·RMSE·R²(선정 구간 합산), 최근 60일 MAE(`h*_report_*`), 학습·평가 표본 수. 예측값은 `forecast-log`의 `forecast_log.csv`에 있고, 각 행의 `mlflow_run_id`가 그 예측을 낸 run입니다.
- 배치 run: 게시·건너뛴 시리즈 수와 이유, 시리즈별 데이터 품질(`quality.{품목}.{등급}.*`: 행 수, 최신 거래일 뒤로 밀린 거래일 수 `stale_days`, 최근 30일 빠진 거래일 수, 최근 30일 최대 하루 변동률). 같은 내용을 상태 디렉터리의 `quality.json`에도 씁니다. 거래일은 가락시장 휴장일 달력([`market_calendar.py`](../app/ops/market_calendar.py)) 기준입니다. 학습이 실패한 배치도 기록
- 레지스트리 `justick-{품목}-{등급}-h{1-7|14|28}`: 묶음마다 `champion` 별칭, 버전 태그에 선택 이유·이전 champion·후보 점수·학습 데이터 커밋. 예측 단위를 바꾸기 전의 `justick-{품목}-{등급}`, `-h1`, `-h7`은 이력으로 남겨 두고 더 이상 갱신하지 않습니다.

- 저장소: [`infra/mlflow-store.yaml`](../infra/mlflow-store.yaml)(CloudFormation, 시드니 리전). 공개 차단, 암호화, HTTPS 전용, 버전 관리(교체된 버전은 30일 뒤 삭제). 접근은 IAM 사용자 하나이고 권한은 이 버킷의 `mlflow/` 읽기·덮어쓰기뿐입니다(삭제 권한 없음). 키는 저장소 Secret `MLFLOW_AWS_ACCESS_KEY_ID`·`MLFLOW_AWS_SECRET_ACCESS_KEY`, 버킷과 리전은 Variable `MLFLOW_BUCKET`·`MLFLOW_REGION`. OIDC 대신 키를 쓰는 이유와 교체 방법은 [결정 0004](decisions/0004-mlflow-store-s3.md).
- 보관([`mlflow_archive.py`](../app/ops/mlflow_archive.py)): 배치 run 전부, 모델 버전이 가리키는 run, 최근 7일 run은 매일 쓰는 파일에 남깁니다. 7일 지난 후보 run은 지우지 않고 압축 보관 파일(`mlflow/archive/YYYY-MM/DD-<실행번호>-<시도>.db.gz`)로 옮깁니다. 보관 파일은 한 번 쓰면 바뀌지 않고, 행 수를 맞춰 본 뒤에만 원본에서 뺍니다. 매일 주고받는 파일은 일정 크기로 유지됩니다.

```bash
aws s3 cp s3://<MLFLOW_BUCKET>/mlflow/mlflow.db mlflow.db   # 버킷 읽기 권한이 있는 계정으로(또는 S3 콘솔에서 다운로드)
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 지난 후보 run: 보고 싶은 기간의 보관 파일을 받아 하나로 합칩니다.
aws s3 cp --recursive s3://<MLFLOW_BUCKET>/mlflow/archive/2026-12/ archive/
python -m app.ops.mlflow_archive merge --out archive.db archive/*.db.gz
mlflow ui --backend-store-uri sqlite:///archive.db
```

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["justick-rebuild"], filter_string="tags.trigger = 'schedule'")
runs[runs["metrics.h7_model_mae"] < runs["metrics.h7_baseline_mae"]][["tags.crop", "tags.grade", "start_time"]]
```

## 모델 선택과 승격 기준

- 후보(매일 실행: HGB, XGBoost, DLinear)를 같은 walk-forward 구간으로 평가합니다. 1~7일·14일·28일 묶음마다 점수(묶음 안 기간별 `모델 MAE ÷ 직전 가격 MAE` 평균)를 선정 구간(30일 × 4)과 최근 60일에서 각각 계산하고, 둘 다 1 미만인 후보 중 선정 구간 점수가 가장 좋은 모델을 게시합니다.
- 한 묶음의 후보가 모두 탈락하면 그 묶음은 마지막 관측 가격을 예측값으로 게시하고, 상세 화면의 "ML 실험 및 모델 성능"에 이유와 후보 점수를 보여 줍니다.
- 현재 champion이 여전히 1 미만이면 다른 후보가 2% 넘게 좋을 때만 교체해 매일 모델이 바뀌는 것을 막습니다.
- 로컬 배치는 `--model`을 반복해 후보를 지정합니다. 지정하지 않으면 HGB 하나만 평가합니다.

## 예측 실적 모니터링

상세 화면의 "예측 실적"은 두 기록을 섞지 않고 나란히 보여 줍니다.

- **최근 60일 확인 (과거 재현)**: 최근 60일을 학습에서 빼고, 그 이전 데이터로만 학습한 모델이 그 60일을 예측한 결과입니다. 모델 순위는 그 전 4개월로 정하지만, 이 60일에서도 직전 가격보다 나아야 게시하므로 약간 좋게 나올 수 있습니다.
- **실전**: 매일 게시한 예측을 [`forecast-log`](https://github.com/wjyi0615/Justick_AI/tree/forecast-log) 브랜치의 `forecast_log.csv`에 기록하고(행마다 예측한 MLflow run을 함께 기록), 대상일 경매 가격이 들어오면 채점합니다. 게시하지 않은 후보와 직전 가격도 같이 기록해, 후보끼리의 실전 오차도 비교합니다. 같은 기준일에 다시 실행하면 그날 기록만 바뀝니다.
- 시장이 거의 쉰 날(예: 2026-12-18)은 몇 건짜리 가격이라 학습과 과거 재현에서처럼 채점하지 않습니다.
- 지표: 직전 가격의 평균 오차를 100%로 둔 오차 비율, 가격이 실제로 움직인 경우 중 방향 적중률(최근 7거래일 흐름이 이어진다고 본 단순 추세의 적중률과 함께), 건수. 실전 건수가 20건 미만이면 "표본 적음"으로 표시합니다.
- 실전 기록은 2026-12-15 실행부터 쌓입니다. 그 이전 MLflow 기록에서 되살리지는 않았습니다(당시 게시 모델 단위가 지금과 달라서).

## 정책 소식

매일 가격 수집 뒤 농식품부 [보도자료 RSS](https://www.mafra.go.kr/home/5327/subview.do)를 읽어 품목과 관련된 발표만 `market-data` 브랜치의 `policies.json`에 쌓습니다(`app/ingest/policy.py`, 최근 1년).

- **고르는 기준**: 제목에 품목 이름이 있거나, 제목이 농산물 일반(수급·가격·재해 등)이고 본문에 품목이 두 번 이상 나오면 그 품목에 넣습니다. 제목이 수급·물가·할당관세이고 품목이 없으면 "농산물 전체"입니다. 쌀·축산·과일 발표는 뺍니다.
- 2026-10-13~12-26 보도자료 300건 중 17건이 남았습니다(측정). 본문에 한 번만 나온 품목은 놓칠 수 있습니다.
- 수집이 실패해도 배포는 계속하고, 전에 쌓은 목록을 보여 줍니다. 요약은 보도자료 첫 문장이며 직접 쓰거나 생성하지 않습니다.
- **재정경제부**: 공공데이터포털 [보도자료 API](https://www.data.go.kr/data/15162042/openapi.do)에서 최근 90일을 받아 물가·할당관세 발표를 더합니다. 키는 가격 API와 다른 계정이라 `MOFE_API_KEY`로 따로 둡니다(승인일 2026-12-27부터 24개월). 제목의 따옴표가 처리되지 않은 JSON이 와서 정규식으로 읽고, 읽지 못한 항목이 있으면 그 회차는 건너뜁니다. 본문이 대부분 "첨부 참고"라 품목은 거의 붙지 않습니다.

## 학습 파이프라인 (`rebuild/`)

시간 순서 학습·평가 분리, 정확한 달력 날짜 기준 1~7일·14일·28일 예측, 데이터·코드 해시와 학습 조건 기록, 예측·검증 CSV와 HTML 보고서를 생성합니다. 매일 후보 모델은 HGB, XGBoost, DLinear이며, 1~7일·14일·28일 묶음마다 선정 구간과 최근 60일 모두에서 직전 가격보다 정확한 후보만 게시합니다. LSTM(2025년 신경망 구성)도 같은 기준으로 비교해 봤지만, 이득에 비해 학습 시간이 20배 이상 늘어 매일 실행에서는 뺐습니다. 2025년의 EWC 지속학습과 4~6월 한정 학습은 재현하지 않았고, 이유는 [설계 결정 0001](decisions/0001-model-candidates.md)에 있습니다. 실행법: [rebuild/README.md](../rebuild/README.md)

## 화면

React + Vite UI는 원래 팀 [Justick_front](https://github.com/Cha-nu/Justick_front)의 레이아웃·이미지·폰트를 복원했습니다([복원 기록](frontend-restoration.md)). 상세 화면은 기간 버튼·확대가 되는 주식 차트형(일별 평균가, 주봉·월봉, 반입량 막대)이며, 1~7일·14일·28일 예측과 과거 평균 오차 범위를 함께 표시합니다. 예측마다 "예측 근거"로 가격 수준·변동성·반입량·계절·요일 요인이 예측값을 얼마나 올리고 내렸는지 보여 줍니다(트리 모델은 SHAP, DLinear는 선형 항을 그대로 분해). 차트 아래에는 일자별 가격표가 있고, 거래량이 평소의 절반 이하인 날은 표시합니다. 날씨는 Open-Meteo로 표시하고, 소매가격은 연동하지 않았습니다.

## 한계

- 예측은 과거 데이터로 학습한 실험 결과이며, 게이트는 과거 구간에서 직전 가격보다 나은지를 볼 뿐 미래 정확도를 보장하지 않습니다.
- 학습은 매일 처음부터 다시 하며, 2025년의 EWC 지속학습은 재현하지 않았습니다([이유](decisions/0001-model-candidates.md)).
- 백엔드는 FastAPI/SQLite로, 원래 Spring/MySQL과 다릅니다.

## 운영하며 해결한 문제

| 문제 | 해결 |
| --- | --- |
| 원본 크롤러가 Selenium으로 대시보드를 클릭해 엑셀을 받음 | 공식 정산정보 API로 교체 ([#9](https://github.com/wjyi0615/Justick_AI/pull/9)) |
| 정산 정정 거래 때문에 평균가가 음수 (감자 상 2021-04-03 등) | 금액·물량 0 이하 거래 제외 ([#13](https://github.com/wjyi0615/Justick_AI/pull/13)) |
| 매일 새로 학습한 모델을 무조건 게시 | 승격 게이트와 MLflow 레지스트리 ([#18](https://github.com/wjyi0615/Justick_AI/pull/18), [#19](https://github.com/wjyi0615/Justick_AI/pull/19)), 최근 60일 거부권 ([#40](https://github.com/wjyi0615/Justick_AI/pull/40)) |
| 시장이 거의 쉰 날의 몇 건짜리 가격에서 예측이 출발 | 거의 쉰 날을 학습·예측에서 제외 ([#45](https://github.com/wjyi0615/Justick_AI/pull/45)) |
| GitHub 예약 실행 누락 | 하루 두 번 실행 ([#15](https://github.com/wjyi0615/Justick_AI/pull/15)) |
| 공공 API 연결 실패: 일부 러너 IP가 아예 막힘(러너 24대 실험에서 4대) | 10초 연결 확인 후 새 러너에서 다시 실행(최대 2번), 3번 연속 실패할 때만 알림 ([#56](https://github.com/wjyi0615/Justick_AI/pull/56), [결정 0005](decisions/0005-blocked-runners.md)) |
| 작물 정보가 4곳에 중복, 작물 추가가 어려움 | 작물 표 하나로 정리 후 4개 품목 추가, 정리 전후 결과 동일 확인 ([#51](https://github.com/wjyi0615/Justick_AI/pull/51), [#52](https://github.com/wjyi0615/Justick_AI/pull/52)) |
