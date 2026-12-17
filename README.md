# 딱대

**가락시장 농산물 도매가를 매일 정리하고, 7일 뒤 가격을 예측하는 서비스**

👉 https://wjyi0615.github.io/Justick_AI/

[![딱대](app/frontend/public/og.png)](https://wjyi0615.github.io/Justick_AI/)

## 무엇을 하나요

- 배추·대파·양파 등 **10개 품목**의 가락시장 도매가를 매일 아침 자동으로 받아 옵니다.
- 품목마다 **1~7일, 14일, 28일 뒤 가격**을 예측합니다.
- 예측이 "어제 가격 그대로"보다 정확하지 않으면 **내보내지 않고 "예측 보류"로 표시**합니다.

> 예측은 참고용이며 실제 가격과 다를 수 있습니다.

## 어떻게 동작하나요

```mermaid
flowchart LR
    API["🌾 공공데이터포털<br/>가락시장 정산 API"]

    subgraph GHA["⚙️ GitHub Actions · 매일 06:31, 12:31"]
        direction LR
        I["① 수집<br/>10개 품목 정산<br/>최근 7일 다시 받기"]
        T["② 학습·평가<br/>HGB · XGBoost · DLinear<br/>walk-forward 5구간"]
        G{"③ 승격 게이트<br/>직전 가격보다<br/>정확한가?"}
        X["④ 내보내기<br/>API 응답 → 정적 JSON<br/>React 빌드"]
        I --> T --> G
        G -->|"예: 모델 예측"| X
        G -->|"아니오: 예측 보류"| X
    end

    subgraph DATA["🗂️ git 데이터 브랜치"]
        direction TB
        MD[("market-data<br/>가격 CSV")]
        ML[("mlflow-data<br/>실험 기록 · 레지스트리")]
        FL[("forecast-log<br/>매일의 예측")]
    end

    SITE["🌐 GitHub Pages<br/>딱대 사이트"]
    ISSUE["🔔 GitHub Issues<br/>실패 · 지연 알림"]
    WD["⏰ watchdog<br/>6시간마다 확인"]

    API --> I
    I -.저장.-> MD
    MD -.읽기.-> T
    T -.기록.-> ML
    G -.champion.-> ML
    X -.기록.-> FL
    FL -.실전 채점.-> X
    X --> SITE
    GHA -.실패.-> ISSUE
    WD -.실행 누락.-> ISSUE

    classDef step fill:#f4faf0,stroke:#2DB400,color:#1e1e1e
    classDef gate fill:#fff7e6,stroke:#e8890c,color:#1e1e1e
    classDef store fill:#ffffff,stroke:#8a9099,color:#1e1e1e
    classDef out fill:#eef4ff,stroke:#2563eb,color:#1e1e1e
    class I,T,X step
    class G gate
    class MD,ML,FL store
    class SITE,ISSUE,WD,API out
```

1. **수집**: 공공 API에서 가락시장 정산을 받아 품목·등급별 평균가와 반입량을 만듭니다. 정산이 나중에 정정되기도 해서 최근 7일은 매번 다시 받습니다.
2. **학습·평가**: 모델 3개를 품목·등급마다 학습하고, 과거를 여러 구간으로 나눠 "그 전 데이터만 보고 맞혀 보기"로 평가합니다.
3. **승격 게이트**: 1~7일·14일·28일 묶음마다, 과거 구간과 최근 60일 둘 다에서 직전 가격보다 정확한 모델만 게시합니다. 못 넘으면 "예측 보류"입니다.
4. **내보내기·배포**: 결과를 정적 JSON으로 만들어 사이트와 함께 GitHub Pages에 올립니다. 학습이나 빌드가 실패하면 배포하지 않고 이전 사이트를 유지합니다.

서버 없이 이 과정이 하루 두 번 돌고, 운영비는 0원입니다. 가격·실험 기록·예측 기록은 모두 git 브랜치에 남아서, 어느 날 어떤 모델이 왜 게시됐는지 다시 따라갈 수 있습니다.

## 숫자로 보면

| | |
| --- | --- |
| 품목 | 10개 (등급까지 16개) |
| 데이터 | 2018년 1월부터 매일 |
| 게시된 예측 | 48묶음 중 37개 게시, 11개 보류 |
| 매일 학습 시간 | 약 71초 |

2026-12-17 [실행](https://github.com/wjyi0615/Justick_AI/actions/runs/50012178557) 기준

## 만들면서 중요했던 것

1. **"직전 가격"을 넘어야 게시.** 과거 구간에서는 모든 모델이 좋아 보였지만, 최근 60일만 따로 보니 3분의 1은 직전 가격보다 못했습니다. 그래서 두 기간 모두 통과해야 게시합니다. ([결정 기록](docs/decisions/0002-walk-forward.md))
2. **이상한 데이터부터 의심하기.** 거래가 거의 없던 날의 가격에서 출발한 예측은 오차가 3배였습니다. 그런 날은 학습에서 뺍니다. ([결정 기록](docs/decisions/0003-near-closure-days.md))
3. **모든 실행을 기록.** 어떤 데이터와 코드로 어떤 모델이 왜 뽑혔는지 매번 남겨서, 나중에 그대로 따라갈 수 있습니다.

## 기술적으로 보면

- **스택**: Python(scikit-learn, XGBoost, PyTorch), MLflow, FastAPI, SQLite, React + Vite, GitHub Actions, GitHub Pages
- **평가**: 시간 순서를 지키는 walk-forward 평가(30일 선정 구간 4개 + 최근 60일 확인 구간). 1~7일·14일·28일 묶음마다 직전 가격(persistence) 대비 오차로 게시 여부를 정하는 승격 게이트
- **실험 추적**: 매 실행을 MLflow에 기록(데이터·코드 커밋, 학습 코드 해시, 후보 점수, 선택 이유). 묶음별 모델 레지스트리와 `champion` 별칭, 매일의 예측을 run과 연결한 예측 기록
- **운영**: 서버 없이 하루 두 번 수집·학습·배포. 가격·MLflow·예측 기록은 git 데이터 브랜치에 커밋하고, 실행 실패·수집 실패·데이터 지연·실행 누락은 GitHub 이슈로 자동 알림
- **품질**: PR마다 CI 6종(단위 테스트, 모델 비교, Docker 통합 실행, 브라우저 스모크 테스트 등). 리팩터링은 바꾸기 전후 실제 출력이 같은지 비교해 확인

## 해결한 문제 몇 가지

| 문제 | 해결 |
| --- | --- |
| 정산 정정 거래 때문에 평균가가 음수로 계산됨 | 금액·물량이 0 이하인 거래를 빼고 해당 날짜를 다시 수집 ([#13](https://github.com/wjyi0615/Justick_AI/pull/13)) |
| 시장이 거의 쉰 날의 가격에서 출발한 예측 오차가 61% (평소 20%) | 그런 날을 자동으로 찾아 학습·예측에서 제외 ([#45](https://github.com/wjyi0615/Justick_AI/pull/45)) |
| 공공 API 연결이 몇 분씩 끊겨 수집 실패 | 요청당 10분 재시도, 2번 연속 실패할 때만 알림, 실패해도 저장된 데이터로 배포 ([#56](https://github.com/wjyi0615/Justick_AI/pull/56), [#60](https://github.com/wjyi0615/Justick_AI/pull/60)) |

나머지는 [운영 상세](docs/operations.md#운영하며-해결한-문제)에 있습니다.

## 직접 실행하기

```bash
docker compose up --build   # http://localhost:8080 (2025년 데이터로 데모)
```

공공 API로 실행하는 방법과 테스트는 [운영 상세](docs/operations.md)에 있습니다.

## 더 보기

- [구조와 폴더 설명](docs/architecture.md)
- [운영 상세](docs/operations.md): 실행 방법, 수집, 실험 기록(MLflow), 게시 기준, 실적 확인, 해결한 문제, 한계
- [개발 기록](docs/development-status.md): PR별 변경 이력
- [2025년 캡스톤 원본](docs/capstone-2025.md): 3인 팀 프로젝트로 시작해, 2026년에 혼자 다시 만들었습니다.

화면은 2025년 팀의 [Justick_front](https://github.com/Cha-nu/Justick_front) 디자인을 허락을 받아 복원했습니다.
