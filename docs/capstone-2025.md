# 2025년 캡스톤 원본

중앙대학교 캡스톤디자인(2), 2025.03–2025.06, 3인 팀 프로젝트(배성빈, 이우중, 이찬우). 농산물 도매가격과 반입량을 분석해 가격 예측 결과를 제공하는 서비스였고, 이우중은 ML·백엔드·서비스 기획을 맡았습니다.

| 구성 요소 | 저장소 |
| --- | --- |
| AI 연구 및 모델 | [Justick_AI](https://github.com/wjyi0615/Justick_AI) |
| 데이터 수집 · 예측 실행 · 업로드 | [Justick_system](https://github.com/Cha-nu/Justick_system) |
| 프론트엔드 | [Justick_front](https://github.com/Cha-nu/Justick_front/) |
| 배포 및 스케줄러 설정 | [Justick_server](https://github.com/Cha-nu/Justick_server) |

- 품목별 HIGH(상), SPECIAL(특) 등급의 가격 및 반입량 분석
- XGBoost, LSTM, DLinear 등 모델 비교와 EWC 기반 지속학습 실험
- 1·7·28일 예측 결과를 결합하는 Prediction Manager 및 모델 갱신 코드

| 연구 단계 | 코드 및 데이터 |
| --- | --- |
| 초기 EDA / 모델 비교 | [Data_250409](../data/Data_250409/) |
| 지속학습 실험 | [Data_250520](../data/Data_250520/) |
| 품목별 모델 비교 | [Data_250601](../data/Data_250601/) |
| 학습 · 갱신 · CSV 출력 | [Data_250605](../data/Data_250605/) |
| 최종 과거 데이터 스냅샷 | [Data_250610](../data/Data_250610/) |

[기존 README 보관본](legacy-readme.md) · [기말 발표 자료](presentations/week15_%EA%B8%B0%EB%A7%90%EB%B0%9C%ED%91%9C_%EB%86%8D%EC%82%B0%EB%AC%BC%20%EA%B0%80%EA%B2%A9%20%EC%98%88%EC%B8%A1%20%EC%84%9C%EB%B9%84%EC%8A%A4.pdf) · 기존 웹 주소 justick.iptime.org (학기 종료 후 팀 서버와 함께 내림)

2026년 재구성은 원래 팀 코드를 복제하지 않고 공개된 인터페이스와 흐름을 참고해 새로 작성했습니다.
