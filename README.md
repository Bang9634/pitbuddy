<div align="center">

<h1><img src="docs/assets/logo.png" alt="pitbuddy" width="384"></h1>

**iRacing을 위한 오픈소스 AI 레이스 엔지니어**

실시간 텔레메트리를 분석해 F1 팀 라디오처럼 코너별 코칭과 레이스 전략을 음성으로 전해 주는 무료 도구입니다.<br>
한국어와 영어를 지원하고, LLM은 내 API 키로 씁니다.

*An open-source AI race engineer for iRacing — corner-by-corner coaching and strategy calls over voice, in Korean and English.*

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
![Platform: Windows](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)
![Python](https://img.shields.io/badge/python-3776AB?logo=python&logoColor=white)
![Status: Design](https://img.shields.io/badge/status-design%20phase-orange)

[소개](#소개) · [하는 말](#엔지니어가-하는-말) · [작동 방식](#작동-방식) · [로드맵](#로드맵) · [기여하기](#기여하기)

</div>

> [!WARNING]
> **pitbuddy는 아직 설계 단계입니다.** 설치하거나 실행할 수 있는 버전이 없습니다.
> 아래 내용은 목표로 하는 동작이며, 진행 상황은 [로드맵](#로드맵)에서 확인할 수 있습니다.

---

## 소개

주행 중에는 텔레메트리 화면을 볼 수 없습니다. pitbuddy는 레이스 엔지니어처럼 데이터를 대신 보고, **직선 구간에서 짧게** 필요한 말만 해 줍니다.

- 🎯 **코너별 코칭** — 내 베스트 랩과 비교해 어느 코너에서 몇 초를 잃었는지, 브레이크를 몇 미터 일찍 밟았는지 알려 줍니다.
- 📊 **레이스 전략** — 앞뒤 차와의 간격 변화, 연료, 남은 랩, 피트 창을 계산해 푸시할지 세이브할지 판단합니다.
- 🗣️ **음성 질문** — 휠 버튼을 누르고 "연료 몇 랩 남았어?"라고 물으면 답합니다.
- 🇰🇷 **제대로 된 한국어** — 레이싱 용어의 발음과 표기를 사전으로 관리합니다.
- 🔑 **BYOK, 서버 없음** — 내 API 키를 넣어 쓰고, 텔레메트리는 내 PC 밖으로 나가지 않습니다.
- 🤝 **Crew Chief와 함께** — 스포터는 Crew Chief나 iRacing 내장 스포터에 맡기고, 옆에 차가 있거나 배틀 중이면 말을 멈춥니다.

## 엔지니어가 하는 말

```text
🎧  "3번 코너, 브레이크 너무 일러. 베스트보다 0.31초 잃었어. 다음 랩엔 10미터쯤 더 들어가도 돼."
🎧  "앞차와 1.24초, 랩당 0.30초씩 줄이고 있어. 푸시해."
🎧  "뒤 간격 충분해. 연료 세이브 모드."
🎧  "최근 세 랩 동안 코너 속도가 계속 떨어지고 있어. 타이어 아끼자."
```

말하는 양은 랩당 한두 마디로 제한합니다. 한 번의 실수와 반복되는 패턴을 구분해, 여러 랩에서 반복될 때만 강하게 말합니다.

## 작동 방식

```mermaid
flowchart LR
    SDK["iRacing SDK<br/>(60Hz)"] --> COL["텔레메트리 수집"]
    IBT[".ibt 녹화 파일"] -.재생.-> COL
    COL --> ANA["분석 엔진<br/>코너 비교 · 간격 · 연료"]
    ANA --> MSG["메시지 선별<br/>우선순위 · 신뢰도 · 빈도"]
    MSG --> SCH["발화 스케줄러<br/>직선 구간에서만"]
    SCH --> FAST["빠른 경로<br/>템플릿 + 음성 팩"]
    SCH --> SLOW["느린 경로<br/>LLM → TTS"]
    FAST --> OUT(["🔊 오디오"])
    SLOW --> OUT
```

**계산은 코드가, 말은 LLM이 합니다.** 손실 시간, 브레이크 지점, 간격, 연료, 피트 창은 모두 코드로 결정론적으로 계산합니다. LLM은 랩 요약과 자유 질문에만 쓰기 때문에, API 키가 없어도 코칭과 정보 전달은 동작합니다.

## 로드맵

- [ ] **1단계 · 코너 코칭 MVP** (LLM 없음)
  - 이번 세션 베스트 랩을 기준으로 코너 자동 분할과 비교
  - 한/영 템플릿 음성, 직선 구간에서만 랩당 1~2마디
- [ ] **2단계 · 전략 라디오**
  - 연료, 간격, 남은 랩, 피트 창, 푸시/세이브 판단
  - Crew Chief·내장 스포터와 겹치지 않게 자동으로 말 멈추기
- [ ] **3단계 · LLM 연동 (BYOK)**
  - OpenAI 호환 엔드포인트 기반으로 OpenAI, Anthropic, Gemini, 로컬 모델 지원
  - 랩 요약, 스틴트 리뷰
- [ ] **4단계 · 음성 질문**
  - 휠 버튼 푸시투톡 + 음성 인식
- [ ] **5단계 · 확장**
  - 타이어 상태 추정, 과거 `.ibt` 레퍼런스, 트랙별 코너 데이터, GUI, 엔지니어 톤 설정

## 요구 사항

| 항목 | 내용 |
|---|---|
| 운영체제 | Windows (iRacing SDK가 Windows 전용) |
| 게임 | iRacing |
| LLM / TTS 키 | 선택. 없으면 템플릿 음성만으로 동작 |

> 설치 방법은 첫 릴리스와 함께 추가됩니다.

## 비용

pitbuddy는 무료입니다. 템플릿 음성은 API를 쓰지 않으며, LLM은 랩 요약과 질문에만 호출됩니다. 레이스당 예상 API 비용은 LLM 연동(3단계) 이후 측정해 이곳에 적겠습니다.

## 기여하기

아이디어, 버그 제보, 다른 도구를 써 본 경험담은 [이슈](https://github.com/pitbuddy/pitbuddy/issues)로 언제든 환영합니다.

외부 Pull Request는 기여자 라이선스 동의(CLA) 절차를 준비한 뒤부터 받을 예정입니다. 앞으로 트랙별 코너 데이터와 한국어 용어 사전은 누구나 기여하기 쉬운 데이터 파일로 관리할 계획입니다.

## 라이선스

[GNU General Public License v3.0](LICENSE)

---

<div align="center">
<sub>pitbuddy는 iRacing.com Motorsport Simulations와 관련이 없는 비공식 커뮤니티 프로젝트입니다.<br>
iRacing은 iRacing.com Motorsport Simulations, LLC의 상표입니다.</sub>
</div>
