# AGENTS.md

pitbuddy는 iRacing 텔레메트리를 분석해 코너별 코칭과 레이스 전략을 음성으로 전하는 AI 레이스 엔지니어다.
무엇을 왜 만드는지는 [`docs/design.md`](docs/design.md), 현재 단계의 작업 목록은 [`docs/plans/`](docs/plans/)에 있다.

## 명령

```sh
uv sync                      # 의존성 설치 (Python 3.12, uv 필요)
uv run pitbuddy --version    # 실행
uv run pytest                # 테스트 (perf 마커 제외)
uv run pytest -m perf -s     # 60Hz 틱 예산 측정 (기기에 따라 흔들려 CI·기본 실행에서 제외)
uv run ruff check .          # 린트
uv run ruff format .         # 포맷 (CI는 --check)
uv run pyright               # 타입 검사 (src/는 strict)
```

PR 전에 위 검사 4개(`ruff check`, `ruff format --check`, `pyright`, `pytest`)가 모두 통과해야 한다. CI는 Ubuntu와 Windows에서 같은 검사를 돌린다.

## 구조

```
src/pitbuddy/
  cli.py        명령줄 진입점
  telemetry/    입력 계층: 실시간 SDK, .ibt, .npz를 같은 인터페이스로 제공
  analysis/     랩·코너 분할, 레퍼런스 비교, 코칭 메시지 선택 (순수 계산)
  speech/       숫자 읽기, 대사 템플릿, 음성 팩, 발화 스케줄러, 재생
tests/          pytest. 합성 데이터는 tests/synthetic.py
fixtures/       개인정보를 지운 실제 주행 데이터(.npz)
```

## 규칙

- **계산은 코드, 말은 LLM.** 수치와 판단은 코드로 결정론적으로 계산한다. LLM은 문장만 만든다.
- `telemetry/`는 pitbuddy의 다른 모듈을 import하지 않는다.
- `analysis/`는 오디오, 파일, 시간 대기를 모른다.
- 동작을 바꾸면 테스트도 함께 바꾼다. 테스트 기댓값은 구체적인 숫자로 쓴다.
- 새 의존성은 GPL-3.0과 호환되는 라이선스만 쓴다(가능하면 MIT/BSD/Apache). PR 본문에 라이선스를 적는다.
- 커밋 금지: 원본 `.ibt`, API 키, `.env`. 실제 데이터는 개인정보를 지운 `.npz`만 `fixtures/`에 넣는다.
- 설계를 바꾸는 변경은 `docs/design.md`를 같은 PR에서 고친다.

## 작업 방식

- 작업 1개 = 이슈 1개 = worktree 1개 = PR 1개.
- worktree는 `.claude/worktrees/<주제>`에 `origin/main` 기준으로 만들고 `git branch --unset-upstream`을 실행한다.
- 브랜치: `feat/…`, `fix/…`, `docs/…`, `chore/…`. 커밋 메시지: `feat: 한국어 요약` 형식.
- 역할: 사람 = 방향 결정·실주행 테스트·데이터 제공 / 리드(Claude 메인 세션) = 이슈·일정, 작업 배분, 설계 정합성 확인, 통합, 머지 / 구현 = Claude 서브에이전트 / 리뷰 = Codex.
- 흐름: 검사 통과 → PR → 리뷰 → 지적 처리 → 종료 기준을 만족하고 CI 녹색이면 리드가 머지하고 PR에 머지 근거를 남긴다.
  - 리뷰는 **그 PR 브랜치의 worktree에서, 커밋되지 않은 변경이 없는 상태로** `git fetch origin && codex review --base origin/main`을 실행하고, 리뷰한 커밋 SHA를 적어 둔다.
  - **PR head가 바뀌면(수정, main 병합 모두) 다시 리뷰**하고 새 SHA를 적는다.
  - 리뷰 종료 기준: P1(동작을 망가뜨림)은 반드시 고친다. P2·P3는 바로 고칠 수 있으면 고치고, 아니면 해당 작업 이슈에 기록한다. 마지막 리뷰에 P1이 없고 남은 지적이 모두 기록되었으면 머지할 수 있다.
  - 머지 직전에 `git fetch origin`으로 PR 브랜치가 최신 `origin/main`을 포함하는지 확인한다. 뒤처졌으면 `origin/main`을 병합하고 CI와 리뷰를 다시 거친다.
  - 머지는 `gh pr merge <번호> --merge --match-head-commit <리뷰한 SHA>`로 해서, 리뷰하지 않은 커밋이 머지되지 않게 한다.
- **사람의 승인 없이 머지하지 않는 것:** `docs/design.md`의 방향 변경, 계획(`docs/plans/`)에서 벗어난 범위·인터페이스 변경, 계획에 없는 런타임 의존성, 라이선스·개인정보·보안 관련 변경, 사용자에게 보이는 동작의 결정.
- 비판적 검토(`codex exec -s read-only`): 계약 확정, 통합 직전, 단계 종료, 설계 변경 때. 결과는 GitHub 이슈에 남긴다.
- PR 본문에는 변경 요약만 쓴다. AI 생성 표기나 머지 경위는 쓰지 않는다.
