# 1단계: 코너 코칭 MVP 구현 계획

> **에이전트 작업자용:** 이 계획은 작업(Task) 단위로 구현한다. 작업 1개 = 이슈 1개 = worktree 1개 = PR 1개. 단계는 체크박스(`- [ ]`)로 추적한다. 각 작업의 Interfaces 블록이 이웃 작업과의 약속이다. 이름과 타입을 바꾸지 말 것.

**Goal:** 녹화(`.ibt`)나 실시간 iRacing 텔레메트리에서 코너별 손실을 계산하고, 직선 구간에서만 랩당 1~2마디 한국어/영어 음성 코칭을 재생한다.

**Architecture:** `telemetry`(입력) → `analysis`(랩·코너·비교·코칭 선택, 순수 함수) → `Message`(계약) → `speech`(템플릿·숫자 읽기·음성 팩·스케줄러) → 오디오. `engine`이 이들을 묶고, 같은 엔진이 `replay`(녹화)와 `run`(실시간)을 모두 처리한다.

**Tech Stack:** Python 3.12, uv, ruff, pyright, pytest, GitHub Actions(Ubuntu+Windows). 의존성: pyirsdk(MIT), numpy(BSD), scipy(BSD), PyYAML(MIT), sounddevice(MIT).

**Spec:** `docs/design.md`

## Global Constraints

- Python `>=3.12,<3.13`. 패키지 이름·CLI 명령·import 이름은 모두 `pitbuddy`.
- 새 의존성은 GPL-3.0 호환 라이선스만. 가능하면 MIT/BSD/Apache. PR 본문에 새 의존성과 라이선스를 적는다.
- `pitbuddy.telemetry`는 pitbuddy의 다른 하위 패키지를 import하지 않는다(테스트로 강제, Task 2).
- `analysis`는 오디오·파일·시간(sleep)을 모른다. 같은 입력에 같은 결과(결정론).
- 숫자 읽기: 시간(`*_s`) 소수 둘째 자리, 거리(`*_m`)·속도(`*_kmh`)·코너 번호는 정수.
- 브레이크를 늦추라는 조언 거리 = `min(레퍼런스와의 차이, 10m)`. 상수 `MAX_BRAKE_ADVICE_M = 10`은 `analysis/coach.py`에 둔다.
- 코칭 메시지는 랩당 최대 2개(설정 1 또는 2).
- 원본 `.ibt`, API 키는 커밋 금지. fixture는 Task 11의 `fixture cut`으로 만든 `.npz`만.
- PR 본문에는 변경 요약만 쓴다. AI 생성 표기, 머지 경위 메모 금지. 커밋 메시지는 `feat:`/`fix:`/`docs:`/`test:`/`chore:` 접두어 + 한국어 요약.
- 단위: 내부 계산은 SI(m, m/s, s). km/h 변환은 메시지 파라미터 만들 때만.

## Review Focus

1. **아직 유효 랩이 없는 세션**(아웃랩, 첫 랩만 있음): 레퍼런스가 없으므로 아무 말도 하지 않고 크래시하지 않는다. → Task 5, Task 6 테스트
2. **출발선(S/F)을 가로지르는 구간**: 말해도 되는 구간이 0.95→0.04처럼 감싸 넘어가거나, 코너가 출발선에 걸쳐도 동작한다. → Task 4, Task 9 테스트
3. **변수가 빠진 녹화 파일**(`PlayerTrackSurface`, 사고 카운트 없음): 유효 랩 판정은 해당 규칙만 건너뛰고 계속한다. → Task 3 테스트
4. **랩 번호가 튀는 경우**(리셋, 견인, 피트 복귀로 Lap이 2 이상 증가하거나 감소): 그 랩은 무효, 이후 정상 진행. → Task 3 테스트
5. **음성 팩에 조각이 빠진 경우**(사용자 커스텀 팩 일부만 등록): 기본 팩 조각으로 대체하고, 그것도 없으면 그 메시지만 건너뛰고 경고 로그. 주행 중 크래시 금지. → Task 8 테스트

---

## 파일 구조

```
pyproject.toml, uv.lock, AGENTS.md, CLAUDE.md, .github/workflows/ci.yml
src/pitbuddy/
  __init__.py            __version__
  cli.py                 argparse 하위 명령: analyze, replay, run, voices build, fixture cut
  messages.py            Message, Priority (계약 2)
  geometry.py            CornerSpan, SpeakZone, pct_in_span (analysis·speech 공용)
  engine.py              Engine, SpokenRecord, EngineStartError: 소스 → 분석 → 스케줄러 → 플레이어
  track.py               TrackFile, load_track_file, find_track_file (YAML 파일 I/O라 analysis 밖)
  telemetry/             (계약 1) 다른 pitbuddy 모듈 import 금지
    frame.py             Frame, SessionInfo
    source.py            TelemetrySource Protocol
    npz.py               NpzSource, write_npz (fixture/녹화 형식)
    ibt.py               IbtSource (pyirsdk IBT)
    live.py              LiveSource (pyirsdk IRSDK)
  analysis/
    laps.py              Lap, LapSplitter
    corners.py           segment_corners, derive_speak_zones
    compare.py           CornerMetrics, CornerDelta, measure_corner, compare_laps
    coach.py             Coach (메시지 선택 정책)
  speech/
    numbers.py           read_number_ko, read_number_en
    templates.py         Templates, render → list[str] 조각
    voicepack.py         VoicePack, build_voice_pack, SystemTTS
    scheduler.py         Scheduler
    player.py            Player Protocol, SoundDevicePlayer, SilentPlayer
  data/
    templates/ko.yaml, en.yaml
    tracks/              트랙 파일 (Task 11)
tests/
  synthetic.py           합성 트랙·랩 생성기 (테스트 전용)
  test_*.py
fixtures/                .npz 실제 데이터 (Task 11)
```

## 작업 순서와 병렬화

```
T1 → T2 ─┬→ T3 → T4 → T5 → T6 ─┐
         └→ T7 → T8 → T9 ───────┴→ T10 → T11(사용자 .ibt 필요) → T12(Windows)
```
T2 이후 `analysis` 줄(T3~T6)과 `speech` 줄(T7~T9)은 서로 모른 채 병렬로 진행할 수 있다.

---

### Task 1: 프로젝트 초기화, CI, 에이전트 지침

**Files:**
- Create: `pyproject.toml`, `uv.lock`, `src/pitbuddy/__init__.py`, `src/pitbuddy/cli.py`, `tests/test_cli.py`, `.github/workflows/ci.yml`, `AGENTS.md`, `CLAUDE.md`

**Interfaces:**
- Produces: `pitbuddy.__version__: str = "0.1.0"`, `pitbuddy.cli.main(argv: list[str] | None = None) -> int`, 콘솔 스크립트 `pitbuddy = "pitbuddy.cli:main"`. 검증 명령 4개(아래 Step 5).

- [ ] **Step 1: uv 설치 확인** — `uv --version`이 없으면 `brew install uv`. Python은 `uv python install 3.12`.
- [ ] **Step 2: 실패하는 테스트**

```python
def test_version_flag(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "pitbuddy 0.1.0"
```

- [ ] **Step 3: 구현** — `uv init --package --name pitbuddy`, src 레이아웃, hatchling 빌드. dev 의존성: pytest, ruff, pyright. ruff 규칙 `E,F,I,UP,B,SIM`, line-length 100. pyright `strict`는 `src/`만.
- [ ] **Step 4: CI** — `.github/workflows/ci.yml`: push·PR에서 `ubuntu-latest`, `windows-latest` 매트릭스로 Step 5의 4개 명령 실행. `astral-sh/setup-uv` 사용.
- [ ] **Step 5: 검증** — 모두 통과해야 함:
  `uv run ruff check .` / `uv run ruff format --check .` / `uv run pyright` / `uv run pytest`
- [ ] **Step 6: 지침 작성**
  - `CLAUDE.md`: `@AGENTS.md` 한 줄.
  - `AGENTS.md`(한 화면): 목적 한 줄과 `docs/design.md` 링크, Step 5의 명령(실제로 돌려 본 것만), 폴더 구조(위 파일 구조 요약), 규칙(Global Constraints 요약, 작업 1개=이슈 1개=worktree 1개=PR 1개, worktree 위치 `.claude/worktrees/<주제>`, 리뷰·머지 규칙, 테스트 없는 동작 변경 금지, 문서와 코드 정합성).
- [ ] **Step 7: Commit** — `chore: 프로젝트 초기화와 CI, 에이전트 지침 추가`. PR을 올려 CI가 두 OS에서 녹색인지 확인한다.

---

### Task 2: 계약 — 텔레메트리 프레임·소스·메시지, npz 형식, 합성 데이터

**Files:**
- Create: `src/pitbuddy/telemetry/{__init__,frame,source,npz}.py`, `src/pitbuddy/messages.py`, `src/pitbuddy/geometry.py`, `tests/test_geometry.py`, `tests/synthetic.py`, `tests/test_npz.py`, `tests/test_boundaries.py`

**Interfaces (Produces):**

```python
# telemetry/frame.py
@dataclass(frozen=True, slots=True)
class SessionInfo:
    track_id: int; track_name: str; track_config: str
    track_length_m: float; car_name: str

@dataclass(frozen=True, slots=True)
class Frame:
    session_time: float      # s
    lap: int
    lap_dist: float          # m
    lap_dist_pct: float      # 0..1
    speed: float             # m/s
    throttle: float          # 0..1
    brake: float             # 0..1
    steering: float          # rad
    gear: int
    fuel_level: float        # L
    on_pit_road: bool
    track_surface: int | None = None   # irsdk_TrkLoc, 3=OnTrack, 0=OffTrack
    incidents: int | None = None
    car_left_right: int | None = None  # 실시간 전용 (2단계)

# telemetry/source.py
class TelemetrySource(Protocol):
    @property
    def session(self) -> SessionInfo: ...
    def frames(self) -> Iterator[Frame]: ...   # 60Hz, 시간순. 끝나면 종료
    @property
    def realtime(self) -> bool: ...            # 실시간 소스면 True

# telemetry/npz.py
def write_npz(path: Path, session: SessionInfo, frames: Iterable[Frame]) -> None
class NpzSource:  # TelemetrySource 구현, realtime=False
    def __init__(self, path: Path) -> None

# messages.py
class Priority(IntEnum): URGENT = 0; STRATEGY = 1; COACHING = 2; INFO = 3

@dataclass(frozen=True, slots=True)
class Message:
    template_id: str                  # 예: "coach.brake_early"
    params: Mapping[str, int | float] # 이름 접미사로 읽는 법 결정(_s, _m, _kmh)
    priority: Priority
    strength: Literal["light", "strong"]
    created_at: float                 # session_time
    expires_at: float                 # session_time (안전장치)
    corner_start_pct: float | None = None  # 이 코너 진입 전 구간에서만 말함
    target_lap: int | None = None          # 이 랩의 그 코너 진입 전까지만 유효
# TEMPLATE_PARAMS: 템플릿 ID → 필수 파라미터 집합. Message 생성 시 검증(빠짐·초과 모두 ValueError).
#   coach.brake_early / brake_late / throttle_late: corner, loss_s, distance_m
#   coach.min_speed_low: corner, loss_s, speed_kmh      coach.time_loss: corner, loss_s
#   값은 모두 0 이상. distance_m은 "말할 조언 거리"(관측 차이 아님, 상한 적용 후).

# geometry.py
@dataclass(frozen=True)
class CornerSpan: number: int; start_pct: float; end_pct: float   # 반개구간 [start, end). end<start 이면 S/F를 가로지름
@dataclass(frozen=True)
class SpeakZone: start_pct: float; end_pct: float
def pct_in_span(pct: float, start: float, end: float) -> bool      # [start, end), S/F 감싸기, 1.0≡0.0
def pct_distance(from_pct: float, to_pct: float) -> float          # 앞으로 진행 방향 거리(0..1), 감싸기 처리

# tests/synthetic.py — 합성 트랙(길이 3000m, 코너 3개)
@dataclass(frozen=True)
class SyntheticCorner: start_pct: float; end_pct: float; apex_kmh: float
CORNERS = [SyntheticCorner(0.20, 0.30, 90), SyntheticCorner(0.50, 0.60, 120), SyntheticCorner(0.80, 0.88, 150)]
def synthetic_session() -> SessionInfo   # track_id=999999
def synthetic_lap(lap: int, t0: float, *, brake_shift_m: dict[int, float] | None = None,
                  min_speed_delta_kmh: dict[int, float] | None = None,
                  off_track: bool = False, pit: bool = False,
                  corners: Sequence[SyntheticCorner] | None = None) -> list[Frame]   # corners로 S/F 코너·코너 없는 트랙
def synthetic_session_frames(laps: list[dict]) -> list[Frame]  # 각 dict는 synthetic_lap 키워드
```

합성 랩 규칙: 직선 속도 250km/h, 각 코너 정점 속도 90/120/150km/h. 각 코너 시작 pct에서 브레이크 1.0, 정점까지 감속, 정점 이후 끝 pct까지 스로틀 1.0으로 가속. `brake_shift_m[c] = -12`면 코너 c의 브레이크를 12m 일찍 시작한다(코너 번호 1부터). 시간은 속도를 적분해 계산하므로 브레이크를 일찍 밟으면 실제로 시간이 늘어난다.

- [ ] **Step 1: 실패하는 테스트**

```python
def test_npz_roundtrip(tmp_path):
    frames = synthetic_session_frames([{}, {}])
    write_npz(tmp_path / "s.npz", synthetic_session(), frames)
    src = NpzSource(tmp_path / "s.npz")
    assert src.session == synthetic_session()
    assert list(src.frames()) == frames
    assert src.realtime is False

def test_synthetic_brake_shift_costs_time():
    base = synthetic_lap(1, 0.0); early = synthetic_lap(1, 0.0, brake_shift_m={1: -12})
    assert early[-1].session_time - base[-1].session_time > 0.05

def test_pct_in_span_wraps():
    assert pct_in_span(0.98, 0.95, 0.04) and pct_in_span(0.02, 0.95, 0.04) and not pct_in_span(0.5, 0.95, 0.04)
def test_pct_distance_wraps():
    assert pct_distance(0.97, 0.03) == pytest.approx(0.06)

def test_telemetry_imports_nothing_else():
    # src/pitbuddy/telemetry/*.py 를 ast로 파싱해 "pitbuddy." import가 telemetry 밖을 가리키면 실패
    ...
```

- [ ] **Step 2: 실패 확인** — `uv run pytest tests/test_npz.py tests/test_geometry.py tests/test_boundaries.py -v`
- [ ] **Step 3: 구현** — npz는 Frame 필드별 배열 + `session` JSON 문자열. 선택 필드가 전부 `None`이면 열 생략, 일부만 `None`이면 값 + `__mask__<필드>`. 주어진 경로에 그대로 쓴다.
- 소스 계약(`TelemetrySource` docstring): `frames()` 한 번 = 세션 하나(세션이 바뀌면 스트림 종료), `session`은 첫 프레임 전에 준비, `session_time` 순증가·중복 없음.
- [ ] **Step 4: 통과 확인** 후 **Commit** `feat: 텔레메트리·메시지 계약과 npz 형식 추가`

---

### Task 3: 랩 분할과 유효 랩 판정

**Files:** Create `src/pitbuddy/analysis/{__init__,laps}.py`, `tests/test_laps.py`

**Interfaces:**
- Consumes: `Frame` (T2)
- Produces:

```python
@dataclass(frozen=True)
class Lap:
    number: int
    frames: tuple[Frame, ...]
    lap_time: float              # 마지막 프레임 - 첫 프레임 session_time
    valid: bool
    invalid_reason: str | None   # "first", "pit", "off_track", "incident", "incomplete", "lap_jump"
    lead_in: tuple[Frame, ...]   # 직전 랩의 프레임(피트 정차 구간은 정차마다 첫·마지막 정차 프레임만 남김). 랩 번호가 이어지지 않거나 첫 랩이면 ()
                                 # 압축된 프레임은 모두 피트 프레임이라 그 구간을 포함한 창은 window_is_clean에서 어차피 깨끗하지 않다

def window_is_clean(frames: Sequence[Frame]) -> bool
    # 비교 창 안의 프레임이 모두 정상 주행인지: on_pit_road False, track_surface가 -1·0·1·2가 아님(None이면 건너뜀),
    # incidents 증가 없음(None이면 건너뜀), 랩 번호가 1씩만 증가

class LapSplitter:
    def feed(self, frame: Frame) -> Lap | None   # 랩이 끝나는 프레임에서 완성된 Lap 반환
```

무효 규칙(순서대로 첫 사유 기록): 소스의 첫 랩 → `first` / `on_pit_road`가 한 번이라도 True 또는 `track_surface`가 -1·1·2 → `pit` / `track_surface == 0` → `off_track` / `incidents` 증가 → `incident` / 랩 커버리지(`lap_dist_pct` 최댓값−최솟값) < 0.97 → `incomplete` / 직전 랩 번호+1이 아님 → `lap_jump`. `track_surface`나 `incidents`가 `None`이면 그 규칙만 건너뛴다.

- [ ] **Step 1: 실패하는 테스트** (합성 데이터 사용)

```python
def test_first_lap_invalid_rest_valid():       # 랩 3개 → [first, valid, valid]
def test_off_track_lap_invalid():              # off_track=True 랩 → "off_track"
def test_pit_lap_invalid():                    # pit=True → "pit"
def test_missing_surface_skips_rule():         # track_surface=None 프레임 → valid
def test_lap_jump_invalid_then_recovers():     # 랩 번호 2→4 → 4는 "lap_jump", 5는 valid
def test_not_in_world_is_pit():                # track_surface=-1 프레임 → "pit"
def test_lead_in_is_previous_lap():            # 두 번째 랩의 lead_in == 첫 랩 프레임, 첫 랩은 ()
def test_lead_in_empty_after_lap_jump():       # 랩 2→4 → 4의 lead_in == ()
def test_window_is_clean_rules():              # off_track·pit·incident 증가·랩 번호 건너뜀 각각 False, 정상 True
```

- [ ] **Step 2~4:** 실패 확인 → 구현 → `uv run pytest tests/test_laps.py -v` 통과
- [ ] **Step 5: Commit** `feat: 랩 분할과 유효 랩 판정`

---

### Task 4: 코너 분할, 말해도 되는 구간, 트랙 파일

**Files:** Create `src/pitbuddy/analysis/corners.py`, `src/pitbuddy/track.py`, `tests/test_corners.py`, `tests/test_track.py`

트랙 파일 읽기는 파일 I/O이므로 `analysis/`가 아니라 `pitbuddy/track.py`에 둔다(`analysis/`는 파일을 모른다).

**Interfaces:**
- Consumes: `Lap`, `SessionInfo`, `CornerSpan`, `SpeakZone`, `pct_in_span` (T2 `geometry`)
- Produces:

```python
# analysis/corners.py — track_length_m은 SessionInfo.track_length_m(프레임에서 추정하지 않음)
def segment_corners(lap: Lap, track_length_m: float) -> list[CornerSpan]
def derive_speak_zones(lap: Lap, corners: list[CornerSpan], track_length_m: float) -> list[SpeakZone]

# track.py
@dataclass(frozen=True)
class TrackFile:
    track_id: int; config: str; name: str
    corners: list[CornerSpan]; speak_zones: list[SpeakZone]
def load_track_file(path: Path) -> TrackFile
def find_track_file(session: SessionInfo, dirs: list[Path]) -> TrackFile | None   # track_id+config 일치
# find_track_file: 읽고 검증한 파일은 track_id·config가 세션과 같을 때만 쓴다. 검증에 실패한 파일은 머리
# (track_id·config 줄)로 이 트랙 파일인지 판단해 그렇다면(또는 track_id를 읽을 수 없으면) 파일 경로를 담은
# ValueError, 다른 트랙 파일이면 건너뛴다. load_track_file 검증: 필수 키·형식, 코너 번호 1..n,
# pct ∈ [0, 1), 길이 0 구간 없음, 코너끼리·발화 구간과 코너가 겹치지 않음(출발선 감싸기 포함).
```

`segment_corners` 알고리즘: 속도를 1m 간격(`track_length_m` 기준 격자, 값이 유한하지 않은 샘플은 버림)으로 재표본화하고 15m 이동평균(트랙은 원형이므로 재표본화·평활·극값·경계 탐색 모두 **출발선을 이어 붙인 원형 배열**에서 한다. 예: 배열을 세 번 이어 붙여 가운데만 쓰기) → `scipy.signal.find_peaks(-speed, prominence=8/3.6)`로 극소점. 각 극소점에서 **실제 진입·탈출 지점**으로 경계를 잡는다(속도 극대점은 탐색 한계로만 쓴다). 극대점은 이웃 극소점 사이의 가장 높은 점이 아니라 극소점에서 앞·뒤로 **가장 가까운** 평활 속도 극대점(평평하면 극소점에 가까운 끝)이다:
- 시작 = 극소점 이전(직전 극대점까지) 마지막으로 `brake >= 0.10`이 시작된 지점. 브레이크가 없으면 속도가 직전 극대점보다 3% 떨어지기 시작한 지점, 3%까지 떨어지지 않는 얕은 코너면 감속이 시작되는 직전 극대점.
- 끝 = 극소점 이후 다음 속도 극대점까지 안에서 `throttle >= 0.98`이고 `|steering| < 0.05 rad`가 처음 함께 성립한 지점(풀 스로틀이어도 핸들을 꺾고 있으면 아직 코너). 그 안에 없으면 다음 속도 극대점.
- 인접 코너가 겹치면 두 극소점의 중간에서 자른다. 번호는 lap_dist 순서대로 1부터, 출발선에 걸친 코너는 `end < start`. 극소점이 없으면 빈 리스트.

`derive_speak_zones`: 코너 구간 밖에서 `throttle >= 0.98`, `brake == 0`, `|steering| < 0.05 rad`가 연속 2.0초 이상인 구간(코너 끝을 대체 규칙으로 잡았어도 핸들을 꺾는 동안은 구간이 아님). 구간 경계는 격자가 아니라 코너의 정확한 경계로 잘라 코너와 겹치지 않는다. 트랙 파일이 있으면 파일 값이 우선한다(엔진에서 처리, T10).

트랙 파일 YAML:

```yaml
track_id: 999999
config: ""
name: Synthetic
corners:
  - {number: 1, start_pct: 0.20, end_pct: 0.30}
speak_zones:
  - {start_pct: 0.92, end_pct: 0.15}
```

- [ ] **Step 1: 실패하는 테스트**

```python
def test_segments_three_synthetic_corners():   # 3개, 각 시작이 합성 브레이크 시작 ±5m, 극소점이 구간 안
def test_corners_leave_straights():            # 합성 랩에서 derive_speak_zones 결과가 3개 이상, 코너와 겹침 없음
def test_straight_only_lap_has_no_corners():   # 코너 없는 합성 랩(오벌 흉내) → []
def test_speak_zones_avoid_corners():          # 모든 zone이 어떤 코너와도 겹치지 않음
def test_corner_across_sf_line():              # corners=[SyntheticCorner(0.985, 0.06, 90)](정점이 출발선 뒤) → 하나의 CornerSpan(end<start), 시작 ≈ 0.985
def test_corner_ending_at_line_measured():     # 끝이 1.0에 닿는 코너도 next_head 첫 샘플로 측정됨(None 아님)
def test_partial_throttle_exit_falls_back():   # 탈출 스로틀이 0.98에 못 미치는 랩 → 끝 = 다음 속도 극대점
def test_full_throttle_while_steering_is_corner(): # 기본 합성 랩: 코너 1의 끝 ≥ 조향이 0이 되는 지점(0.30), 발화 구간이 그 앞에서 시작하지 않음
def test_find_track_file_by_id(tmp_path):      # 위 YAML 저장 → 찾음 / 다른 id → None
```

- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: Commit** `feat: 코너 자동 분할, 발화 구간, 트랙 파일`

---

### Task 5: 코너 비교

**Files:** Create `src/pitbuddy/analysis/compare.py`, `tests/test_compare.py`

**Interfaces:**
- Consumes: `Lap`, `CornerSpan`
- Produces:

```python
@dataclass(frozen=True)
class CornerMetrics:
    # 모든 거리는 코너 시작 기준으로 펼친 미터(음수 = 코너 시작 전). 출발선을 넘어도 연속.
    brake_m: float | None        # 탐색 창 [max(start-150m, 직전 코너 끝), 최저속 지점]에서 첫 brake>=0.10
    min_speed: float             # m/s
    throttle_m: float | None     # 최저속 이후 첫 throttle>=0.90
    time_in_window: float        # 창 [max(start-150m, 직전 코너 끝), end] 통과 시간, 경계 시각은 보간(s)

@dataclass(frozen=True)
class CornerDelta:
    corner: int
    brake_m: float | None        # lap - ref. 음수 = 일찍 밟음
    min_speed: float             # lap - ref (m/s). km/h 변환은 메시지 만들 때만
    throttle_m: float | None     # lap - ref. 양수 = 늦게 밟음
    loss_s: float                # lap - ref. 양수 = 잃음

def measure_corner(samples: Sequence[Frame], entry_lap: int, span: CornerSpan, prev_end_pct: float,
                   track_length_m: float) -> CornerMetrics | None
    # samples: entry_lap에 진입한 이 코너의 비교 창을 포함하는 연속 프레임(직전 랩 꼬리 ~ 다음 랩 머리 가능).
    # 거리는 lap_dist_pct × track_length_m으로 펼친다. 펼치기는 랩 번호가 아니라 위치로 한다: 연속한 두 샘플의
    # pct가 0.5 넘게 줄면 한 바퀴를 더하고 0.5 넘게 늘면 뺀다(출발선에서 랩 카운터와 위치가 몇 프레임 어긋나도
    # 끊기지 않음). 랩 번호는 entry_lap이 몇 번째 바퀴인지 정할 때만 쓴다(출발선에서 먼 pct 0.1~0.9 샘플의 다수결).
    # 거리는 "entry_lap의 코너 시작" 기준. 직전 코너 끝은 코너 시작에서 진행 반대 방향으로 가장 가까운 그 위치.
    # 코너 끝·직전 코너 끝도 샘플과 같은 식((바퀴 + pct) × track_length_m)으로 계산해 경계 샘플과 정확히 맞춘다.
    # min_speed는 코너 [start, end] 안 유한한 속도의 최저값(없으면 None). 브레이크·스로틀 시작 위치는 앞 점과 선형 보간:
    # 창 시작에서 보간한 브레이크가 이미 0.10 이상이면 창 시작. throttle_m은 교차가 [최저속 지점, 코너 끝] 안일 때만.
    # 창의 시작·끝을 샘플이 감싸지 못하거나 window_is_clean(경계 앞뒤 샘플 사이의 원래 프레임 전부, 위치가
    # 유한하지 않은 프레임 포함)이 False면 None
def occurrence_samples(lap: Lap, span: CornerSpan, next_head: Sequence[Frame] = ()) -> tuple[Frame, ...]
    # lap에 진입한 코너의 samples = lap.lead_in + lap.frames + next_head
    # next_head: 다음 랩의 머리. measure_corner와 같은 펼친 위치로 코너 끝을 처음 넘는 샘플까지만 붙인다(랩 안에서
    # 이미 넘으면 붙이지 않음). 랩 카운터가 출발선보다 일찍 바뀌어 next_head 머리에 출발선 전 샘플이 있어도 안전
def compare_laps(lap: Lap, ref: Lap, corners: list[CornerSpan], track_length_m: float) -> list[CornerDelta]
    # 출발선을 넘지 않는 코너만(끝이 출발선인 코너는 T4가 end≈0.0 < start로 내므로 제외 → compare_occurrence와
    # next_head로 처리). 직전 코너 끝은 corners에서 진행 반대 방향으로 가장 가까운 코너(첫 코너는 마지막 코너, 원형).
    # 어느 한쪽이 None인 코너는 결과에서 뺀다
def compare_occurrence(samples: Sequence[Frame], entry_lap: int, ref_samples: Sequence[Frame], ref_entry_lap: int,
                       span: CornerSpan, prev_end_pct: float, track_length_m: float) -> CornerDelta | None
```

- [ ] **Step 1: 실패하는 테스트**

```python
def test_brake_early_detected():
    # ref = 기본 랩, lap = brake_shift_m={2: -12}
    d = compare_laps(lap, ref, corners, 3000)[1]
    assert d.corner == 2 and d.brake_m == pytest.approx(-12, abs=2) and d.loss_s > 0.05
def test_identical_laps_zero_delta():          # 모든 loss_s ≈ 0 (abs 0.005)
def test_min_speed_delta():                    # min_speed_delta_kmh={3: -5} → min_speed*3.6 ≈ -5 (abs 1)
def test_no_brake_corner_returns_none():       # 브레이크 없는 구간 → brake_m is None
def test_corner_across_sf_measured_unrolled(): # 출발선 코너(0.985→0.06), 진입 랩 brake_shift -12 → compare_occurrence의 brake_m ≈ -12 (abs 2), 한 바퀴 차이 아님
def test_corner_near_start_uses_lead_in():     # 시작 0.02인 코너: 창(start-150m)이 직전 랩으로 넘어감 → lead_in으로 측정, lead_in이 ()면 None
def test_close_corner_ignores_previous_brake():# 코너 사이가 짧은 합성 트랙에서 앞 코너만 brake_shift → 뒤 코너 brake_m ≈ 0, loss_s ≈ 0
def test_dirty_window_returns_none():          # 창 안에 off_track 프레임 → None (창 밖의 off_track은 영향 없음)
def test_corner_ending_at_line_measured():     # 끝이 1.0에 닿는 코너(end≈0.0) → next_head 첫 샘플로 측정(None 아님), next_head 없으면 None
def test_sf_window_time_independent_of_earlier_corner(): # 앞 코너 브레이크만 바뀐 세션들에서 출발선 코너 창 시간이 같음(abs 1e-5)
def test_unroll_uses_position_not_lap_counter(): # 랩 카운터가 출발선 통과보다 2프레임 늦거나 일찍 바뀌어도 결과 동일
```

합성 세션(`synthetic_session_frames`)은 세션 전체를 하나의 60Hz 시간축(`session_time = k·DT`)으로 샘플링한다. 랩마다 위치 0에서 샘플을 다시 시작하면 출발선을 넘는 창의 시간이 랩타임에 따라 ~13ms 흔들린다. 남는 차이(~5µs)는 60Hz 샘플 사이 선형 보간 오차다. `synthetic_lap` 단독 호출은 그대로 위치 0에서 시작한다.

- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: Commit** `feat: 코너별 레퍼런스 비교`

---

### Task 6: 코칭 메시지 선택과 `pitbuddy analyze`

**Files:** Create `src/pitbuddy/analysis/coach.py`, `tests/test_coach.py`, `tests/test_analyze_cli.py`; Modify `src/pitbuddy/cli.py`

**Interfaces:**
- Consumes: `Lap`, `CornerSpan`, `CornerDelta`, `compare_laps`, `Message`, `Priority`
- Produces:

```python
MAX_BRAKE_ADVICE_M = 10
class Coach:
    def __init__(self, corners: list[CornerSpan], track_length_m: float, max_per_lap: int = 2,
                 seed: Lap | None = None, splitter: LapSplitter | None = None) -> None
    def feed(self, frame: Frame) -> list[Message]   # 내부 LapSplitter(넘겨받거나 새로). 레퍼런스 갱신 포함
    def mark_spoken(self, message: Message) -> None  # 엔진이 재생을 시작할 때 호출. 강도·반복 억제는 말한 것만 셈
    def finish(self) -> list[Message]              # 스트림 끝: 끝나지 않은 늦은 코너는 잴 수 없음, 보류 후보를 낸다
    @property
    def reference(self) -> Lap | None
    evaluations: list[LapEvaluation]               # 끝난 랩마다 하나씩 추가(append-only)

@dataclass
class LapEvaluation:
    lap: Lap
    reference_number: int | None   # 이 랩이 끝났을 때의 레퍼런스 랩 번호
    deltas: list[CornerDelta]      # 출발선 코너 델타는 다음 랩에서 평가될 때 같은 객체에 붙는다
    messages: list[Message]
    lap_time: float | None = None  # 보간한 출발선 통과 시각으로 잰 랩타임(판정 전에는 None)
    promoted: bool = False         # 이 랩이 레퍼런스가 되었는지
```

인계(엔진): 엔진은 자기 LapSplitter에 프레임을 넣다가 첫 유효 랩이 나오면(그 랩을 끝낸 프레임 f는 이미 splitter에 들어가 있다) `Coach(..., seed=그 랩, splitter=그 splitter)`를 만들고 **f 다음 프레임부터** feed한다(f를 다시 넣지 않는다). seed의 랩타임은 seed 다음 랩이 끝날 때 그 랩의 첫 샘플로 계산한다.

랩타임(레퍼런스 판정, 만료 시각)은 `compare.crossing_lap_time(lap, next_head)` = 끝 통과 − 시작 통과. 각 통과 시각은 펼친 위치가 바퀴 경계를 넘는 두 샘플 사이에서 보간한다(lead_in 꼬리, next_head 머리). 마지막−첫 프레임은 샘플 위상에 따라 한 틱까지 흔들리므로 쓰지 않는다. 랩이 끝난 뒤 **출발선을 실제로 지난 샘플(펼친 위치, `compare.line_tracker`)이 올 때까지** 레퍼런스 판정·평가를 미룬다(랩 카운터가 일찍 바뀌면 랩을 끝낸 프레임이 출발선 전일 수 있음). 그래도 통과를 감싸지 못하거나 그 전에 다음 랩이 끝나거나 스트림이 끝나면(`finish`) 마지막−첫 프레임으로 대신한다. 레퍼런스 다음 랩(`ref_next`)은 번호만이 아니라 그 랩의 lead_in이 레퍼런스 랩의 프레임일 때만 인정한다(리셋으로 같은 번호가 다시 나와도 섞이지 않게).

코너 하나의 "발생"은 진입한 랩(entry lap)에 속한다. 평가 시점:
- **출발선을 넘지 않는 코너**: 그 랩이 끝날 때(LapSplitter가 Lap을 낼 때) 한꺼번에 평가하고 아래 정책 1~7을 적용한다.
- **출발선을 넘는 코너**(`end_pct < start_pct`, 끝이 출발선인 코너 포함)와 **끝이 0.99 이상인 코너**(랩의 마지막 샘플이 끝 전일 수 있음): 다음 랩에서 그 코너 끝을 지나는 프레임에서 `compare_occurrence` + next_head로 평가한다(끝이 0.99 이상인 코너는 보통 다음 랩 첫 프레임). 끝을 지났는지는 `pct >= end_pct`가 아니라 펼친 위치(`compare.corner_end_tracker`, measure_corner와 같은 펼치기)로 본다 — 새 랩 번호를 단 출발선 직전(0.999) 샘플은 지난 것이 아니다. 아래 "출발선 코너"는 이 둘을 함께 가리킨다. 끝을 지나기 전에 피트 프레임이 오면 그 창은 어차피 깨끗하지 않으므로 그 자리에서 정리한다(정차 동안 프레임을 쌓지 않음). 다음 랩이 끝날 때까지 끝을 못 지나면 그때 정리한다. samples = 진입 랩 프레임 + 다음 랩의 지금까지 프레임. 레퍼런스 발생 = 레퍼런스 랩에 진입한 발생(그 다음 랩 머리까지 저장해 둔다. 아직 없으면 평가하지 않음). 진입 랩이 유효(`valid`)하고 창이 깨끗해야 한다. 진입 랩이 새 레퍼런스가 된 경우는 후보가 아니다.
- **순위는 함께 매긴다**: 트랙에 출발선을 넘는 코너가 있으면 랩 N이 끝났을 때 일반 코너 후보를 바로 내지 않고 보류했다가, 랩 N에 진입한 출발선 코너를 평가하는 순간(평가할 수 없게 된 순간 포함) 함께 정책 3~7을 적용해 한꺼번에 낸다. 그 코너를 지나기 전에는 말할 구간도 없으므로 늦어지는 것은 없다. 출발선 코너 메시지의 `target_lap = 진입 랩 + 1`(다음 진입은 그 랩 끝에서 일어난다).
- 레퍼런스 랩 판정(가장 빠른 유효 랩)은 랩 단위 그대로다. 랩타임 차이가 1ms 미만이면 같은 것으로 보고 기존 레퍼런스를 유지한다.

정책 (순서대로):
1. 무효 랩 → `[]`. 레퍼런스 없음 → 이 랩이 레퍼런스가 되고 `[]`. 유효 랩이어도 창이 깨끗하지 않은 코너(`measure_corner`가 None)는 후보에서 뺀다.
2. 이 랩이 레퍼런스보다 1ms 넘게 빠르면 → 레퍼런스 교체, `[]` (칭찬 여부는 미정).
3. `loss_s >= 0.05`인 코너만 후보. 각 후보의 유형(값이 None인 항목의 검사는 건너뜀):
   `brake_m <= -5` → `coach.brake_early` / `brake_m >= 5` → `coach.brake_late` / `min_speed*3.6 <= -3` → `coach.min_speed_low` / `throttle_m >= 10` → `coach.throttle_late` / 그 외 → `coach.time_loss`.
   브레이크 유형은 거리 조언 `floor(min(|brake_m|, 10))`가 0이거나, 어느 한쪽의 브레이크 시작이 창 시작으로 잘렸으면(`CornerDelta.brake_clamped`: 창 시작에서 이미 brake ≥ 0.10) 쓰지 않고 다음 검사로 넘어간다.
4. 강도: 같은 (코너, 유형)을 직전 2개 유효 랩 중 1개 이상에서 **말했으면**(이번 포함 3개 중 2개 이상) `strong`, 아니면 `light`.
5. 반복 억제: 같은 (코너, 유형)을 직전 2개 유효 랩에서 연속으로 **말했다면**(`mark_spoken`) 이번엔 건너뛴다. 고르기만 하고 말하지 못한 메시지는 세지 않는다. 레퍼런스가 된 유효 랩도 "유효 랩"으로 센다(말한 것 없음). 무효 랩은 세지 않는다.
6. `loss_s` 큰 순으로 `max_per_lap`개.
7. params는 `TEMPLATE_PARAMS`를 따른다: `corner`, `loss_s`(원값, 반올림하지 않음 — 읽을 때 반올림하고 순위도 원값으로), `distance_m`(brake_early·brake_late: `floor(min(abs(brake_m), MAX_BRAKE_ADVICE_M))`, throttle: `round(throttle_m)`), `speed_kmh`(`round(abs(min_speed)*3.6)`, 한 번만). `priority=COACHING`, `corner_start_pct = span.start_pct`, `expires_at = created_at + 2.5 × 진입 랩 랩타임`(안전장치. 한 번 다음 랩으로 미룬 메시지도 그 진입 전까지 살아 있게). `target_lap` = 메시지를 내는 순간의 진행도(랩 + pct, 출발선 근처 랩 카운터 어긋남 보정)보다 그 코너 시작(`target + start_pct`)이 앞인 가장 가까운 랩. 보통 `진입 랩 + 1`이고, 시작이 0.0이거나 평가 시점에 이미 지난 코너는 `진입 랩 + 2`.

`throttle_m`은 최저속 지점 이후 0.90을 **아래에서 넘는** 교차만 센다. 유한한 0.90 미만 값을 본 뒤에만 교차를 기다린다. 정점부터 풀 스로틀이거나 정점 값이 유한하지 않고 그 뒤 계속 0.90 이상이면 None(풀 스로틀 코너에 "늦게 밟음" 신호를 내지 않음). 브레이크는 창 시작에서 이미 밟고 있으면 창 시작.

`pitbuddy analyze <file.npz|file.ibt> [--track-dir DIR] [--max-per-lap N]`: `Coach.evaluations`로 출력한다(레퍼런스가 된 랩은 `promoted`로 표시, seed 랩타임도 통과 보간). 플레이어가 없으므로 낸 메시지를 모두 `mark_spoken`한다(출력 머리에 표시). 파일 끝에서 `Coach.finish()`를 부른다. `telemetry.align.LapAligner`가 들어오면 프레임을 그것으로 정렬한 뒤 넣는다(T10). 랩마다 한 줄(번호, 랩타임, valid/사유)과 유효 랩의 코너별 델타 표, 그리고 그 랩에서 선택된 메시지의 template_id와 params를 출력. `.ibt` 지원은 T11 이후 활성화(그 전엔 "ibt 미지원" 오류 코드 2).

- [ ] **Step 1: 실패하는 테스트**

```python
def test_no_reference_no_messages():           # 첫 유효 랩 → [] 그리고 reference 설정
def test_single_mistake_is_light():            # ref, 그다음 brake_shift {2:-12} 한 번 → light, brake_early, distance_m == 10
def test_repeated_mistake_is_strong():         # 같은 실수 2랩 → 두 번째는 strong
def test_repeat_suppressed_on_third():         # 같은 실수 3랩 연속 → 세 번째 랩엔 그 메시지 없음
def test_max_two_per_lap():                    # 세 코너 모두 실수 → 2개, loss 큰 순
def test_brake_advice_capped():                # brake_shift {1:-30} → distance_m == 10
def test_invalid_lap_silent():                 # off_track 랩 → []
def test_sf_corner_advised_next_lap():         # corners=[(0.985,0.06,90), …] 세션, 3랩에서만 출발선 코너 brake_shift -12
                                               #  → 4랩 0.06을 지나는 프레임의 feed가 brake_early 메시지를 냄, target_lap == 4
def test_sf_corner_dirty_head_skipped():       # 위와 같되 4랩 머리(0.02)에서 off_track → 메시지 없음
def test_sf_corner_ranked_with_others():       # 진입 랩에 일반 코너 실수 2개 + 손실이 가장 큰 출발선 코너 실수 → 출발선 코너 포함 2개, 일반 코너 메시지는 4랩 0.06 이후에 나옴
def test_sf_corner_needs_valid_entry_lap():    # 진입 랩이 다른 곳에서 off_track(무효) → 출발선 코너 메시지 없음
def test_analyze_cli_runs(tmp_path, capsys):   # 합성 npz → 종료코드 0, 출력에 "coach.brake_early"
def test_analyze_only_out_lap(tmp_path):       # 랩 1개짜리 파일 → 종료코드 0, 메시지 없음
```

- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: Commit** `feat: 코칭 메시지 선택과 analyze 명령`

---

### Task 7: 숫자 읽기와 템플릿

**Files:** Create `src/pitbuddy/speech/{__init__,numbers,templates}.py`, `src/pitbuddy/data/templates/{ko,en}.yaml`, `tests/test_numbers.py`, `tests/test_templates.py`

**Interfaces:**
- Consumes: `Message`
- Produces:

```python
def read_number_ko(value: float, *, style: Literal["sino", "native"] = "sino", decimals: int = 0) -> list[str]
def read_number_en(value: float, *, decimals: int = 0) -> list[str]

class Templates:
    @classmethod
    def load(cls, lang: Literal["ko", "en"], path: Path | None = None) -> "Templates"
    def render(self, msg: Message, variant: Literal["full", "short"] = "full") -> list[Piece]
    def all_pieces(self) -> list[Piece]   # 음성 팩을 만들 때 필요한 모든 조각(문장 + 숫자 단어)

@dataclass(frozen=True)
class Piece:
    key: str    # 음성 파일 이름(확장자 제외). 문장: "tpl.<template_id>.<변형>.<자리표시자 순서>.<순번>", 숫자: "num.<단어>"
                # 예: "tpl.coach.brake_early.strong.corner-loss_s-distance_m.1". 순서가 바뀌면 이름도 바뀐다
    text: str   # TTS에 넣을 글자
```

읽기 규칙:
- 한국어 한자어: 영 일 이 삼 사 오 육 칠 팔 구 / 십 백 천, 십·백·천 앞의 "일" 생략(10→["십"], 115→["백","십","오"]). 소수: 정수부 + "점" + 소수 자릿수별 숫자, 끝의 0 제거(0.30→["영","점","삼"]). 0~9999만 지원, 넘으면 ValueError.
- 한국어 고유어(수 세기, 1~99): 한 두 세 네 다섯 여섯 일곱 여덟 아홉 / 열 스물 서른 마흔 쉰 예순 일흔 여든 아흔, 20은 "스무". 그 외 값은 한자어로 대체.
- 영어: "zero".."nine", "ten".."nineteen", "twenty".."ninety", "hundred", "thousand", 소수는 "point" + 자릿수별.
- 파라미터 이름 접미사로 소수 자릿수 결정: `_s` → 2, 그 외 → 0.

템플릿 YAML 형식 (자리표시자 `{name}` 또는 `{name:native}`):

```yaml
coach.brake_early:
  strong: "{corner}번 코너, 브레이크 너무 일러. {loss_s}초 잃었어. {distance_m}미터 더 들어가 봐."
  light: "{corner}번 코너, 브레이크 조금 일렀어. {distance_m}미터 늦춰 봐."
  short: "{corner}번, 브레이크 {distance_m}미터 늦게."
```

ko/en 모두 `TEMPLATE_PARAMS`의 5개 template_id에 대해 `strong`, `light`, `short`를 둔다. `strong`의 자리표시자 집합은 `TEMPLATE_PARAMS`와 같아야 하고, `light`·`short`는 부분집합이면 된다. `variant="full"`은 메시지의 strength(strong/light)를 쓴다. 문장 조각의 key는 템플릿 ID·변형·자리표시자 순서·조각 순번으로 정해진다. 문구만 다듬으면 등록한 음성이 유지되고, 자리표시자 순서를 바꾸면 이름이 달라져 옛 음성이 엉뚱한 자리에 붙지 않는다(기본 팩으로 대체).

- [ ] **Step 1: 실패하는 테스트**

```python
@pytest.mark.parametrize("v,exp", [(0.31, ["영","점","삼","일"]), (10, ["십"]), (115, ["백","십","오"]),
                                   (1.24, ["일","점","이","사"]), (0.30, ["영","점","삼"])])
def test_ko_sino(v, exp): assert read_number_ko(v, decimals=2) == exp
def test_ko_native(): assert read_number_ko(3, style="native") == ["세"]; assert read_number_ko(20, style="native") == ["스무"]
def test_en(): assert read_number_en(0.31, decimals=2) == ["zero","point","three","one"]
def test_render_ko_brake_early():
    m = Message("coach.brake_early", {"corner": 3, "loss_s": 0.31, "distance_m": 10}, Priority.COACHING, "strong", 0, 100)
    assert [p.text for p in Templates.load("ko").render(m)] == ["삼","번 코너, 브레이크 너무 일러.","영","점","삼","일","초 잃었어.","십","미터 더 들어가 봐."]
    assert Templates.load("ko").render(m)[1].key == "tpl.coach.brake_early.strong.corner-loss_s-distance_m.1"
def test_all_templates_have_all_variants():    # ko, en 각각 5개 id × 3개 변형, 자리표시자 ⊆/= TEMPLATE_PARAMS
```

- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: Commit** `feat: 한/영 숫자 읽기와 대사 템플릿`

---

### Task 8: 음성 팩

**Files:** Create `src/pitbuddy/speech/voicepack.py`, `tests/test_voicepack.py`; Modify `src/pitbuddy/cli.py`

**Interfaces:**
- Consumes: `Templates`
- Produces:

```python
SAMPLE_RATE = 24000   # 모든 조각은 mono 16-bit 24kHz WAV로 정규화
GAP_S = 0.05          # 조각 사이 무음

class VoicePack:   # 파일: <폴더>/<Piece.key>.wav
    def __init__(self, dirs: list[Path]) -> None   # 앞 폴더 우선(사용자 커스텀 → 기본)
    def assemble(self, pieces: list[Piece]) -> np.ndarray | None   # 하나라도 없으면 None + 경고 로그
    def duration(self, pieces: list[Piece]) -> float | None

class SystemTTS(Protocol):
    def synth(self, text: str, out: Path, lang: str) -> None
def system_tts() -> SystemTTS   # macOS: `say -v Yuna|Samantha -o x.aiff` 후 변환, Windows: PowerShell System.Speech
def build_voice_pack(templates: Templates, out_dir: Path, tts: SystemTTS) -> int  # 모든 조각 생성, 개수 반환
```

`pitbuddy voices build --lang ko --out DIR`: `Templates.all_pieces()` 전체를 생성. 사용자 커스텀은 같은 key 이름의 WAV를 다른 폴더에 넣고 그 폴더를 앞에 두면 된다(문장·숫자 모두 덮어쓰기 가능).

- [ ] **Step 1: 실패하는 테스트** (TTS는 가짜 구현: 글자 수 × 0.1초 길이의 무음 WAV를 쓰는 `FakeTTS`)

```python
def test_build_then_assemble(tmp_path):        # build 후 render 결과 assemble → 길이 = Σ조각 + GAP_S*(n-1)
def test_custom_dir_overrides(tmp_path):       # 같은 key가 앞 폴더에 있으면 그 파일 사용
def test_missing_clip_falls_back(tmp_path):    # 앞 폴더에 없으면 뒤 폴더 것
def test_missing_everywhere_returns_none(tmp_path, caplog):  # None, 경고 로그, 예외 없음
def test_all_keys_are_safe_filenames():        # all_pieces()의 key에 / \ : * ? " < > | 공백 없음
```

- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과. 실제 `say`/PowerShell 호출 테스트는 `@pytest.mark.skipif`로 해당 OS에서만.
- [ ] **Step 5: Commit** `feat: 음성 팩 생성과 조각 조립`

---

### Task 9: 발화 스케줄러

**Files:** Create `src/pitbuddy/speech/scheduler.py`, `tests/test_scheduler.py`

**Interfaces:**
- Consumes: `Message`, `Frame`, `SpeakZone`, `CornerSpan`, `pct_in_span`, `pct_distance` (T2 `geometry`), `Templates`, `Piece`(T7), `VoicePack`
- Produces:

```python
@dataclass(frozen=True)
class Utterance:
    message: Message
    pieces: list[Piece]                 # Piece는 T7
    variant: Literal["full", "short"]
    duration: float

class Scheduler:
    def __init__(self, zones: list[SpeakZone], corners: list[CornerSpan], templates: Templates,
                 pack: VoicePack, track_length_m: float, max_coaching_per_lap: int = 2) -> None
    def submit(self, msgs: list[Message]) -> None
    def tick(self, frame: Frame, busy: bool) -> Utterance | None   # 지금 말할 것 하나 또는 None
    @property
    def queued(self) -> list[Message]   # 아직 말하지 않은 메시지(말할 순서대로)
```

위치는 진행도 = 랩 번호 + `lap_dist_pct`로 이어 본다(2랩 0.95 = 2.95, 2랩 pct 1.0 = 2랩 끝 = 3.0). 원형 위치를 볼 때만 pct를 0..1로 접는다. 코너 메시지(`corner_start_pct` + `target_lap`)의 대상은 **`target_lap`에서 그 코너에 들어가는 순간**(진행도 `target_lap + corner_start_pct`)이다. 시작이 0.0 근처인 코너는 접근 직선이 직전 랩 끝에 있다.

**말할 구간** = zone에서 코너 구간을 뺀 나머지 중 길이가 있는 조각. 코너 안에 든 zone(트랙 파일 zone이 코너와 겹친 부분)은 말할 구간이 아니다. 구간은 매 랩 다시 나오므로 진입 앞의 구간은 앞으로 나올 **발생**을 센다(지금 있는 구간도 진입 전에 다시 나오면 센다). 같은 구간이 여러 번 들어 있으면 하나로 센다.

규칙:
1. `busy`(재생 중)면 None. 현재 위치가 말할 구간 안이 아니면 None.
2. 허용 시간 = 0.8 × (지금 구간의 끝까지 거리 m) / max(speed, 10 m/s) − 0.3초 (가속과 출력 지연 여유). 구간의 끝은 zone 끝 또는 다음 코너 시작이고, 코너 메시지는 대상 진입까지로도 제한한다. 코너 없이 한 바퀴 전체가 구간이면(`SpeakZone(0.0, 1.0)`) 어느 위치에서나 한 바퀴만큼 남는다. 구간 안인지는 0..1로 접은 pct로 반개구간 `[start, end)` 판정한다(진행도에서 빼고 나머지를 구하면 부동소수점 오차로 0이 1 가까이 될 수 있다).
3. 버림: `session_time > expires_at`, 대상 진입이 지남(남은 진행도 `target_lap + corner_start_pct − 진행도` ≤ 0), 조립 불가. `target_lap`만 있는 메시지는 `frame.lap > target_lap`이면 버린다.
4. 준비가 늦음: 대상 진입이 1랩 미만 앞인데 지금 말할 구간 밖이고 진입 전까지 시작하는 구간도 없으면, 다음 랩의 같은 코너 진입(`target_lap + 1`)으로 **한 번** 옮긴다(Coach가 랩 끝에 확정한 0.0 근처 코너 조언도 다음 접근에서 말할 수 있게). 옮긴 뒤 또 늦으면 버린다(debug 로그). `Message`는 바꾸지 않고 스케줄러가 메시지별로 기록한다.
5. 후보: 우선순위 → 생성 시각 → 넣은 순. 코너 메시지는 대상 진입이 1랩 미만 앞이고 **지금 구간이 그 진입 앞의 마지막 구간이거나 그 직전 구간**일 때만(지금 위치와 진입 사이에서 시작하는 구간 발생이 1개 이하). `corner_start_pct`가 없으면 어느 구간에서나(`target_lap`만 있으면 그 랩에서만).
6. full 길이 ≤ 허용 시간이면 full, 아니면 short 길이 ≤ 허용 시간이면 short. 둘 다 안 되면 그 메시지는 대기열에 두고 다음 후보를 본다. 단, 말할 자격이 있는 URGENT가 기다리는 동안에는 그보다 낮은 우선순위는 말하지 않는다.
7. COACHING 우선순위는 **재생하는 랩**(tick 시점의 `frame.lap`)마다 `max_coaching_per_lap`개까지만 말한다(엔진이 Coach와 같은 설정값을 넘긴다). 다음 랩으로 옮긴 조언과 새 조언이 겹쳐도 한 랩에 상한을 넘지 않는다. 상한에 닿은 코칭은 기다리고, 지남·만료 규칙대로 버려질 수 있다. 다른 우선순위는 세지 않는다.
8. full·short 모두 조립 불가(렌더 실패 또는 `duration` None) 메시지는 경고 로그를 남기고 대기열에서 제거. 한쪽만 되면 그쪽만 쓴다.

- [ ] **Step 1: 실패하는 테스트** (FakeTTS로 만든 팩, zone `[(0.92, 0.15), (0.35, 0.45)]`, 코너 `[(0.20, 0.33), (0.50, 0.90)]`, 트랙 5000m)

```python
def test_silent_outside_zone():                # pct 0.25 → None, 대기열 유지
def test_speaks_in_zone_before_corner():       # corner_start 0.50, target_lap=2, lap 2·pct 0.36 → Utterance(full)
def test_speaks_in_second_last_zone_too():     # corner_start 0.50, target_lap=2, lap 2·pct 0.05(코너 앞 두 번째 zone) → Utterance
def test_third_last_zone_waits():              # 코너 앞 세 번째 zone → None, 두 번째 zone에서 말함
def test_entry_more_than_one_lap_ahead_waits(): # corner_start 0.50, target_lap=2, lap 1·pct 0.40(1.10랩 앞) → None, 대기열 유지
def test_zone_wrapping_sf():                   # corner_start 0.20, target_lap=2, lap 2·pct 0.05 → Utterance
def test_zone_wrapping_sf_before_line():       # corner_start 0.20, target_lap=2, lap 1·pct 0.95 → Utterance
def test_corner_near_start_line_spoken_on_previous_lap():  # corner_start 0.02, target_lap=3 → lap 2·pct 0.95에서 말함
def test_corner_near_start_line_not_spoken_on_target_lap(): # 같은 메시지, lap 3·pct 0.36 → 진입이 지나 버려짐
def test_dropped_after_target_corner_passed(): # target_lap=2, lap 2·pct 0.25(코너 0.20 지남) → 버려짐, 이후 lap 3에서도 안 나옴
def test_too_close_retargets_to_next_lap():    # lap 2·pct 0.46(0.50 진입 앞에 구간 없음) → 3랩 진입으로 옮겨 3랩에 말함
def test_too_close_twice_drops():              # 옮긴 뒤 lap 3·pct 0.46에서 또 늦음 → 버림, debug 로그
def test_lap_end_advice_for_corner_after_line_is_retargeted(): # 0.02 코너·target 3을 lap 3·pct 0.001에 넣음 → lap 3·pct 0.95에서 말함
def test_wrapping_zone_counted_again_before_target(): # zone (0.90,0.15)·(0.45,0.60), lap 2·pct 0.05, 진입 0.985 → 세 번째 구간이라 None
def test_pct_one_is_end_of_lap():              # lap 2·pct 1.0: 2랩 0.20 진입은 지남, 3랩 0.20 진입은 말함
def test_zone_inside_corner_is_not_an_approach_window(): # 코너 안 zone은 세지 않음
def test_full_lap_zone_has_a_lap_of_room():    # SpeakZone(0.0, 1.0), pct 0.0 → full
def test_full_lap_zone_room_near_line():       # SpeakZone(0.0, 1.0), pct 0.995 → full
def test_window_start_membership_is_exact():   # lap 2·pct 0.01, 구간 0.01~0.09, 코너 0.10 → 말함(옮기지 않음)
def test_duplicate_zones_counted_once():       # 같은 zone 두 번 → 한 번만 셈
def test_coaching_cap_counts_played_lap():     # 옮긴 조언 + 새 조언 2개 → 그 랩에 2개만, 긴급은 상한 밖
def test_margin_blocks_tight_fit():            # 남은 거리 50m·30m/s(1.03초) < short 1.65초 → None, 대기열 유지
def test_short_variant_when_full_too_long():   # 남은 거리 100m·30m/s(2.37초): full 4.4초 > 2.37 ≥ short → pieces == short 렌더
def test_corner_inside_zone_limits_time():     # zone을 파고드는 코너 0.40까지 200m(2.9초) → short
def test_inside_corner_overlapping_zone_is_silent(): # 그 코너 안(0.41) → None
def test_expired_dropped():                    # session_time > expires_at → None, 이후에도 안 나옴
def test_busy_blocks():                        # busy=True → None
def test_priority_then_creation_order():       # URGENT → 생성 순
def test_shorter_lower_priority_message_fills_gap(): # 긴 메시지가 안 들어가면 들어가는 다음 후보
def test_waiting_urgent_blocks_lower_priority(): # 자격 있는 URGENT가 안 들어가면 낮은 우선순위도 말하지 않음
def test_unassemblable_dropped():              # 조각 없음 → 경고, 대기열에서 제거
```

- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: Commit** `feat: 직선 구간 발화 스케줄러`

---

### Task 10: 엔진, 플레이어, `pitbuddy replay`, 수용 테스트

**Files:** Create `src/pitbuddy/engine.py`, `src/pitbuddy/speech/player.py`, `tests/test_engine.py`; Modify `src/pitbuddy/cli.py`

**Interfaces:**
- Consumes: T2~T9 전부
- Produces:

```python
class Player(Protocol):
    # audio: mono int16, VoicePack.SAMPLE_RATE(24kHz). 시각은 모두 session_time(초).
    def play(self, audio: np.ndarray, utt: Utterance, at: float) -> None
    def busy(self, now: float) -> bool     # 실제 장치는 출력 상태를 따른다
    def stop(self, now: float) -> None     # 즉시 멈춤
    def close(self, now: float) -> None    # 소스 종료 시 재생 중단·기록 확정
class SoundDevicePlayer:   # sounddevice 비동기 재생. 페이싱은 time.monotonic 절대 마감 기준
class SilentPlayer:        # 소리 없이 시간만 흉내(--fast·테스트). busy는 at+duration 기준, stop이면 그 시각에 끝

# 발화 기록은 정렬된 프레임을 모두 보는 엔진이 만든다(Player는 위치를 모른다).

@dataclass(frozen=True)
class SpokenRecord:
    template_id: str; params: Mapping[str, int | float]; priority: Priority
    evaluated_lap: int | None; target_lap: int | None   # Message.target_lap(재지정 반영 전)
    start_time: float; end_time: float                   # session_time. 강제 중단이면 중단 시각
    start_progress: float; end_progress: float           # 펼친 진행도(lap + pct). 끝은 인접 프레임 사이 보간
    start_lap: int                                        # 재생이 시작된 랩
    forced_stop: bool

class Engine:
    def __init__(self, source: TelemetrySource, *, lang: str, pack_dirs: list[Path],
                 track_dirs: list[Path], player: Player, max_per_lap: int = 2,
                 pace: bool = False) -> None    # pace=True면 time.monotonic 절대 마감으로 session_time에 맞춤
    def run(self) -> None
    @property
    def coach(self) -> Coach | None
    @property
    def records(self) -> list[SpokenRecord]   # 재생 시작 시 열고, 끝·중단 프레임에서 진행도를 보간해 닫는다
```

엔진 흐름 (순서 고정):
1. `session = source.session`을 읽는다(첫 프레임 전에 준비됨). 트랙 파일을 찾는다(`pitbuddy.track.find_track_file`). 음성 팩 폴더가 하나도 없거나 비어 있으면 **시작 오류**(무음 세션과 구분). `--voices` 생략 시 기본 탐색 경로는 `voices/<lang>`.
2. 모든 프레임은 먼저 `LapAligner(track_length_m=session.track_length_m).align`(`pitbuddy.telemetry.align`)을 거친다(트랙 길이는 필수로 넘긴다 — 출발선 근처 견인 판정에 쓴다). `analyze`도 같다. 이후 모든 단계는 보정된 lap을 쓴다.
3. 트랙 파일이 없으면 엔진의 `LapSplitter`로 **첫 유효 랩**을 찾는다. 그 랩을 반환한 `feed` 호출에서 splitter는 이미 새 랩 첫 프레임을 저장했으므로, **그 splitter 객체와 첫 유효 랩을 그대로** `Coach(..., seed=, splitter=)`에 넘기고 그 프레임을 Coach에 다시 넣지 않는다. 코너·zone은 그 랩에서 `segment_corners`·`derive_speak_zones`(`session.track_length_m`)로 정해 세션 끝까지 고정. 프레임을 처음부터 쌓지 않는다.
4. 프레임마다 먼저: 재생 중이고 차가 코너 구간에 들어갔으면 **분석보다 먼저** `Player.stop`(마지막 안전장치, `forced_stop=True` 기록). 그다음 `Coach.feed` → `Scheduler.submit`. 그리고 **모든 프레임에서** `Scheduler.tick(frame, busy=player.busy(t) or 현재 위치가 코너 구간)`을 부른다(큐 갱신·폐기·재지정은 코너 안에서도 일어나고, 재생 시작만 막힌다). Utterance가 나오면 `VoicePack.assemble`(세션 시작 때 모든 조각을 미리 적재) → `Player.play` → `Coach.mark_spoken(message)`(T6에서 정의. 고른 조언 중 실제로 재생된 것만 반복 억제에 센다).
5. 소스가 끝나면 `Coach.finish`(평가 기록 마무리, 낸 메시지는 버림)와 `Player.close` 후 세션 상태(대기열 등)를 버린다. `coach`·`records`는 결과로 남긴다. 재생 도중 소스가 끝나면 그 기록은 마지막 프레임에서 닫고 `forced_stop=False`(코너 중단이 아님).

구현 메모(T10에서 정함):
- 시작 오류는 `EngineStartError`: 음성 팩 폴더들에 그 언어의 조각이 하나도 없음(없는 폴더·빈 폴더 포함), 이 세션의 트랙 파일이 잘못됨. 일부 조각만 없으면 경고 한 번(그 조각이 든 대사만 건너뜀, Review Focus 5). 조각은 `VoicePack.preload`로 시작 때 모두 읽는다.
- 첫 유효 랩(seed)은 출발선을 정상적으로 지나 끝난 랩만 인정한다(`coach.SeedPicker`: 끝낸 프레임의 랩 번호가 `lap.number + 1`이고 `compare.crossing_state`가 "normal" — 리셋·견인으로 끊긴 랩과 그 순간이동으로 시작한 랩 제외). 위치가 NaN이거나 카운터가 일찍 바뀌어 아직 판단할 수 없으면("pending") 유효한 위치 두 개가 끝 통과를 감쌀 때까지 기다린다. `analyze`도 같다.
- 플레이어의 재생 상태(`busy`)는 틱마다 한 번만 읽고 그 틱 안에서 그 값을 쓴다. `SoundDevicePlayer`는 재생 중 여부와 스트림 소유를 따로 두어, 재생이 저절로 끝난 뒤에도 `close`가 스트림을 닫는다.
- `replay`의 음성 팩 폴더 = `--voices`로 준 폴더(앞이 우선) + 기본 `voices/<lang>`(있으면). 조각 몇 개만 덮어쓴 폴더를 줘도 나머지는 기본 팩에서 찾는다.
- 빠진 조각은 시작 때(preload) 한 번 요약 경고하고, 재생 중에는 그 변형을 조용히 건너뛴다(같은 경고를 되풀이하지 않음). 템플릿 렌더 실패는 계속 경고한다.
- `SoundDevicePlayer.stop`·`close`는 남은 버퍼를 버린다(stream.abort; `sounddevice.stop()`은 버퍼를 다 재생한 뒤 멈추므로 쓰지 않는다). 장치 오류(PortAudio, 라이브러리 없음, 기본 출력 장치 없음)는 `AudioDeviceError`로 바꾸고 `replay`는 종료 코드 1과 `--fast` 안내.
- `run`을 다시 부르면 이전 결과(`coach`·`records`)와 세션 상태를 버리고 새로 시작한다. 빈 스트림이어도 `Player.close`를 부른다(시각 0.0). 세션이 끝나면 분석 모듈 캐시(`compare.clear_cache`, `corners.clear_cache`)를 비워 끝난 랩을 붙잡지 않는다.
- 위치가 NaN인 프레임은 재생을 시작하지 않는다(`busy`에 포함). 코너 안 판정·강제 중단은 엔진이 쓰는 코너(트랙 파일 또는 seed에서 자동 분할) 기준.
- 자연 종료 기록: 플레이어가 busy가 아니게 된 첫 프레임에서 닫는다. 끝 시각 = min(시작 + 길이, 그 프레임 시각), 끝 진행도는 직전 프레임과 그 프레임 사이 보간. 강제 중단은 그 프레임의 시각·진행도 그대로.
- 출발선 통과가 정상이 아닌 랩(통과를 감싼 두 샘플 사이에서 랩 카운터가 0·+1이 아니거나 한 틱 이동이 150m/s보다 빠름: 리셋·견인, 또는 통과를 기다리는 중 피트 진입·스트림 끝)은 마지막−첫 프레임을 랩타임으로 기록하되 레퍼런스 후보가 아니다(`crossing_lap_time(..., track_length_m)`가 None). 레퍼런스가 된 랩도 보고용으로 늦게 끝나는 코너 델타를 예전 레퍼런스와 비교해 붙인다(메시지 없음). seed 다음 랩이 끝나기 전에 스트림이 끝나면 `finish`에서 지금까지의 다음 랩 샘플로 seed 랩타임을 보간한다.

성능: 60Hz 틱 예산(≈16.7ms) 안에서 동작해야 한다. 음성 조각은 세션 준비 단계에서 모두 적재·검증한다. 엔진을 통한 프레임 처리 시간(재생·페이싱 끔)을 재서 가장 긴 랩 경계·출발선 코너 평가 틱을 확인하고(긴 합성 랩), 예산을 넘으면 비교용 펼친 위치를 재사용하도록 compare를 최적화하거나 분석을 별도 스레드로 옮긴다(결과 메시지는 최신 위치로 다시 자격 판정). T10에서는 compare 최적화(`compare.Unrolled`: 랩을 한 번 펼쳐 모든 코너가 재사용, 프레임 묶음별 배열 재사용, 이분 탐색)로 처리했다. 시간 예산 테스트는 기기 속도에 따라 흔들리므로 `perf` 마커로 기본 실행·CI에서 빼고 `uv run pytest -m perf -s`로 돌린다. 예산(GC 시간 제외)은 실제 크기 트랙(5km·코너 20개, 7km·코너 25개)에서만 검사하고, 8분·코너 70개 랩과 GC 정지는 보고만 한다(1단계에서 받아들임. 분석 별도 스레드는 T12 후속).

`pitbuddy replay FILE [--lang ko] [--voices DIR]... [--track-dir DIR] [--max-per-lap N] [--fast]`: 기본은 실시간 속도로 소리 재생(SoundDevicePlayer, pace). `--fast`는 sleep 없이 SilentPlayer로 돌린다. 두 경우 모두 끝에 발화 기록 표를 출력. 음성 팩은 `--voices` 폴더들 다음에 `voices/<lang>`(있으면). 팩이 없으면 종료 코드 1과 안내(무음 세션은 0). `--track-dir`·`--max-per-lap`은 `analyze`와 같다.

- [ ] **Step 1: 실패하는 수용 테스트** (합성 세션: 기준 랩 2개 → 코너별로 **서로 다른 손실**을 넣은 랩들 → 마지막에 평가를 닫고 재생까지 관찰할 정상 후속 랩 2개. 기대값은 합성 생성 조건에서 독립적으로 정한다)

```python
def test_speech_actually_happens():        # 발화 ≥ 1 (무음이면 아래 검사가 모두 의미 없음)
def test_never_speaks_inside_corner():     # 모든 기록의 [start_progress, end_progress]가 펼친 코너 구간과 겹치지 않음
def test_at_most_two_coaching_per_lap():   # start_lap별 COACHING 수 ≤ 2. 재지정된 조언과 새 조언이 같은 랩에서 경쟁하는 세션 포함
def test_cap_setting_one():                # max_per_lap=1 → start_lap별 ≤ 1
def test_no_forced_stops_on_synthetic():   # 정상 합성에서 forced_stop 0회
def test_forced_stop_path():               # 직선 끝에서 급가속하는 합성(또는 프레임 누락) → 처음 관측된 코너 안 프레임에서 stop, forced_stop=True, 끝 진행도는 실제 중단 위치(보정하지 않음)
def test_speaks_about_worst_corner():      # 코너 2(-15m)·코너 3(-6m) 실수 랩 다음 랩의 첫 코칭 params.corner == 2
def test_sf_corner_session_acceptance():   # 출발선 코너가 있는 합성 세션에서도 위 조건 성립
def test_counter_skew_session():           # 랩 카운터를 ±2프레임 어긋나게 한 세션 → 발화 기록이 어긋나지 않은 세션과 같음
def test_first_valid_lap_becomes_reference(): # 트랙 파일 없는 세션: Coach.reference.number == 첫 유효 랩 번호(2), 이후 더 빠른 랩이 없으면
def test_no_new_playback_inside_corner():  # 메모리에서 코너와 겹치는 zone을 주입(파일 로더는 이를 거부하므로) → 코너 안에서 시작된 발화 0
def test_missing_voice_pack_is_error():    # 팩 폴더가 없으면 시작 오류
def test_tick_budget():                    # @pytest.mark.perf(기본 제외). 긴 합성 랩(8분)에서 엔진 프레임 처리의 최장 틱(랩 경계 포함) 측정·보고(예산 초과 시 실패)
def test_replay_fast_cli(tmp_path, capsys):  # 종료코드 0, 출력에 발화 표
def test_selected_but_unplayed_not_suppressed(): # 스케줄러가 재생하지 못한 조언은 다음 랩 반복 억제에 세지 않음
```

- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: 사람 확인(Mac)** — `uv run pitbuddy voices build --lang ko --out voices/ko` 후 합성 npz를 `uv run pitbuddy replay` 로 들어 본다. (리드가 실행해 녹음 대신 발화 표와 함께 사용자에게 보고)
- [ ] **Step 6: Commit** `feat: 엔진과 replay 명령`

---

### Task 11: 실제 데이터 — `.ibt` 읽기, fixture, 첫 트랙 파일 ⏸ 사용자 `.ibt` 필요

**선행 조건:** 사용자가 한 트랙에서 같은 차로 유효 랩 10개 이상을 기록한 `.ibt`를 준다(일부러 브레이크를 들쭉날쭉하게 밟은 랩 몇 개 포함).

**Files:** Create `src/pitbuddy/telemetry/ibt.py`, `src/pitbuddy/data/tracks/<track_id>-<slug>.yaml`, `fixtures/<slug>.npz`, `tests/test_ibt.py`, `tests/test_real_fixture.py`; Modify `cli.py`

**Interfaces:**
- Produces: `class IbtSource(TelemetrySource)` with `__init__(self, path: Path)`; `pitbuddy fixture cut FILE.ibt --laps A-B -o OUT.npz`.

- [ ] **Step 1: 확인** — pyirsdk `IBT`로 파일을 열어 (a) 세션 YAML 접근 방법, (b) Frame 필드에 대응하는 변수 존재 여부, (c) `CarIdx*` 변수 존재 여부를 확인하고 PR 본문에 결과를 적는다(설계 문서 미정 사항 해소). IBT가 세션 YAML을 주지 않으면 헤더의 session info offset/len으로 읽는다(파서 전체를 새로 만들지 않는다).
- [ ] **Step 2: 구현** — `IbtSource`. SessionInfo는 `WeekendInfo.TrackID/TrackName/TrackConfigName/TrackLength`("4.91 km" 파싱), `DriverInfo.Drivers[DriverCarIdx].CarScreenName`. `fixture cut`은 이 5개 값만 남기고 이름·ID 등 나머지 세션 정보는 버린다.
- [ ] **Step 3: 테스트** — `test_ibt.py`는 환경 변수 `PITBUDDY_IBT`가 있을 때만 실행(파일 열기, 프레임 수 > 0). `test_real_fixture.py`는 커밋된 npz로: 유효 랩 수 ≥ 5, `analyze`가 예외 없이 끝남, 같은 파일 두 번 분석 결과 동일(회귀 스냅샷은 `tests/snapshots/<slug>.json`).
- [ ] **Step 4: 트랙 파일** — 사용자가 측정한 공식 코너 번호와 zone으로 작성. 사용자 측정 전에는 자동 분할 결과를 초안으로 만들어 사용자에게 공식 번호 대응을 확인받는다.
- [ ] **Step 5:** fixture 크기 5MB 이하 확인 → **Commit** `feat: ibt 읽기와 첫 실제 fixture·트랙 파일`

---

### Task 12: 실시간 소스와 `pitbuddy run` (Windows) — 1단계 마지막

**Files:** Create `src/pitbuddy/telemetry/live.py`, `tests/test_live.py`; Modify `cli.py`

**Interfaces:**
- Produces: `class LiveSource(TelemetrySource)` with `__init__(self, *, poll_hz: int = 60, wait_timeout_s: float | None = None)`, `realtime=True`. `pitbuddy run [--lang ko] [--voices DIR]...`.

- [ ] **Step 1: 구현** — pyirsdk `IRSDK.startup()` 대기 → 매 틱 `freeze_var_buffer_latest()`로 Frame 생성 → 연결이 끊기면 `frames()` 종료. `run`은 `Engine(LiveSource(), player=SoundDevicePlayer(), pace=False)`.
- [ ] **Step 2: 테스트** — Frame 변환 함수를 dict 입력으로 단위 테스트(모든 OS). 실제 연결 테스트는 `sys.platform == "win32"`이고 `PITBUDDY_LIVE=1`일 때만.
- [ ] **Step 3: Windows 실행 방법** — Windows에서 저장소를 Git으로 받아 `uv sync` 후 `uv run pitbuddy run`. 원격 접속 방식은 이 작업 직전에 사용자와 정한다.
- [ ] **Step 4: 사람 확인(실주행)** — 사용자 체크리스트: 코너 안에서 말하지 않는가 / 랩당 2마디 이하인가 / 지적한 코너가 체감과 맞는가 / 소리 지연이 거슬리지 않는가 / Crew Chief와 동시에 켰을 때 문제. 결과를 이슈에 기록.
- [ ] **Step 5: Commit** `feat: 실시간 소스와 run 명령`

---

## 1단계 범위 밖 (하지 않음)

정보 전달(연료·간격 등), 스포터 겹침 방지(필요한 다른 차·세션 상태 입력은 2단계 시작 때 "레이스 스냅샷"으로 추가 설계, `.npz`는 열 추가만으로 호환), 용어집(발음 사전), `record`, 설정 파일·GUI, 단위 전환(mph·ft), 엔지니어 톤, 칭찬 메시지, 정식 음성 프리셋, LLM. 모두 `docs/design.md` 로드맵 2단계 이후.
