"""코칭 메시지 선택: 레퍼런스 랩과 코너별로 비교해 랩당 최대 몇 개의 메시지를 고른다.

코너 하나의 "발생"은 진입한 랩(entry lap)에 속한다.
- 일반 코너는 그 랩이 끝날 때(LapSplitter가 Lap을 낼 때) 평가한다.
- 늦게 끝나는 코너(출발선을 넘는 코너, 끝이 0.99 이상인 코너)는 다음 랩에서 코너 끝을 지나는
  프레임에서 평가한다(samples = 진입 랩 + 다음 랩의 지금까지 프레임). 끝을 지났는지는 펼친 위치로
  본다. 레퍼런스 발생은 레퍼런스 랩 + 그 다음(이어진) 랩으로 잰다. 그 랩이 없으면 평가하지 않는다.
- 늦게 끝나는 코너가 있으면 일반 코너 후보를 보류했다가, 늦게 끝나는 코너를 모두 평가한 순간
  (평가할 수 없게 된 순간 포함) 함께 순위를 매겨 한꺼번에 낸다.

랩타임(레퍼런스 판정·만료 시각)은 보간한 출발선 통과 시각의 차(compare.crossing_lap_time)다.
강도·반복 억제는 실제로 말한 메시지(mark_spoken)로 센다.
"""

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pitbuddy.analysis.compare import (
    CornerDelta,
    PositionTracker,
    Unrolled,
    compare_occurrence,
    corner_end_tracker,
    crossing_lap_time,
    crossing_state,
    lap_samples,
    line_tracker,
    occurrence_unrolled,
    previous_end_pct,
)
from pitbuddy.analysis.laps import PIT_SURFACES, Lap, LapSplitter
from pitbuddy.geometry import CornerSpan
from pitbuddy.messages import Message, Priority
from pitbuddy.telemetry.frame import Frame

MAX_BRAKE_ADVICE_M = 10
MIN_LOSS_S = 0.05
BRAKE_EARLY_M = -5.0
BRAKE_LATE_M = 5.0
MIN_SPEED_LOW_KMH = -3.0
THROTTLE_LATE_M = 10.0
LATE_END_PCT = 0.99  # 끝이 이 이상이면 다음 랩 첫 샘플까지 있어야 잴 수 있다
EXPIRY_LAPS = 2.5  # expires_at = created_at + 2.5 × 진입 랩 랩타임 (한 번 미룬 메시지도 살아 있게)
REFERENCE_TIE_S = 1e-3  # 이보다 작은 차이는 같은 랩타임으로 보고 레퍼런스를 유지
STRONG_COUNT = 2  # 최근 유효 랩 3개(이번 포함) 중 이만큼 이상이면 strong
HISTORY_LAPS = 2  # 이번 랩 앞의 유효 랩 몇 개를 보나
_RECORDS_KEPT = 6  # mark_spoken이 늦게 와도 찾을 수 있게 보관하는 랩 기록 수

_Key = tuple[int, str]  # (코너 번호, 템플릿 ID)


@dataclass
class LapEvaluation:
    """끝난 랩 하나의 평가. 출발선 코너 델타와 메시지는 다음 랩에서 붙을 수 있다(같은 객체)."""

    lap: Lap
    reference_number: int | None  # 비교한 레퍼런스 랩 번호(이 랩이 끝났을 때의 레퍼런스)
    deltas: list[CornerDelta]
    messages: list[Message]
    lap_time: float | None = None  # 보간한 출발선 통과 시각으로 잰 랩타임(판정 전에는 None)
    promoted: bool = False  # 이 랩이 레퍼런스가 되었는지


class SeedPicker:
    """트랙 파일이 없을 때 첫 유효 랩(seed)을 고른다(엔진·analyze 공용).

    자기 LapSplitter에 프레임을 넣다가, 유효하고 랩 번호가 +1로 넘어간 랩이 나오면 후보로 두고 다음
    프레임들로 출발선을 정상적으로 지났는지(compare.crossing_state) 본다. 위치가 NaN이거나 카운터가
    일찍 바뀌어 아직 판단할 수 없으면 기다린다. 정상이면 feed가 그 랩을 돌려준다. 그때까지의
    프레임은 모두 splitter에 들어가 있으므로 Coach(seed=, splitter=self.splitter)에는 다음
    프레임부터 넣는다.
    """

    def __init__(self, track_length_m: float) -> None:
        self.splitter = LapSplitter()
        self.rejected: list[Lap] = []  # seed가 되지 못하고 끝난 랩(append-only, analyze 보고용)
        self._length = track_length_m
        self._candidate: Lap | None = None
        self._head: list[Frame] = []

    def feed(self, frame: Frame) -> Lap | None:
        lap = self.splitter.feed(frame)
        if lap is not None:
            if self._candidate is not None:  # 판단하기 전에 다음 랩이 끝났다
                self.rejected.append(self._candidate)
            self._candidate, self._head = None, []
            if lap.valid and frame.lap == lap.number + 1:
                self._candidate = lap
            else:
                self.rejected.append(lap)
        candidate = self._candidate
        if candidate is None:
            return None
        self._head.append(frame)
        state = crossing_state(candidate, self._head, self._length)
        if state == "pending":
            return None
        self._candidate, self._head = None, []
        if state == "normal":
            return candidate
        self.rejected.append(candidate)  # 리셋·견인으로 끊긴 랩
        return None


def _is_pit(frame: Frame) -> bool:
    return frame.on_pit_road or frame.track_surface in PIT_SURFACES


def _is_late(span: CornerSpan) -> bool:
    return span.end_pct <= span.start_pct or span.end_pct >= LATE_END_PCT


def _brake_distance(d: CornerDelta) -> int | None:
    """브레이크 거리 조언(m): floor(min(|차이|, 10)). 쓸 수 없으면(창 시작에서 잘림, 0m) None."""
    if d.brake_m is None or d.brake_clamped:
        return None
    distance = math.floor(min(abs(d.brake_m), MAX_BRAKE_ADVICE_M))
    return distance if distance > 0 else None


def _template(d: CornerDelta) -> str:
    """유형. 값이 없거나(None) 쓸 수 없는 항목의 검사는 건너뛴다."""
    distance = _brake_distance(d)
    if distance is not None and d.brake_m is not None and d.brake_m <= BRAKE_EARLY_M:
        return "coach.brake_early"
    if distance is not None and d.brake_m is not None and d.brake_m >= BRAKE_LATE_M:
        return "coach.brake_late"
    if d.min_speed * 3.6 <= MIN_SPEED_LOW_KMH:
        return "coach.min_speed_low"
    if d.throttle_m is not None and d.throttle_m >= THROTTLE_LATE_M:
        return "coach.throttle_late"
    return "coach.time_loss"


def _params(template_id: str, d: CornerDelta) -> dict[str, int | float]:
    # loss_s는 원값(읽는 쪽이 반올림한다). 정수 파라미터는 여기서 한 번만 정한다.
    params: dict[str, int | float] = {"corner": d.corner, "loss_s": d.loss_s}
    if template_id in ("coach.brake_early", "coach.brake_late"):
        distance = _brake_distance(d)
        assert distance is not None
        params["distance_m"] = distance
    elif template_id == "coach.throttle_late" and d.throttle_m is not None:
        params["distance_m"] = round(d.throttle_m)
    elif template_id == "coach.min_speed_low":
        params["speed_kmh"] = round(abs(d.min_speed) * 3.6)
    return params


@dataclass
class _LapRecord:
    """유효 랩 하나에서 낸 메시지와 그중 실제로 말한 (코너, 유형)."""

    emitted: list[Message] = field(default_factory=list[Message])
    said: set[_Key] = field(default_factory=set[_Key])


@dataclass
class _Pending:
    """늦게 끝나는 코너의 평가를 기다리는 유효 랩."""

    evaluation: LapEvaluation
    ref: Lap
    ref_next: Lap | None
    late: list[tuple[CornerSpan, float]]  # (코너, 펼친 끝 위치)
    tracker: PositionTracker | None
    report_only: bool = False  # 레퍼런스가 된 랩: 보고용 델타만 재고 메시지는 내지 않는다


@dataclass
class _Awaiting:
    """끝났지만 출발선을 실제로 지난 샘플이 아직 오지 않아 랩타임을 모르는 유효 랩."""

    evaluation: LapEvaluation
    tracker: PositionTracker | None
    line: float  # 펼친 출발선 위치
    unrolled: Unrolled  # 이 랩의 lead_in + frames를 펼친 것(모든 코너 평가가 함께 씀)


class Coach:
    def __init__(
        self,
        corners: list[CornerSpan],
        track_length_m: float,
        max_per_lap: int = 2,
        seed: Lap | None = None,
        splitter: LapSplitter | None = None,
    ) -> None:
        """corners로 코칭한다. 프레임은 feed로 넣고, 스트림이 끝나면 finish를 부른다.

        인계(엔진): 엔진은 자기 LapSplitter에 프레임을 넣다가 첫 유효 랩이 나오면 (그 랩을 끝낸
        프레임 f는 이미 splitter에 들어가 있다) Coach(..., seed=그 랩, splitter=그 splitter)를
        만들고 **f 다음 프레임부터** feed한다(f를 다시 넣지 않는다). seed는 레퍼런스가 되고,
        seed의 랩타임(출발선 통과 보간)은 seed 다음 랩이 끝날 때 그 랩의 샘플로 계산한다.
        """
        self._corners = list(corners)
        self._by_number = {c.number: c for c in self._corners}
        self._prev_end = {c.number: previous_end_pct(c, self._corners) for c in self._corners}
        self._length = track_length_m
        self._max_per_lap = max_per_lap
        self._splitter = splitter if splitter is not None else LapSplitter()
        self._reference = seed
        # 레퍼런스 랩을 펼쳐 둔 것(랩마다 다시 펼치지 않게). seed는 여기서 미리 펼친다.
        self._ref_unrolled = lap_samples(seed, track_length_m) if seed is not None else None
        self._ref_unrolled_lap = seed
        self._ref_late: dict[int, Unrolled] = {}  # 늦게 끝나는 코너의 레퍼런스 발생(코너 번호별)
        self._ref_time: float | None = None  # 레퍼런스 랩타임(출발선 통과 보간)
        self._ref_next: Lap | None = None  # 레퍼런스 바로 다음(이어진) 랩
        self._awaiting: _Awaiting | None = None
        self._pending: _Pending | None = None
        self._head: list[Frame] = []  # 지금 랩의 프레임(판정·평가를 기다리는 동안만)
        self._records: deque[_LapRecord] = deque(maxlen=_RECORDS_KEPT)  # 유효 랩만
        self.evaluations: list[LapEvaluation] = []
        # 진행도 = frame.lap + _turn + pct (target_lap 계산용). 랩 카운터 어긋남을 보정한다.
        self._progress_lap: int | None = None
        self._turn = 0
        self._last_pct: float | None = None
        self._last: tuple[Frame, float] | None = None  # 마지막 프레임과 그 진행도

    @property
    def reference(self) -> Lap | None:
        return self._reference

    @property
    def reference_time(self) -> float | None:
        """레퍼런스 랩타임(출발선 통과 보간). seed는 그 다음 랩이 끝나기 전까지 None."""
        return self._ref_time

    def mark_spoken(self, message: Message) -> None:
        """message 재생을 시작했다(엔진이 호출). 강도·반복 억제는 말한 메시지만 센다."""
        for record in reversed(self._records):
            if any(m is message or m == message for m in record.emitted):
                record.said.add((int(message.params["corner"]), message.template_id))
                return

    def feed(self, frame: Frame) -> list[Message]:
        progress = self._progress(frame)
        self._last = (frame, progress)
        out: list[Message] = []
        lap = self._splitter.feed(frame)
        if lap is not None:
            # 직전 랩의 판정·평가가 남았으면 이 랩 전체를 머리로 마저 끝낸다.
            out += self._settle(lap.frames, frame, progress)
            self._start_lap(lap, frame)
        if self._awaiting is None and self._pending is None:
            return out
        self._head.append(frame)
        awaiting = self._awaiting
        if awaiting is not None:
            pos = awaiting.tracker.update(frame.lap_dist_pct) if awaiting.tracker else None
            # 출발선 전에 피트로 들어가면(카운터가 일찍 바뀐 뒤) 통과를 기다리며 정차 프레임을 쌓지
            # 않고 여기서 판정한다(정상 통과가 없으므로 레퍼런스 후보가 아니다).
            if (pos is not None and pos >= awaiting.line) or _is_pit(frame):
                time = crossing_lap_time(awaiting.evaluation.lap, self._head, self._length)
                out += self._decide(awaiting, time, frame, progress)
            return out
        pending = self._pending
        if pending is not None:
            pos = pending.tracker.update(frame.lap_dist_pct) if pending.tracker else None
            # 피트 프레임이 끼면 아직 끝을 지나지 않은 코너의 창은 어차피 깨끗하지 않다. 여기서 바로
            # 정리해 피트 정차 동안 머리 프레임이 쌓이지 않게 한다.
            out += self._resolve(self._head, frame, progress, final=_is_pit(frame), pos=pos)
        return out

    def finish(self) -> list[Message]:
        """스트림이 끝났다. 끝나지 않은 늦게 끝나는 코너는 잴 수 없는 것으로 보고, 보류 중인 후보를
        정리해 낸다. 랩타임 판정을 기다리던 랩은 가진 샘플로(없으면 마지막−첫 프레임) 판정한다."""
        out: list[Message] = []
        if self._last is not None:
            frame, progress = self._last
            out = self._settle(self._head, frame, progress)
            self._head = []
        ref = self._reference
        current = self._splitter.current
        # seed 다음 랩이 끝나기 전에 녹화가 끝남: 지금까지의 다음 랩 프레임으로 끝 통과를 보간
        seed_waiting = self._ref_time is None and ref is not None and not self.evaluations
        if seed_waiting and ref is not None and current and current[0].lap == ref.number + 1:
            self._ref_time = crossing_lap_time(ref, current, self._length)
        return out

    def _settle(self, head: Sequence[Frame], frame: Frame, progress: float) -> list[Message]:
        """판정·평가를 기다리는 랩을 head(그 다음 랩의 프레임)로 마저 끝낸다."""
        out: list[Message] = []
        if self._awaiting is not None:
            awaiting = self._awaiting
            time = crossing_lap_time(awaiting.evaluation.lap, head, self._length)
            out += self._decide(awaiting, time, frame, progress)
        if self._pending is not None:
            out += self._resolve(head, frame, progress, final=True)
        self._head = []
        return out

    def _progress(self, frame: Frame) -> float:
        pct = frame.lap_dist_pct
        if not math.isfinite(pct):
            pct = self._last_pct if self._last_pct is not None else 0.0
        elif frame.lap != self._progress_lap:
            # 새 랩의 첫 프레임이 출발선 전(pct가 큼)이면 랩 카운터가 일찍 바뀐 것
            self._turn = -1 if pct > 0.5 else 0
            self._progress_lap = frame.lap
        elif self._last_pct is not None and pct - self._last_pct < -0.5:
            self._turn += 1
        elif self._last_pct is not None and pct - self._last_pct > 0.5:
            self._turn -= 1
        self._last_pct = pct
        return frame.lap + self._turn + pct

    def _follows_reference(self, lap: Lap) -> bool:
        ref = self._reference
        if ref is None or not lap.lead_in or not ref.frames or lap.number != ref.number + 1:
            return False
        if lap.lead_in is ref.frames:
            return True
        head, tail = lap.lead_in, ref.frames
        return (
            head[0].session_time == tail[0].session_time
            and head[-1].session_time == tail[-1].session_time
        )

    def _start_lap(self, lap: Lap, frame: Frame) -> None:
        """끝난 랩을 기록하고, 유효하면 출발선을 실제로 지난 샘플을 기다린다."""
        ref = self._reference
        if self._follows_reference(lap):
            self._ref_next = lap
            if self._ref_time is None and ref is not None:  # seed: 다음 랩 샘플로 끝 통과를 안다
                self._ref_time = crossing_lap_time(ref, lap.frames, self._length) or ref.lap_time
        evaluation = LapEvaluation(lap, ref.number if ref else None, [], [])
        self.evaluations.append(evaluation)
        if not lap.valid:
            return
        unrolled = lap_samples(lap, self._length)
        found = line_tracker(lap, unrolled=unrolled)
        tracker, line = found if found is not None else (None, math.inf)
        self._awaiting = _Awaiting(evaluation, tracker, line, unrolled)
        self._head = []

    def _reference_unrolled(self, ref: Lap) -> Unrolled:
        u = self._ref_unrolled
        if u is None or self._ref_unrolled_lap is not ref:
            u = self._ref_unrolled = lap_samples(ref, self._length)
            self._ref_unrolled_lap = ref
        return u

    def _ordinary_deltas(self, lap: Lap, ref: Lap, unrolled: Unrolled) -> list[CornerDelta]:
        deltas: list[CornerDelta] = []
        ref_unrolled = self._reference_unrolled(ref)
        for span in self._corners:
            if _is_late(span):
                continue
            d = compare_occurrence(
                unrolled.samples,
                lap.number,
                ref_unrolled.samples,
                ref.number,
                span,
                self._prev_end[span.number],
                self._length,
                unrolled=unrolled,
                ref_unrolled=ref_unrolled,
            )
            if d is not None:
                deltas.append(d)
        return deltas

    def _decide(
        self, awaiting: _Awaiting, crossing: float | None, frame: Frame, progress: float
    ) -> list[Message]:
        """랩타임이 정해졌다: 레퍼런스 판정, 일반 코너 평가, 늦게 끝나는 코너 대기 시작.

        crossing이 None이면(출발선 통과를 감싸지 못했거나 리셋·견인처럼 정상 통과가 아님) 마지막−첫
        프레임을 랩타임으로 기록하되 레퍼런스 후보로 보지 않는다.
        """
        self._awaiting = None
        evaluation, unrolled = awaiting.evaluation, awaiting.unrolled
        lap = evaluation.lap
        candidate = crossing is not None
        time = crossing if crossing is not None else lap.lap_time
        evaluation.lap_time = time
        ref = self._reference
        if ref is None:
            if candidate:
                self._promote(evaluation, time, unrolled)
            else:
                self._records.append(_LapRecord())  # 비교할 레퍼런스가 없는 유효 랩
            return []
        evaluation.deltas.extend(self._ordinary_deltas(lap, ref, unrolled))
        ref_time = self._ref_time if self._ref_time is not None else ref.lap_time
        if candidate and time < ref_time - REFERENCE_TIE_S:
            ref_next = self._ref_next
            self._promote(evaluation, time, unrolled)
            # 메시지는 없지만 보고용으로 늦게 끝나는 코너 델타도 예전 레퍼런스와 비교해 붙인다
            return self._await_late(evaluation, ref, ref_next, unrolled, frame, progress, True)
        return self._await_late(evaluation, ref, self._ref_next, unrolled, frame, progress, False)

    def _await_late(
        self,
        evaluation: LapEvaluation,
        ref: Lap,
        ref_next: Lap | None,
        unrolled: Unrolled,
        frame: Frame,
        progress: float,
        report_only: bool,
    ) -> list[Message]:
        """늦게 끝나는 코너의 평가를 기다린다(없으면 바로 고른다).

        report_only면 델타만 붙이고 메시지를 내지 않는다.
        """
        lap = evaluation.lap
        late = [s for s in self._corners if _is_late(s)]
        if not late:
            return [] if report_only else self._select(evaluation, frame, progress)
        tracker: PositionTracker | None = None
        ends: list[tuple[CornerSpan, float]] = []
        for span in late:
            found = corner_end_tracker(lap, span, unrolled=unrolled)
            if found is None:
                continue  # 진입 바퀴를 모름: 이 코너는 평가하지 않는다
            tracker = tracker or found[0]
            ends.append((span, found[1]))
        self._pending = _Pending(evaluation, ref, ref_next, ends, tracker, report_only)
        # 이미 받은 다음 랩 프레임을 다시 따라가며 끝을 지난 코너를 평가한다.
        out: list[Message] = []
        for i, f in enumerate(self._head):
            pos = tracker.update(f.lap_dist_pct) if tracker else None
            out += self._resolve(self._head[: i + 1], frame, progress, final=_is_pit(f), pos=pos)
            if not self._has_pending():
                break
        return out

    def _has_pending(self) -> bool:
        return self._pending is not None

    def _promote(self, evaluation: LapEvaluation, time: float, unrolled: Unrolled) -> None:
        evaluation.promoted = True
        self._reference = evaluation.lap
        self._ref_unrolled = unrolled
        self._ref_unrolled_lap = evaluation.lap
        self._ref_late = {}
        self._ref_time = time
        self._ref_next = None
        self._records.append(_LapRecord())  # 레퍼런스가 된 유효 랩도 "최근 유효 랩"에 든다

    def _resolve(
        self,
        head: Sequence[Frame],
        frame: Frame,
        progress: float,
        *,
        final: bool,
        pos: float | None = None,
    ) -> list[Message]:
        """보류 중인 랩의 늦게 끝나는 코너 중 끝을 지난 것(final이면 전부)을 평가한다."""
        pending = self._pending
        assert pending is not None
        remaining: list[tuple[CornerSpan, float]] = []
        for span, end in pending.late:
            if not final and (pos is None or pos < end):
                remaining.append((span, end))
                continue
            d = self._late_delta(pending, span, head)
            if d is not None:
                pending.evaluation.deltas.append(d)
        pending.late = remaining
        if remaining:
            return []
        self._pending = None
        if pending.report_only:
            return []
        return self._select(pending.evaluation, frame, progress)

    def _late_delta(
        self, pending: _Pending, span: CornerSpan, head: Sequence[Frame]
    ) -> CornerDelta | None:
        if pending.ref_next is None:
            return None  # 레퍼런스 발생을 잴 다음 랩이 없다
        lap = pending.evaluation.lap
        ref_u = self._ref_late.get(span.number)
        if ref_u is None or pending.ref is not self._reference:
            ref_u = occurrence_unrolled(pending.ref, span, pending.ref_next.frames, self._length)
            if pending.ref is self._reference:
                self._ref_late[span.number] = ref_u
        lap_u = occurrence_unrolled(lap, span, head, self._length)
        return compare_occurrence(
            lap_u.samples,
            lap.number,
            ref_u.samples,
            pending.ref.number,
            span,
            self._prev_end[span.number],
            self._length,
            unrolled=lap_u,
            ref_unrolled=ref_u,
        )

    def _select(self, evaluation: LapEvaluation, frame: Frame, progress: float) -> list[Message]:
        """정책 3~7: 후보 → 유형 → 강도 → 반복 억제 → 손실 순 상위 → 메시지."""
        candidates = [(d, _template(d)) for d in evaluation.deltas if d.loss_s >= MIN_LOSS_S]
        previous = list(self._records)[-HISTORY_LAPS:]
        kept: list[tuple[CornerDelta, str, Literal["light", "strong"]]] = []
        for d, t in candidates:
            key = (d.corner, t)
            if len(previous) == HISTORY_LAPS and all(key in r.said for r in previous):
                continue  # 직전 두 유효 랩에서 연속으로 말했다
            count = 1 + sum(key in r.said for r in previous)
            kept.append((d, t, "strong" if count >= STRONG_COUNT else "light"))
        kept.sort(key=lambda c: (-c[0].loss_s, c[0].corner))
        lap_time = evaluation.lap_time or evaluation.lap.lap_time
        messages = [
            self._message(lap_time, d, t, strength, frame, progress)
            for d, t, strength in kept[: self._max_per_lap]
        ]
        evaluation.messages.extend(messages)
        self._records.append(_LapRecord(emitted=list(messages)))
        return messages

    def _message(
        self,
        lap_time: float,
        d: CornerDelta,
        template_id: str,
        strength: Literal["light", "strong"],
        frame: Frame,
        progress: float,
    ) -> Message:
        span = self._by_number[d.corner]
        # 다음 진입: 진행도 target + start_pct가 지금 위치보다 앞인 가장 가까운 랩
        target_lap = math.floor(progress - span.start_pct) + 1
        return Message(
            template_id=template_id,
            params=_params(template_id, d),
            priority=Priority.COACHING,
            strength=strength,
            created_at=frame.session_time,
            expires_at=frame.session_time + EXPIRY_LAPS * lap_time,
            corner_start_pct=span.start_pct,
            target_lap=target_lap,
        )
