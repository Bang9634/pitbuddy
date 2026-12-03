"""코칭 메시지 선택: 레퍼런스 랩과 코너별로 비교해 랩당 최대 몇 개의 메시지를 고른다.

코너 하나의 "발생"은 진입한 랩(entry lap)에 속한다.
- 일반 코너는 그 랩이 끝날 때(LapSplitter가 Lap을 낼 때) 평가한다.
- 늦게 끝나는 코너(출발선을 넘는 코너, 끝이 0.99 이상인 코너)는 다음 랩에서 코너 끝을 지나는
  프레임에서 평가한다(samples = 진입 랩 + 다음 랩의 지금까지 프레임). 레퍼런스 발생은 레퍼런스 랩 +
  그 다음 랩(완성된 랩)으로 잰다. 그 다음 랩이 아직 없으면 평가하지 않는다.
- 늦게 끝나는 코너가 있으면 일반 코너 후보를 보류했다가, 늦게 끝나는 코너를 모두 평가한 순간
  (평가할 수 없게 된 순간 포함) 함께 순위를 매겨 한꺼번에 낸다.
"""

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pitbuddy.analysis.compare import (
    CornerDelta,
    compare_occurrence,
    occurrence_samples,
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
EXPIRY_LAPS = 1.5  # expires_at = created_at + 1.5 × 진입 랩의 랩타임 (안전장치)
STRONG_COUNT = 2  # 최근 유효 랩 3개(이번 포함) 중 이만큼 이상이면 strong
HISTORY_LAPS = 2  # 이번 랩 앞의 유효 랩 몇 개를 기억하나

_Key = tuple[int, str]  # (코너 번호, 템플릿 ID)


def _is_pit(frame: Frame) -> bool:
    return frame.on_pit_road or frame.track_surface in PIT_SURFACES


def _is_late(span: CornerSpan) -> bool:
    return span.end_pct <= span.start_pct or span.end_pct >= LATE_END_PCT


def _template(d: CornerDelta) -> str:
    if d.brake_m is not None and d.brake_m <= BRAKE_EARLY_M:
        return "coach.brake_early"
    if d.brake_m is not None and d.brake_m >= BRAKE_LATE_M:
        return "coach.brake_late"
    if d.min_speed * 3.6 <= MIN_SPEED_LOW_KMH:
        return "coach.min_speed_low"
    if d.throttle_m is not None and d.throttle_m >= THROTTLE_LATE_M:
        return "coach.throttle_late"
    return "coach.time_loss"


def _params(template_id: str, d: CornerDelta) -> dict[str, int | float]:
    params: dict[str, int | float] = {"corner": d.corner, "loss_s": round(d.loss_s, 2)}
    if template_id in ("coach.brake_early", "coach.brake_late") and d.brake_m is not None:
        params["distance_m"] = min(round(abs(d.brake_m)), MAX_BRAKE_ADVICE_M)
    elif template_id == "coach.throttle_late" and d.throttle_m is not None:
        params["distance_m"] = round(d.throttle_m)
    elif template_id == "coach.min_speed_low":
        params["speed_kmh"] = round(abs(d.min_speed) * 3.6)
    return params


@dataclass
class _LapRecord:
    occurred: set[_Key]  # 후보가 된 (코너, 유형)
    said: set[_Key]  # 실제로 낸 (코너, 유형)


@dataclass
class _Pending:
    """늦게 끝나는 코너의 평가를 기다리는 유효 랩."""

    lap: Lap
    ref: Lap
    ref_next: Lap | None
    deltas: list[CornerDelta]
    late: list[CornerSpan]
    head: list[Frame] = field(default_factory=list[Frame])


class Coach:
    def __init__(
        self,
        corners: list[CornerSpan],
        track_length_m: float,
        max_per_lap: int = 2,
        seed: Lap | None = None,
        splitter: LapSplitter | None = None,
    ) -> None:
        """seed: 레퍼런스로 넣을 유효 랩. splitter: 이어서 쓸 LapSplitter(엔진이 첫 유효 랩을
        찾을 때 쓰던 것). seed와 함께 넘기면 seed 다음 랩의 프레임부터 feed한다."""
        self._corners = list(corners)
        self._by_number = {c.number: c for c in self._corners}
        self._length = track_length_m
        self._max_per_lap = max_per_lap
        self._splitter = splitter if splitter is not None else LapSplitter()
        self._reference = seed
        self._ref_next: Lap | None = None  # 레퍼런스 바로 다음(이어진) 랩
        self._pending: _Pending | None = None
        self._history: deque[_LapRecord] = deque(maxlen=HISTORY_LAPS)
        # 진행도 = frame.lap + _turn + pct. 랩 카운터와 출발선 통과가 어긋나도 위치를 이어 본다.
        self._progress_lap: int | None = None
        self._turn = 0
        self._last_pct: float | None = None

    @property
    def reference(self) -> Lap | None:
        return self._reference

    def feed(self, frame: Frame) -> list[Message]:
        progress = self._progress(frame)
        out: list[Message] = []
        lap = self._splitter.feed(frame)
        if lap is not None:
            if self._pending is not None:
                # 진입 랩 다음 랩이 끝날 때까지 평가하지 못한 코너: 그 랩 전체로 마지막 평가.
                out += self._resolve(lap.frames, frame, progress, final=True)
            out += self._on_lap(lap, frame, progress)
        if self._pending is not None:
            self._pending.head.append(frame)
            # 피트 프레임이 끼면 아직 끝을 지나지 않은 코너의 창은 어차피 깨끗하지 않다. 여기서 바로
            # 정리해 피트 정차 동안 머리 프레임이 쌓이지 않게 한다.
            final = _is_pit(frame)
            out += self._resolve(self._pending.head, frame, progress, final=final)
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

    def _on_lap(self, lap: Lap, frame: Frame, progress: float) -> list[Message]:
        ref = self._reference
        if ref is not None and lap.number == ref.number + 1 and lap.lead_in:
            self._ref_next = lap
        if not lap.valid:
            return []
        if ref is None or lap.lap_time < ref.lap_time:
            self._reference = lap
            self._ref_next = None
            self._history.append(_LapRecord(set(), set()))
            return []
        deltas: list[CornerDelta] = []
        late: list[CornerSpan] = []
        for span in self._corners:
            if _is_late(span):
                late.append(span)
                continue
            d = compare_occurrence(
                occurrence_samples(lap, span),
                lap.number,
                occurrence_samples(ref, span),
                ref.number,
                span,
                previous_end_pct(span, self._corners),
                self._length,
            )
            if d is not None:
                deltas.append(d)
        if not late:
            return self._select(lap, deltas, frame, progress)
        self._pending = _Pending(lap, ref, self._ref_next, deltas, late)
        return []

    def _resolve(
        self, head: Sequence[Frame], frame: Frame, progress: float, *, final: bool
    ) -> list[Message]:
        """보류 중인 랩의 늦게 끝나는 코너 중 끝을 지난 것(final이면 전부)을 평가한다."""
        pending = self._pending
        assert pending is not None
        lap = pending.lap
        remaining: list[CornerSpan] = []
        for span in pending.late:
            wraps = span.end_pct <= span.start_pct
            end_progress = lap.number + (1 if wraps else 0) + span.end_pct
            if not final and progress < end_progress:
                remaining.append(span)
                continue
            d = self._late_delta(pending, span, head)
            if d is not None:
                pending.deltas.append(d)
        pending.late = remaining
        if remaining:
            return []
        self._pending = None
        return self._select(lap, pending.deltas, frame, progress)

    def _late_delta(
        self, pending: _Pending, span: CornerSpan, head: Sequence[Frame]
    ) -> CornerDelta | None:
        if pending.ref_next is None:
            return None  # 레퍼런스 발생을 잴 다음 랩 머리가 없다
        return compare_occurrence(
            occurrence_samples(pending.lap, span, head),
            pending.lap.number,
            occurrence_samples(pending.ref, span, pending.ref_next.frames),
            pending.ref.number,
            span,
            previous_end_pct(span, self._corners),
            self._length,
        )

    def _select(
        self, lap: Lap, deltas: list[CornerDelta], frame: Frame, progress: float
    ) -> list[Message]:
        """정책 3~7: 후보 → 유형 → 강도 → 반복 억제 → 손실 순 상위 → 메시지."""
        candidates = [(d, _template(d)) for d in deltas if d.loss_s >= MIN_LOSS_S]
        previous = list(self._history)
        occurred = {(d.corner, t) for d, t in candidates}
        kept: list[tuple[CornerDelta, str, Literal["light", "strong"]]] = []
        for d, t in candidates:
            key = (d.corner, t)
            if len(previous) == HISTORY_LAPS and all(key in r.said for r in previous):
                continue
            count = 1 + sum(key in r.occurred for r in previous)
            kept.append((d, t, "strong" if count >= STRONG_COUNT else "light"))
        kept.sort(key=lambda c: (-c[0].loss_s, c[0].corner))
        chosen = kept[: self._max_per_lap]
        self._history.append(_LapRecord(occurred, {(d.corner, t) for d, t, _ in chosen}))
        return [self._message(lap, d, t, strength, frame, progress) for d, t, strength in chosen]

    def _message(
        self,
        lap: Lap,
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
            expires_at=frame.session_time + EXPIRY_LAPS * lap.lap_time,
            corner_start_pct=span.start_pct,
            target_lap=target_lap,
        )
