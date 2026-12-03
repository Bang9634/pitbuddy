"""코너 하나를 레퍼런스와 비교한다.

거리는 모두 "진입한 랩의 코너 시작" 기준으로 펼친 미터다(음수 = 코너 시작 전). 펼치기는 랩 번호가
아니라 위치(lap_dist_pct)로 한다: 연속한 두 샘플의 pct가 0.5 넘게 줄면 한 바퀴를 더하고, 0.5 넘게
늘면 한 바퀴를 뺀다. 출발선 근처에서 랩 카운터와 위치가 한두 프레임 어긋나도 거리가 끊기지 않는다.
랩 번호는 어느 바퀴가 진입 랩인지 정할 때만 쓴다.
"""

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pitbuddy.analysis.laps import Lap, window_is_clean
from pitbuddy.geometry import CornerSpan, pct_distance
from pitbuddy.telemetry.frame import Frame

APPROACH_M = 150.0  # 창 시작 = max(코너 시작 - 150m, 직전 코너 끝)
BRAKE_ON = 0.10
THROTTLE_ON = 0.90


@dataclass(frozen=True)
class CornerMetrics:
    brake_m: float | None  # 창 [시작, 최저속 지점]에서 처음 brake >= 0.10이 된 지점
    min_speed: float  # 코너 [start, end] 안 최저 속도(m/s)
    throttle_m: float | None  # 최저속 지점 이후 코너 끝까지 처음 throttle >= 0.90이 된 지점
    time_in_window: float  # 창 [시작, 코너 끝] 통과 시간(s), 경계 시각은 보간


@dataclass(frozen=True)
class CornerDelta:
    corner: int
    brake_m: float | None  # lap - ref. 음수 = 일찍 밟음
    min_speed: float  # lap - ref (m/s)
    throttle_m: float | None  # lap - ref. 양수 = 늦게 밟음
    loss_s: float  # lap - ref. 양수 = 잃음


def _unroll(frames: Sequence[Frame], track_length_m: float) -> list[float]:
    """위치를 펼친 거리(m)로. 첫 샘플의 바퀴가 0."""
    laps_done = 0
    out: list[float] = []
    prev: float | None = None
    for f in frames:
        pct = f.lap_dist_pct
        if prev is not None:
            if pct - prev < -0.5:
                laps_done += 1
            elif pct - prev > 0.5:
                laps_done -= 1
        out.append((laps_done + pct) * track_length_m)
        prev = pct
    return out


def _entry_turn(
    frames: Sequence[Frame], unrolled: list[float], entry_lap: int, length: float
) -> int | None:
    """entry_lap이 펼친 거리에서 몇 번째 바퀴인지. 출발선에서 먼 샘플(pct 0.1~0.9)의 다수결."""
    turns = [
        int(math.floor(u / length))
        for f, u in zip(frames, unrolled, strict=True)
        if f.lap == entry_lap and 0.1 < f.lap_dist_pct < 0.9
    ]
    if not turns:
        turns = [
            int(math.floor(u / length))
            for f, u in zip(frames, unrolled, strict=True)
            if f.lap == entry_lap
        ]
    if not turns:
        return None
    counts = Counter(turns)
    return min(counts, key=lambda t: (-counts[t], t))


def _first_at_or_after(unrolled: list[float], x: float) -> int | None:
    """x에 처음 닿는 샘플 인덱스. 그 앞에 x 이하 샘플이 있어야(감싸야) 한다."""
    for i, u in enumerate(unrolled):
        if u >= x:
            if u == x or (i > 0 and unrolled[i - 1] < x):
                return i
            return None
    return None


def _time_at(frames: Sequence[Frame], unrolled: list[float], i: int, x: float) -> float:
    """샘플 i-1과 i 사이에서 위치 x를 지난 시각(선형 보간). unrolled[i] == x면 그 샘플 시각."""
    if unrolled[i] == x:
        return frames[i].session_time
    u0, u1 = unrolled[i - 1], unrolled[i]
    t0, t1 = frames[i - 1].session_time, frames[i].session_time
    return t0 + (t1 - t0) * (x - u0) / (u1 - u0)


def _brake(f: Frame) -> float:
    return f.brake


def _throttle(f: Frame) -> float:
    return f.throttle


def _first_on(
    frames: Sequence[Frame],
    unrolled: list[float],
    lo: int,
    hi: int,
    lo_x: float,
    value: Callable[[Frame], float],
    threshold: float,
) -> float | None:
    """인덱스 [lo, hi]에서 값이 처음 threshold 이상이 되는 위치(m, 펼친 거리). 앞 샘플과 보간."""
    for i in range(lo, hi + 1):
        v = value(frames[i])
        if v >= threshold:
            if i == 0:
                return max(unrolled[i], lo_x)
            prev_v = value(frames[i - 1])
            if prev_v >= threshold:
                return max(unrolled[i - 1], lo_x)
            frac = (threshold - prev_v) / (v - prev_v)
            x = unrolled[i - 1] + frac * (unrolled[i] - unrolled[i - 1])
            return max(x, lo_x)
    return None


def measure_corner(
    samples: Sequence[Frame],
    entry_lap: int,
    span: CornerSpan,
    prev_end_pct: float,
    track_length_m: float,
) -> CornerMetrics | None:
    """entry_lap에 진입한 이 코너를 잰다.

    창 [max(시작 - 150m, 직전 코너 끝), 끝]을 samples가 감싸지 못하거나, 창 안 프레임이 깨끗하지
    않으면(window_is_clean) None.
    """
    length = track_length_m
    frames = [f for f in samples if math.isfinite(f.lap_dist_pct)]
    if not frames or not (math.isfinite(length) and length > 0):
        return None
    unrolled = _unroll(frames, length)
    turn = _entry_turn(frames, unrolled, entry_lap, length)
    if turn is None:
        return None
    start = (turn + span.start_pct) * length
    end = start + pct_distance(span.start_pct, span.end_pct) * length
    prev_end = start - pct_distance(prev_end_pct, span.start_pct) * length
    w_start = max(start - APPROACH_M, prev_end)

    i0 = _first_at_or_after(unrolled, w_start)
    i1 = _first_at_or_after(unrolled, end)
    if i0 is None or i1 is None or i1 <= i0:
        return None
    lo = i0 - 1 if unrolled[i0] > w_start else i0
    if not window_is_clean(frames[lo : i1 + 1]):
        return None

    corner_idx = [i for i in range(i0, i1 + 1) if start <= unrolled[i] <= end]
    if not corner_idx:
        return None
    i_min = min(corner_idx, key=lambda i: frames[i].speed)

    brake = _first_on(frames, unrolled, i0, i_min, w_start, _brake, BRAKE_ON)
    throttle = _first_on(frames, unrolled, i_min, i1, unrolled[i_min], _throttle, THROTTLE_ON)
    duration = _time_at(frames, unrolled, i1, end) - _time_at(frames, unrolled, i0, w_start)
    return CornerMetrics(
        brake_m=None if brake is None else brake - start,
        min_speed=frames[i_min].speed,
        throttle_m=None if throttle is None else throttle - start,
        time_in_window=duration,
    )


def occurrence_samples(
    lap: Lap, span: CornerSpan, next_head: Sequence[Frame] = ()
) -> tuple[Frame, ...]:
    """lap에 진입한 이 코너의 samples = lap.lead_in + lap.frames + (필요한 만큼의) next_head.

    출발선을 넘는 코너(end < start, 끝이 출발선인 코너 포함)는 next_head에서 코너 끝을 처음 넘는
    샘플까지 넣는다. 랩 안에서 끝나는 코너는 랩의 마지막 샘플이 코너 끝에 못 미칠 때만 next_head의
    첫 샘플을 넣는다.
    """
    base = lap.lead_in + lap.frames
    if not next_head:
        return base
    if span.end_pct < span.start_pct:
        for k, f in enumerate(next_head):
            if f.lap_dist_pct >= span.end_pct:
                return base + tuple(next_head[: k + 1])
        return base + tuple(next_head)
    if lap.frames and lap.frames[-1].lap_dist_pct < span.end_pct:
        return base + (next_head[0],)
    return base


def _delta(corner: int, lap: CornerMetrics, ref: CornerMetrics) -> CornerDelta:
    def diff(a: float | None, b: float | None) -> float | None:
        return None if a is None or b is None else a - b

    return CornerDelta(
        corner=corner,
        brake_m=diff(lap.brake_m, ref.brake_m),
        min_speed=lap.min_speed - ref.min_speed,
        throttle_m=diff(lap.throttle_m, ref.throttle_m),
        loss_s=lap.time_in_window - ref.time_in_window,
    )


def compare_occurrence(
    samples: Sequence[Frame],
    entry_lap: int,
    ref_samples: Sequence[Frame],
    ref_entry_lap: int,
    span: CornerSpan,
    prev_end_pct: float,
    track_length_m: float,
) -> CornerDelta | None:
    """코너 발생 하나를 레퍼런스 발생과 비교. 어느 한쪽을 잴 수 없으면 None."""
    lap_m = measure_corner(samples, entry_lap, span, prev_end_pct, track_length_m)
    ref_m = measure_corner(ref_samples, ref_entry_lap, span, prev_end_pct, track_length_m)
    if lap_m is None or ref_m is None:
        return None
    return _delta(span.number, lap_m, ref_m)


def previous_end_pct(span: CornerSpan, corners: Sequence[CornerSpan]) -> float:
    """span 바로 앞(진행 방향 뒤쪽으로 가장 가까운) 코너의 끝. 코너가 하나면 자기 자신의 끝."""
    others = [c for c in corners if c != span] or [span]
    return min(others, key=lambda c: pct_distance(c.end_pct, span.start_pct)).end_pct


def compare_laps(
    lap: Lap, ref: Lap, corners: list[CornerSpan], track_length_m: float
) -> list[CornerDelta]:
    """출발선을 넘지 않는 코너만 비교한다. 어느 한쪽을 잴 수 없는 코너는 결과에서 뺀다."""
    deltas: list[CornerDelta] = []
    for span in corners:
        if span.end_pct < span.start_pct:
            continue
        d = compare_occurrence(
            occurrence_samples(lap, span),
            lap.number,
            occurrence_samples(ref, span),
            ref.number,
            span,
            previous_end_pct(span, corners),
            track_length_m,
        )
        if d is not None:
            deltas.append(d)
    return deltas
