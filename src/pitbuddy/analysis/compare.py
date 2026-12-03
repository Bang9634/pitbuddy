"""코너 하나를 레퍼런스와 비교한다.

거리는 모두 "진입한 랩의 코너 시작" 기준으로 펼친 미터다(음수 = 코너 시작 전). 펼치기는 랩 번호가
아니라 위치(lap_dist_pct)로 한다: 연속한 두 샘플의 pct가 0.5 넘게 줄면 한 바퀴를 더하고, 0.5 넘게
늘면 한 바퀴를 뺀다. 출발선 근처에서 랩 카운터와 위치가 한두 프레임 어긋나도 거리가 끊기지 않는다.
랩 번호는 어느 바퀴가 진입 랩인지 정할 때만 쓴다.
"""

import math
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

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
    # 최저속 지점 이후 코너 끝까지 throttle이 0.90을 아래에서 처음 넘은 지점.
    # 최저속 지점부터 계속 0.90 이상이면(풀 스로틀 코너) None
    throttle_m: float | None
    time_in_window: float  # 창 [시작, 코너 끝] 통과 시간(s), 경계 시각은 보간
    # 창 시작에서 이미 brake >= 0.10이라 brake_m이 창 시작으로 잘렸는지(실제 시작은 창 앞)
    brake_at_window_start: bool = False


@dataclass(frozen=True)
class CornerDelta:
    corner: int
    brake_m: float | None  # lap - ref. 음수 = 일찍 밟음
    min_speed: float  # lap - ref (m/s)
    throttle_m: float | None  # lap - ref. 양수 = 늦게 밟음
    loss_s: float  # lap - ref. 양수 = 잃음
    # 어느 한쪽의 브레이크 시작이 창 시작으로 잘렸으면 True(brake_m을 거리 조언에 쓰지 말 것)
    brake_clamped: bool = False


class PositionTracker:
    """위치(pct)를 바퀴 수와 함께 이어 본다. pct가 0.5 넘게 줄면 다음 바퀴, 0.5 넘게 늘면 이전 바퀴.

    measure_corner·occurrence_samples와 같은 펼치기 규칙이다. 위치 단위는 바퀴(1.0 = 한 바퀴).
    """

    def __init__(self, turn: int = 0, last_pct: float | None = None) -> None:
        self.turn = turn
        self._last = last_pct

    def update(self, pct: float) -> float | None:
        """pct를 넣고 펼친 위치(바퀴 + pct)를 돌려준다. 유한하지 않은 pct는 무시하고 None."""
        if not math.isfinite(pct):
            return None
        if self._last is not None:
            if pct - self._last < -0.5:
                self.turn += 1
            elif pct - self._last > 0.5:
                self.turn -= 1
        self._last = pct
        return self.turn + pct


class _Track:
    """위치가 유한한 샘플만 펼친 것. orig[i]는 원래 samples에서의 인덱스."""

    def __init__(
        self,
        frames: Sequence[Frame],
        orig: np.ndarray[Any, np.dtype[np.int64]],
        pos: np.ndarray[Any, np.dtype[np.float64]],
        turns: np.ndarray[Any, np.dtype[np.int64]],
        pct: np.ndarray[Any, np.dtype[np.float64]],
        laps: np.ndarray[Any, np.dtype[np.int64]],
    ) -> None:
        self.frames = frames
        self.orig_arr = orig
        self.pos_arr = pos  # (바퀴 + pct) × length
        self.turn_arr = turns  # 몇 번째 바퀴인지(첫 샘플의 바퀴가 0)
        self.pct_arr = pct
        self.lap_arr = laps
        self._pos: list[float] | None = None
        # 앞에서부터의 최댓값: pos >= x인 첫 샘플 = 이 값이 처음 x에 닿는 샘플(이분 탐색용)
        self.reach_arr = np.maximum.accumulate(pos) if len(pos) else pos

    @property
    def pos(self) -> list[float]:
        """pos_arr의 파이썬 float 목록(측정 루프용, 처음 쓸 때 한 번 만든다)."""
        if self._pos is None:
            pos: list[float] = self.pos_arr.tolist()
            self._pos = pos
            return pos
        return self._pos

    def orig(self, i: int) -> int:
        return int(self.orig_arr[i])

    def last_turn(self) -> int:
        return int(self.turn_arr[-1])


type _Floats = np.ndarray[Any, np.dtype[np.float64]]
type _Ints = np.ndarray[Any, np.dtype[np.int64]]
type _Part = tuple[Sequence[Frame], int]  # (프레임 묶음, 앞에서부터 쓸 개수)

# 프레임 묶음(랩 하나의 frames 튜플 등)별 위치·랩 번호 배열. 같은 랩은 lead_in으로, 레퍼런스로
# 여러 번 다시 쓰이므로 프레임 속성을 한 번만 읽는다. 튜플을 함께 붙잡아 두므로 id가 재사용되지
# 않는다.
_COLUMNS: OrderedDict[int, tuple[Sequence[Frame], _Floats, _Ints]] = OrderedDict()
_COLUMNS_KEPT = 16
_CACHE_MIN = 256  # 이보다 짧은 묶음은 매번 읽는다(머리 샘플 등)


def _read_columns(frames: Sequence[Frame]) -> tuple[_Floats, _Ints]:
    n = len(frames)
    pct = np.fromiter((f.lap_dist_pct for f in frames), dtype=np.float64, count=n)
    lap = np.fromiter((f.lap for f in frames), dtype=np.int64, count=n)
    return pct, lap


def clear_cache() -> None:
    """프레임 묶음별 배열 캐시를 비운다(세션 끝에 엔진·analyze가 부른다. 끝난 랩을 붙잡지 않게)."""
    _COLUMNS.clear()


def _columns(frames: Sequence[Frame]) -> tuple[_Floats, _Ints]:
    if not isinstance(frames, tuple) or len(frames) < _CACHE_MIN:
        return _read_columns(frames)
    key = id(frames)
    hit = _COLUMNS.get(key)
    if hit is not None and hit[0] is frames:
        _COLUMNS.move_to_end(key)
        return hit[1], hit[2]
    pct, lap = _read_columns(frames)
    _COLUMNS[key] = (frames, pct, lap)
    while len(_COLUMNS) > _COLUMNS_KEPT:
        _COLUMNS.popitem(last=False)
    return pct, lap


def _unroll(
    samples: Sequence[Frame], length: float, parts: Sequence[_Part] | None = None
) -> _Track:
    """위치(pct)로 펼친다. pct가 0.5 넘게 줄면 다음 바퀴, 0.5 넘게 늘면 이전 바퀴.

    PositionTracker와 같은 규칙을 배열 연산으로 한다(위치가 유한하지 않은 샘플은 건너뜀).
    parts는 samples를 이루는 (프레임 묶음, 개수) 목록(선택). 주면 묶음별로 읽어 둔 배열을 이어 쓴다.
    """
    n = len(samples)
    if parts is not None and sum(k for _, k in parts) == n:
        cols = [_columns(frames) for frames, _ in parts]
        pct_all = np.concatenate([c[0][:k] for c, (_, k) in zip(cols, parts, strict=True)])
        lap_all = np.concatenate([c[1][:k] for c, (_, k) in zip(cols, parts, strict=True)])
    else:
        pct_all, lap_all = _read_columns(samples)
    finite = np.isfinite(pct_all)
    if bool(finite.all()):
        orig_arr = np.arange(n)
        frames: Sequence[Frame] = samples
        pct, laps = pct_all, lap_all
    else:
        orig_arr = np.flatnonzero(finite)
        frames = [samples[i] for i in orig_arr.tolist()]
        pct, laps = pct_all[orig_arr], lap_all[orig_arr]
    d = np.diff(pct)
    step = (d < -0.5).astype(np.int64) - (d > 0.5).astype(np.int64)
    turns = np.concatenate([np.zeros(min(len(pct), 1), dtype=np.int64), np.cumsum(step)])
    pos = (turns + pct) * length
    return _Track(frames, orig_arr, pos, turns, pct, laps)


def _entry_turn(track: _Track, entry_lap: int) -> int | None:
    """entry_lap이 몇 번째 바퀴인지. 출발선에서 먼 샘플(pct 0.1~0.9)의 다수결, 없으면 그 랩 전체."""
    of_lap = track.lap_arr == entry_lap
    chosen = of_lap & (track.pct_arr > 0.1) & (track.pct_arr < 0.9)
    if not bool(chosen.any()):
        chosen = of_lap
    if not bool(chosen.any()):
        return None
    values, counts = np.unique(track.turn_arr[chosen], return_counts=True)
    return int(values[counts == counts.max()].min())


class Unrolled:
    """samples를 한 번 펼쳐 둔 것. 랩 끝 평가에서 코너마다 같은 랩을 다시 펼치지 않게 재사용한다.

    measure_corner·compare_occurrence·line_tracker·corner_end_tracker에 같은 samples와 함께 넘기면
    펼친 결과를 그대로 쓴다(결과는 넘기지 않았을 때와 같다).
    """

    def __init__(
        self,
        samples: Sequence[Frame],
        track_length_m: float,
        parts: Sequence[tuple[Sequence[Frame], int]] | None = None,
    ) -> None:
        """parts: samples를 이루는 (프레임 묶음, 앞에서부터 쓴 개수) 목록(선택, 읽기 재사용용)."""
        self.samples = samples
        self.track_length_m = track_length_m
        self._parts = parts
        self._track = _unroll(samples, track_length_m, parts)
        self._laps: _Track | None = None
        self._turns: dict[int, int | None] = {}

    def track(self, length: float) -> _Track:
        if length == self.track_length_m:
            return self._track
        if length == 1.0:
            if self._laps is None:
                t = self._track
                pos = t.turn_arr + t.pct_arr
                self._laps = _Track(t.frames, t.orig_arr, pos, t.turn_arr, t.pct_arr, t.lap_arr)
            return self._laps
        return _unroll(self.samples, length, self._parts)

    def entry_turn(self, entry_lap: int) -> int | None:
        if entry_lap not in self._turns:
            self._turns[entry_lap] = _entry_turn(self._track, entry_lap)
        return self._turns[entry_lap]


def _corner_end(turn: int, span: CornerSpan, length: float) -> float:
    """entry 바퀴 turn에 진입한 코너의 끝 위치. 샘플 위치와 같은 식((바퀴 + pct) × length)으로."""
    end_turn = turn + 1 if span.end_pct <= span.start_pct else turn
    return (end_turn + span.end_pct) * length


def _first_at_or_after(track: _Track, x: float) -> int | None:
    """x에 처음 닿는 샘플 인덱스. 그 앞에 x보다 앞선 샘플이 있어야(감싸야) 한다."""
    i = int(np.searchsorted(track.reach_arr, x, side="left"))
    if i >= len(track.reach_arr):
        return None
    # i는 처음 닿은 샘플이므로 i > 0이면 앞 샘플은 x보다 앞선다
    return i if track.pos[i] == x or i > 0 else None


def _interp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _value_at(track: _Track, i: int, x: float, value: Callable[[Frame], float]) -> float:
    """샘플 i-1과 i 사이 위치 x의 값(선형 보간). pos[i] == x면 그 샘플 값."""
    pos = track.pos
    if pos[i] == x:
        return value(track.frames[i])
    return _interp(
        x,
        pos[i - 1],
        pos[i],
        value(track.frames[i - 1]),
        value(track.frames[i]),
    )


def _time(f: Frame) -> float:
    return f.session_time


def _brake(f: Frame) -> float:
    return f.brake


def _throttle(f: Frame) -> float:
    return f.throttle


def _onset(
    track: _Track,
    i: int,
    x: float,
    hi: int,
    x_max: float,
    value: Callable[[Frame], float],
    threshold: float,
    *,
    already_on_counts: bool,
) -> float | None:
    """[x, x_max] 안에서 값이 처음 threshold 이상이 되는 위치. x는 샘플 i에 닿거나 i-1과 i 사이.

    x에서의 보간 값이 이미 threshold 이상이면:
    - already_on_counts면 x (브레이크: 창 시작에서 이미 밟는 중)
    - 아니면 값이 threshold 아래로 내려갔다가 다시 넘는 교차만 센다
      (스로틀: 정점부터 풀 스로틀이면 늦게 밟은 것이 아님)
    그 뒤 샘플(hi까지) 중 위치가 [x, x_max] 밖이거나 값이 유한하지 않은 것은 건너뛰고,
    교차 위치는 직전 점과 선형 보간한다(직전 점이 없으면 그 샘플).
    """
    v0 = _value_at(track, i, x, value)
    # armed = threshold 아래 값을 보았다(교차를 기다리는 중). already_on_counts가 아니면(스로틀)
    # 유한한 아래 값을 본 뒤에만 무장한다 — 정점 값이 유한하지 않다고 바로 교차로 치지 않는다.
    armed = already_on_counts
    prev: tuple[float, float] | None = None
    if math.isfinite(v0):
        if v0 >= threshold:
            if already_on_counts:
                return x
            armed = False
        else:
            armed = True
            prev = (x, v0)
    pos = track.pos
    first = i + 1 if pos[i] == x else i
    for j in range(first, hi + 1):
        u = pos[j]
        v = value(track.frames[j])
        if not (x <= u <= x_max and math.isfinite(v)):
            continue
        if v < threshold:
            armed = True
            prev = (u, v)
        elif armed:
            if prev is None:
                return u
            px, pv = prev
            return px + (threshold - pv) / (v - pv) * (u - px)
    return None


def measure_corner(
    samples: Sequence[Frame],
    entry_lap: int,
    span: CornerSpan,
    prev_end_pct: float,
    track_length_m: float,
    *,
    unrolled: Unrolled | None = None,
) -> CornerMetrics | None:
    """entry_lap에 진입한 이 코너를 잰다.

    창 [max(시작 - 150m, 직전 코너 끝), 끝]을 samples가 감싸지 못하거나, 창(경계 앞뒤 샘플과 그 사이
    위치가 유한하지 않은 프레임 포함)이 깨끗하지 않으면(window_is_clean) None.
    unrolled는 같은 samples·track_length_m로 미리 펼쳐 둔 것(있으면 다시 펼치지 않음).
    """
    length = track_length_m
    if not (math.isfinite(length) and length > 0):
        return None
    if unrolled is not None and unrolled.samples is samples:
        track = unrolled.track(length)
        turn = unrolled.entry_turn(entry_lap)
    else:
        track = _unroll(samples, length)
        turn = _entry_turn(track, entry_lap)
    if turn is None:
        return None
    start = (turn + span.start_pct) * length
    end = _corner_end(turn, span, length)
    prev_turn = turn if prev_end_pct <= span.start_pct else turn - 1
    w_start = max(start - APPROACH_M, (prev_turn + prev_end_pct) * length)

    pos = track.pos
    i0 = _first_at_or_after(track, w_start)
    i1 = _first_at_or_after(track, end)
    if i0 is None or i1 is None or i1 < i0:
        return None
    lo = i0 - 1 if pos[i0] > w_start else i0
    if not window_is_clean(samples[track.orig(lo) : track.orig(i1) + 1]):
        return None

    corner_idx = [
        i
        for i in range(i0, i1 + 1)
        if start <= pos[i] <= end and math.isfinite(track.frames[i].speed)
    ]
    if not corner_idx:
        return None
    i_min = min(corner_idx, key=lambda i: track.frames[i].speed)

    brake = _onset(track, i0, w_start, i_min, pos[i_min], _brake, BRAKE_ON, already_on_counts=True)
    throttle = _onset(
        track, i_min, pos[i_min], i1, end, _throttle, THROTTLE_ON, already_on_counts=False
    )
    duration = _value_at(track, i1, end, _time) - _value_at(track, i0, w_start, _time)
    return CornerMetrics(
        brake_m=None if brake is None else brake - start,
        min_speed=track.frames[i_min].speed,
        throttle_m=None if throttle is None else throttle - start,
        time_in_window=duration,
        brake_at_window_start=brake is not None and brake == w_start,
    )


def occurrence_samples(
    lap: Lap, span: CornerSpan, next_head: Sequence[Frame] = ()
) -> tuple[Frame, ...]:
    """lap에 진입한 이 코너의 samples = lap.lead_in + lap.frames + (필요한 만큼의) next_head.

    next_head는 펼친 위치(measure_corner와 같은 펼치기)로 코너 끝을 처음 넘는 샘플까지만 붙인다.
    lap 안에서 이미 코너 끝을 넘으면 붙이지 않는다. 랩 카운터가 출발선보다 일찍 바뀌어 next_head
    머리에 출발선 전 샘플이 있어도 위치로 판단하므로 잘리지 않는다.
    """
    base = lap.lead_in + lap.frames
    if not next_head:
        return base
    head = tuple(next_head)
    combined = base + head
    parts = ((lap.lead_in, len(lap.lead_in)), (lap.frames, len(lap.frames)), (head, len(head)))
    track = _unroll(combined, 1.0, parts)
    turn = _entry_turn(track, lap.number)
    if turn is None:
        return combined
    end = _corner_end(turn, span, 1.0)
    past = track.pos_arr >= end
    if not bool(past.any()):
        return combined
    i = track.orig(int(past.argmax()))
    return combined[: max(i + 1, len(base))]


def _delta(corner: int, lap: CornerMetrics, ref: CornerMetrics) -> CornerDelta:
    def diff(a: float | None, b: float | None) -> float | None:
        return None if a is None or b is None else a - b

    return CornerDelta(
        corner=corner,
        brake_m=diff(lap.brake_m, ref.brake_m),
        min_speed=lap.min_speed - ref.min_speed,
        throttle_m=diff(lap.throttle_m, ref.throttle_m),
        loss_s=lap.time_in_window - ref.time_in_window,
        brake_clamped=lap.brake_at_window_start or ref.brake_at_window_start,
    )


def compare_occurrence(
    samples: Sequence[Frame],
    entry_lap: int,
    ref_samples: Sequence[Frame],
    ref_entry_lap: int,
    span: CornerSpan,
    prev_end_pct: float,
    track_length_m: float,
    *,
    unrolled: Unrolled | None = None,
    ref_unrolled: Unrolled | None = None,
) -> CornerDelta | None:
    """코너 발생 하나를 레퍼런스 발생과 비교. 어느 한쪽을 잴 수 없으면 None.

    unrolled·ref_unrolled는 samples·ref_samples를 미리 펼쳐 둔 것(선택).
    """
    lap_m = measure_corner(
        samples, entry_lap, span, prev_end_pct, track_length_m, unrolled=unrolled
    )
    ref_m = measure_corner(
        ref_samples, ref_entry_lap, span, prev_end_pct, track_length_m, unrolled=ref_unrolled
    )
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


_CROSSING_CONTEXT = 30  # 시작 통과를 찾을 때 볼 lead_in 꼬리 샘플 수(랩 카운터 어긋남 대비)
MAX_CROSSING_SPEED_MPS = 150.0  # 통과를 감싼 두 샘플 사이 이동이 이보다 빠르면 순간이동(리셋·견인)
_MIN_STEP_M = 5.0


def _normal_crossing(track: _Track, i: int, length: float) -> bool:
    """샘플 i-1 → i가 정상 주행으로 출발선을 지난 것인지(랩 카운터 0·+1, 물리적으로 가능한 이동)."""
    if i <= 0:
        return True  # 첫 샘플이 정확히 출발선 위
    a, b = track.frames[i - 1], track.frames[i]
    if b.lap - a.lap not in (0, 1):
        return False
    travel = (track.pos[i] - track.pos[i - 1]) * length
    return travel <= max(
        MAX_CROSSING_SPEED_MPS * max(b.session_time - a.session_time, 0.0), _MIN_STEP_M
    )


def _crossings(
    lap: Lap, next_head: Sequence[Frame]
) -> tuple[_Track, int, int | None, int | None] | None:
    """lap의 시작·끝 출발선을 감싸는 샘플 인덱스(lead_in 꼬리 + lap + next_head를 펼친 것에서)."""
    tail, head = lap.lead_in[-_CROSSING_CONTEXT:], tuple(next_head)
    samples = tail + lap.frames + head
    parts = ((tail, len(tail)), (lap.frames, len(lap.frames)), (head, len(head)))
    track = _unroll(samples, 1.0, parts)
    turn = _entry_turn(track, lap.number)
    if turn is None:
        return None
    i0 = _first_at_or_after(track, float(turn))
    return track, turn, i0, _first_at_or_after(track, float(turn + 1))


def crossing_lap_time(
    lap: Lap, next_head: Sequence[Frame], track_length_m: float | None = None
) -> float | None:
    """보간한 출발선 통과 시각으로 잰 랩타임 = 끝 통과 − 시작 통과.

    각 통과 시각은 펼친 위치가 바퀴 경계를 넘는 두 샘플 사이에서 선형 보간한다(lead_in 꼬리와
    next_head 머리 사용). 샘플 위상과 관계없이 같은 주행이면 같은 값이 나온다. 시작이나 끝 통과를
    샘플이 감싸지 못하면 None. track_length_m을 주면 통과를 감싼 두 샘플이 정상 주행이 아닐 때
    (리셋·견인: 랩 카운터가 줄거나 2 이상 늘거나, 한 틱 이동이 MAX_CROSSING_SPEED_MPS보다 빠름)도
    None — 그 랩은 출발선을 정상적으로 지나지 않았다.
    """
    found = _crossings(lap, next_head)
    if found is None:
        return None
    track, turn, i0, i1 = found
    if i0 is None or i1 is None:
        return None
    if track_length_m is not None and not (
        _normal_crossing(track, i0, track_length_m) and _normal_crossing(track, i1, track_length_m)
    ):
        return None
    return _value_at(track, i1, float(turn + 1), _time) - _value_at(track, i0, float(turn), _time)


CrossingState = Literal["pending", "normal", "abnormal"]


def crossing_state(lap: Lap, next_head: Sequence[Frame], track_length_m: float) -> CrossingState:
    """lap이 출발선을 정상적으로 지나 끝났는지.

    끝 통과를 감싸는 유효한 위치 두 개가 아직 없으면 "pending"(위치가 NaN이거나 카운터가 일찍 바뀌어
    next_head가 아직 출발선 전). 시작 통과를 감싸지 못하거나 어느 통과든 정상 주행이 아니면
    "abnormal".
    """
    found = _crossings(lap, next_head)
    if found is None:
        return "abnormal"
    track, _, i0, i1 = found
    if i0 is None or not _normal_crossing(track, i0, track_length_m):
        return "abnormal"
    if i1 is None:
        return "pending"
    return "normal" if _normal_crossing(track, i1, track_length_m) else "abnormal"


def _lap_track(lap: Lap, unrolled: Unrolled | None) -> tuple[_Track, int | None]:
    """lap.lead_in + lap.frames를 바퀴 단위로 펼친 것과 진입 바퀴. unrolled가 그것이면 재사용."""
    if unrolled is not None and _is_lap_samples(unrolled.samples, lap):
        return unrolled.track(1.0), unrolled.entry_turn(lap.number)
    track = _unroll(
        lap.lead_in + lap.frames,
        1.0,
        ((lap.lead_in, len(lap.lead_in)), (lap.frames, len(lap.frames))),
    )
    return track, _entry_turn(track, lap.number)


def _is_lap_samples(samples: Sequence[Frame], lap: Lap) -> bool:
    n_in, n = len(lap.lead_in), len(lap.frames)
    if len(samples) != n_in + n or n == 0:
        return False
    head_ok = n_in == 0 or samples[0] is lap.lead_in[0]
    return head_ok and samples[n_in] is lap.frames[0] and samples[-1] is lap.frames[-1]


def lap_samples(lap: Lap, track_length_m: float) -> Unrolled:
    """lap.lead_in + lap.frames를 펼쳐 둔 것(랩 끝 평가에서 모든 코너가 함께 쓴다)."""
    parts = ((lap.lead_in, len(lap.lead_in)), (lap.frames, len(lap.frames)))
    return Unrolled(lap.lead_in + lap.frames, track_length_m, parts)


def occurrence_unrolled(
    lap: Lap, span: CornerSpan, next_head: Sequence[Frame], track_length_m: float
) -> Unrolled:
    """occurrence_samples(lap, span, next_head)를 펼쳐 둔 것(묶음별로 읽어 둔 배열을 재사용)."""
    samples = occurrence_samples(lap, span, next_head)
    rest = len(samples) - len(lap.lead_in) - len(lap.frames)
    parts = ((lap.lead_in, len(lap.lead_in)), (lap.frames, len(lap.frames)), (next_head, rest))
    return Unrolled(samples, track_length_m, parts)


def corner_end_tracker(
    lap: Lap, span: CornerSpan, *, unrolled: Unrolled | None = None
) -> tuple[PositionTracker, float] | None:
    """lap에 진입한 span의 끝 위치(바퀴 단위)와, lap.lead_in + lap.frames까지 펼친 추적기.

    다음 랩 프레임의 pct를 추적기에 넣어 돌려받은 위치가 끝 위치 이상이면 코너 끝을 지난 것이다
    (출발선 직전 샘플이 새 랩 번호를 달고 와도 펼친 위치로 판단한다).
    """
    track, turn = _lap_track(lap, unrolled)
    if turn is None or not track.frames:
        return None
    tracker = PositionTracker(track.last_turn(), track.frames[-1].lap_dist_pct)
    return tracker, _corner_end(turn, span, 1.0)


def line_tracker(
    lap: Lap, *, unrolled: Unrolled | None = None
) -> tuple[PositionTracker, float] | None:
    """lap 끝의 출발선 위치(바퀴 단위)와, lap.lead_in + lap.frames까지 펼친 추적기.

    다음 프레임의 pct를 넣어 돌려받은 위치가 출발선 위치 이상이면 실제로 출발선을 지난 것이다
    (랩 카운터가 일찍 바뀌어 새 랩 번호를 단 출발선 직전 샘플은 아직 지나지 않은 것).
    """
    track, turn = _lap_track(lap, unrolled)
    if turn is None or not track.frames:
        return None
    return PositionTracker(track.last_turn(), track.frames[-1].lap_dist_pct), float(turn + 1)
