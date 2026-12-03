"""랩 하나에서 코너 구간과 말해도 되는 구간(직선)을 자동으로 찾는다.

트랙은 원형이므로 1m 간격으로 재표본화한 랩을 세 번 이어 붙이고(가운데가 이 랩),
평활·극값·경계 탐색을 모두 그 배열에서 한다. 그래서 출발선을 넘는 코너도 한 덩어리로 잡힌다.
"""

import math
from dataclasses import dataclass
from operator import attrgetter

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from pitbuddy.analysis.laps import Lap
from pitbuddy.geometry import CornerSpan, SpeakZone, pct_in_span

FloatArray = NDArray[np.float64]

RESAMPLE_M = 1.0
SMOOTH_M = 15
MIN_PROMINENCE = 8 / 3.6  # m/s
BRAKE_ON = 0.10
FULL_THROTTLE = 0.98
STRAIGHT_STEERING = 0.05  # rad
SPEED_DROP = 0.03  # 브레이크 없는 코너의 시작: 직전 극대점보다 3% 느려진 지점
# 극대점 탐색에서 같은 속도로 보는 차이(m/s). 평활 후 부동소수 잡음만 무시한다.
SPEED_EPS = 1e-6
MIN_SPEAK_S = 2.0
_MIN_SPEED = 0.1  # 시간 계산에서 0으로 나누지 않기 위한 하한(m/s)


@dataclass(frozen=True)
class _Resampled:
    """1m 간격으로 재표본화한 랩을 세 번 이어 붙인 배열. 인덱스 n..2n-1이 이 랩."""

    n: int
    speed: FloatArray  # 평활한 속도
    raw_speed: FloatArray
    brake: FloatArray
    throttle: FloatArray
    steering: FloatArray


_CHANNELS = ("lap_dist_pct", "speed", "brake", "throttle", "steering")
_last_resample: tuple[Lap, float, "_Resampled | None"] | None = None


def clear_cache() -> None:
    """마지막 재표본화 결과를 버린다(세션이 끝나면 엔진·analyze가 부른다. 끝난 랩을 붙잡지 않게)."""
    global _last_resample
    _last_resample = None


def _resample(lap: Lap, track_length_m: float) -> _Resampled | None:
    """랩을 재표본화한다. 바로 전에 같은 랩·길이로 부른 결과가 있으면 그것을 쓴다
    (segment_corners와 derive_speak_zones가 같은 랩으로 이어서 부른다)."""
    global _last_resample
    last = _last_resample
    if last is not None and last[0] is lap and last[1] == track_length_m:
        return last[2]
    result = _compute_resample(lap, track_length_m)
    _last_resample = (lap, track_length_m, result)
    return result


def _compute_resample(lap: Lap, track_length_m: float) -> _Resampled | None:
    if not math.isfinite(track_length_m):
        return None
    n = round(track_length_m / RESAMPLE_M)
    frames = lap.frames
    table = np.array(list(map(attrgetter(*_CHANNELS), frames)), dtype=np.float64)
    table = table.reshape(len(frames), len(_CHANNELS))
    raw = {name: table[:, i] for i, name in enumerate(("pct", *_CHANNELS[1:]))}
    finite = np.isfinite(table).all(axis=1)
    if n < 3 * SMOOTH_M or int(finite.sum()) < 2:
        return None
    # 위치가 유한한 샘플만, 0..1로 접은 위치 순서로(같은 위치는 원래 순서 유지)
    keys = raw["pct"][finite] % 1.0
    order = np.argsort(keys, kind="stable")
    pct = keys[order]
    grid = np.arange(n) / n

    def channel(name: str) -> FloatArray:
        one = np.interp(grid, pct, raw[name][finite][order], period=1.0)
        return np.tile(one, 3)

    raw_speed = channel("speed")
    kernel = np.ones(SMOOTH_M) / SMOOTH_M
    # 세 번 이어 붙였으므로 가운데 랩의 평활은 출발선을 넘어 원형으로 계산된다.
    speed: FloatArray = np.convolve(raw_speed, kernel, mode="same")
    return _Resampled(
        n=n,
        speed=speed,
        raw_speed=raw_speed,
        brake=channel("brake"),
        throttle=channel("throttle"),
        steering=channel("steering"),
    )


def _minima(r: _Resampled) -> list[int]:
    """가운데 랩의 속도 극소점(세 배 배열 인덱스), 오름차순."""
    peaks, _ = find_peaks(-r.speed, prominence=MIN_PROMINENCE)
    return [int(p) for p in peaks if r.n <= p < 2 * r.n]


def _climb(speed: FloatArray, start: int, stop: int) -> int:
    """start에서 stop 쪽으로 처음 만나는 속도 극대점(stop을 넘지 않음).

    속도가 줄지 않는 동안 걸어가고(평평한 바닥·꼭대기는 지나감), 걸어온 길에서 최고 속도에
    처음 닿은 지점을 돌려준다. 그래서 평평한 꼭대기에서는 start에 가까운 끝이 된다.
    """
    seg = speed[start : stop + 1] if stop >= start else speed[stop : start + 1][::-1]
    falling = np.flatnonzero(seg[1:] < seg[:-1] - SPEED_EPS)
    walked = seg[: int(falling[0]) + 1] if falling.size else seg
    peak = int(np.flatnonzero(walked >= walked.max() - SPEED_EPS)[0])
    return start + peak if stop >= start else start - peak


def _entry(r: _Resampled, lo: int, minimum: int) -> int:
    """[lo, minimum]에서 마지막으로 브레이크를 밟기 시작한 지점.

    브레이크가 없으면 속도가 lo(직전 극대점)보다 3% 떨어지는 지점, 3%까지 떨어지지 않는 얕은
    코너면 감속이 시작되는 lo.
    """
    on = r.brake[lo : minimum + 1] >= BRAKE_ON
    starts = np.flatnonzero(on & ~np.concatenate([[False], on[:-1]]))
    if starts.size:
        return lo + int(starts[-1])
    threshold = (1 - SPEED_DROP) * r.speed[lo]
    if r.speed[minimum] >= threshold:
        return lo
    still_fast = np.flatnonzero(r.speed[lo : minimum + 1] >= threshold)
    return lo + int(still_fast[-1])


def _exit(r: _Resampled, minimum: int, hi: int) -> int:
    """(minimum, hi]에서 풀 스로틀이고 핸들이 곧은 첫 지점. 없으면 hi(다음 속도 극대점).

    끝은 항상 최저속 지점보다 뒤라서 반개구간 [시작, 끝)이 최저속 지점을 포함한다.
    """
    hi = max(hi, minimum + 1)
    window = slice(minimum + 1, hi + 1)
    ok = (r.throttle[window] >= FULL_THROTTLE) & (np.abs(r.steering[window]) < STRAIGHT_STEERING)
    hits = np.flatnonzero(ok)
    return minimum + 1 + int(hits[0]) if hits.size else hi


def segment_corners(lap: Lap, track_length_m: float) -> list[CornerSpan]:
    """랩의 속도 극소점마다 코너 하나. 번호는 시작 위치(lap_dist) 순서로 1부터.

    각 코너는 바로 앞·뒤의 속도 극대점(이웃한 극소점 사이에서 가장 높은 점이 아니라 가장 가까운
    극대점) 안에서 진입·탈출 지점을 찾는다.
    """
    r = _resample(lap, track_length_m)
    if r is None:
        return []
    mins = _minima(r)
    if not mins:
        return []
    k = len(mins)
    # 원형: 첫 극소점의 이전은 마지막 극소점 - n, 마지막의 다음은 첫 극소점 + n
    prev_mins = [mins[-1] - r.n, *mins[:-1]]
    next_mins = [*mins[1:], mins[0] + r.n]

    bounds: list[list[int]] = []
    for m, p, q in zip(mins, prev_mins, next_mins, strict=True):
        lo = _climb(r.speed, m, p)
        hi = _climb(r.speed, m, q)
        bounds.append([_entry(r, lo, m), _exit(r, m, hi)])

    # 인접 코너가 겹치면 두 극소점의 중간에서 자른다(원형). 지금의 탐색 창(끝 ≤ 뒤쪽 첫 극대점
    # ≤ 다음 코너 앞쪽 마지막 극대점 ≤ 다음 코너 시작)으로는 겹칠 수 없지만, 규칙을 바꿀 때를 위한
    # 안전장치다.
    for i in range(k):
        j = (i + 1) % k
        shift = r.n if j == 0 else 0
        if bounds[i][1] > bounds[j][0] + shift:
            cut = (mins[i] + mins[j] + shift) // 2
            bounds[i][1] = cut
            bounds[j][0] = cut - shift

    spans = sorted(((s % r.n) / r.n, (e % r.n) / r.n) for s, e in bounds)
    return [CornerSpan(i, s, e) for i, (s, e) in enumerate(spans, start=1)]


def _in_span(pct: FloatArray, start: float, end: float) -> NDArray[np.bool_]:
    """geometry.pct_in_span을 배열에 적용한 것(같은 규칙)."""
    if end - start >= 1.0:
        return np.ones(len(pct), dtype=bool)
    p, s, e = pct % 1.0, start % 1.0, end % 1.0
    if s <= e:
        return (s <= p) & (p < e)
    return (p >= s) | (p < e)


def _clip(zone: SpeakZone, corners: list[CornerSpan]) -> SpeakZone | None:
    """격자 단위로 찾은 구간을 코너의 정확한 경계로 잘라 겹치지 않게 한다."""
    start, end = zone.start_pct, zone.end_pct
    for c in corners:
        if pct_in_span(start, c.start_pct, c.end_pct):
            start = c.end_pct
        if pct_in_span(c.start_pct, start, end):
            end = c.start_pct
    return None if start == end else SpeakZone(start, end)


def derive_speak_zones(
    lap: Lap, corners: list[CornerSpan], track_length_m: float
) -> list[SpeakZone]:
    """코너 밖에서 풀 스로틀·브레이크 0·핸들 곧음이 2.0초 이상 이어지는 구간.

    시작 위치 순서로 돌려준다. 랩 전체가 조건을 만족하면 [SpeakZone(0.0, 1.0)].
    구간의 경계는 코너의 정확한 경계로 잘라 코너와 겹치지 않는다.
    """
    r = _resample(lap, track_length_m)
    if r is None:
        return []
    n = r.n
    lap_slice = slice(n, 2 * n)
    pct = np.arange(n) / n
    in_corner = np.zeros(n, dtype=bool)
    for c in corners:
        in_corner |= _in_span(pct, c.start_pct, c.end_pct)
    ok = (
        (r.throttle[lap_slice] >= FULL_THROTTLE)
        & (r.brake[lap_slice] == 0.0)
        & (np.abs(r.steering[lap_slice]) < STRAIGHT_STEERING)
        & ~in_corner
    )
    if ok.all():
        return [SpeakZone(0.0, 1.0)]
    if not ok.any():
        return []
    seconds = RESAMPLE_M / np.maximum(r.raw_speed[lap_slice], _MIN_SPEED)

    # 조건을 만족하지 않는 지점에서 시작해 한 바퀴 돌며 연속 구간을 찾는다(출발선 넘는 구간 포함).
    origin = int(np.flatnonzero(~ok)[0])
    zones: list[SpeakZone] = []
    run_start: int | None = None
    run_time = 0.0
    for step in range(1, n + 1):
        i = (origin + step) % n
        if ok[i]:
            if run_start is None:
                run_start, run_time = i, 0.0
            run_time += float(seconds[i])
        elif run_start is not None:
            if run_time >= MIN_SPEAK_S and (z := _clip(SpeakZone(run_start / n, i / n), corners)):
                zones.append(z)
            run_start = None
    return sorted(zones, key=lambda z: z.start_pct)
