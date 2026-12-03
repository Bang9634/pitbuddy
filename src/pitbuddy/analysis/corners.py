"""랩 하나에서 코너 구간과 말해도 되는 구간(직선)을 자동으로 찾는다.

트랙은 원형이므로 1m 간격으로 재표본화한 랩을 세 번 이어 붙이고(가운데가 이 랩),
평활·극값·경계 탐색을 모두 그 배열에서 한다. 그래서 출발선을 넘는 코너도 한 덩어리로 잡힌다.
"""

from dataclasses import dataclass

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
MAX_PLATEAU_TOL = 0.05  # m/s. 극대점 높이와 이만큼 차이 나는 구간은 같은 극대점으로 본다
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


def _track_length(lap: Lap) -> float:
    ratios = [f.lap_dist / f.lap_dist_pct for f in lap.frames if f.lap_dist_pct > 0.05]
    return float(np.median(ratios)) if ratios else 0.0


def _resample(lap: Lap) -> _Resampled | None:
    length = _track_length(lap)
    n = round(length / RESAMPLE_M)
    if n < 3 * SMOOTH_M or len(lap.frames) < 2:
        return None
    frames = sorted(lap.frames, key=lambda f: f.lap_dist_pct % 1.0)
    pct = np.array([f.lap_dist_pct % 1.0 for f in frames])
    grid = np.arange(n) / n

    def channel(values: list[float]) -> FloatArray:
        one = np.interp(grid, pct, np.array(values), period=1.0)
        return np.tile(one, 3)

    raw_speed = channel([f.speed for f in frames])
    kernel = np.ones(SMOOTH_M) / SMOOTH_M
    # 세 번 이어 붙였으므로 가운데 랩의 평활은 출발선을 넘어 원형으로 계산된다.
    speed: FloatArray = np.convolve(raw_speed, kernel, mode="same")
    return _Resampled(
        n=n,
        speed=speed,
        raw_speed=raw_speed,
        brake=channel([f.brake for f in frames]),
        throttle=channel([f.throttle for f in frames]),
        steering=channel([f.steering for f in frames]),
    )


def _minima(r: _Resampled) -> list[int]:
    """가운데 랩의 속도 극소점(세 배 배열 인덱스), 오름차순."""
    peaks, _ = find_peaks(-r.speed, prominence=MIN_PROMINENCE)
    return [int(p) for p in peaks if r.n <= p < 2 * r.n]


def _max_between(r: _Resampled, a: int, b: int) -> tuple[int, int]:
    """두 극소점 a < b 사이 속도 극대점의 (처음, 마지막) 인덱스. 평평한 극대점은 구간으로 본다."""
    seg = r.speed[a : b + 1]
    top = np.flatnonzero(seg >= seg.max() - MAX_PLATEAU_TOL)
    return a + int(top[0]), a + int(top[-1])


def _entry(r: _Resampled, lo: int, minimum: int) -> int:
    """[lo, minimum]에서 마지막으로 브레이크를 밟기 시작한 지점. 없으면 3% 감속 지점."""
    on = r.brake[lo : minimum + 1] >= BRAKE_ON
    starts = np.flatnonzero(on & ~np.concatenate([[False], on[:-1]]))
    if starts.size:
        return lo + int(starts[-1])
    ref = r.speed[lo]
    still_fast = np.flatnonzero(r.speed[lo : minimum + 1] >= (1 - SPEED_DROP) * ref)
    return lo + int(still_fast[-1])


def _exit(r: _Resampled, minimum: int, hi: int) -> int:
    """[minimum, hi]에서 풀 스로틀이고 핸들이 곧은 첫 지점. 없으면 hi(다음 속도 극대점)."""
    window = slice(minimum, hi + 1)
    ok = (r.throttle[window] >= FULL_THROTTLE) & (np.abs(r.steering[window]) < STRAIGHT_STEERING)
    hits = np.flatnonzero(ok)
    return minimum + int(hits[0]) if hits.size else hi


def segment_corners(lap: Lap) -> list[CornerSpan]:
    """랩의 속도 극소점마다 코너 하나. 번호는 시작 위치(lap_dist) 순서로 1부터."""
    r = _resample(lap)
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
        _, falling = _max_between(r, p, m)
        rising, _ = _max_between(r, m, q)
        bounds.append([_entry(r, falling, m), _exit(r, m, rising)])

    # 인접 코너가 겹치면 두 극소점의 중간에서 자른다(원형). 지금의 탐색 창(끝 ≤ 다음 극대점의
    # 처음 ≤ 다음 코너 탐색 시작)으로는 겹칠 수 없지만, 규칙을 바꿀 때를 위한 안전장치다.
    for i in range(k):
        j = (i + 1) % k
        shift = r.n if j == 0 else 0
        if bounds[i][1] > bounds[j][0] + shift:
            cut = (mins[i] + mins[j] + shift) // 2
            bounds[i][1] = cut
            bounds[j][0] = cut - shift

    spans = sorted(((s % r.n) / r.n, (e % r.n) / r.n) for s, e in bounds)
    return [CornerSpan(i, s, e) for i, (s, e) in enumerate(spans, start=1)]


def derive_speak_zones(lap: Lap, corners: list[CornerSpan]) -> list[SpeakZone]:
    """코너 밖에서 풀 스로틀·브레이크 0·핸들 곧음이 2.0초 이상 이어지는 구간.

    시작 위치 순서로 돌려준다. 랩 전체가 조건을 만족하면 [SpeakZone(0.0, 1.0)].
    """
    r = _resample(lap)
    if r is None:
        return []
    n = r.n
    lap_slice = slice(n, 2 * n)
    pct = np.arange(n) / n
    in_corner = np.array(
        [any(pct_in_span(float(p), c.start_pct, c.end_pct) for c in corners) for p in pct]
    )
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
            if run_time >= MIN_SPEAK_S:
                zones.append(SpeakZone(run_start / n, i / n))
            run_start = None
    return sorted(zones, key=lambda z: z.start_pct)
