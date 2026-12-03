import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from pitbuddy.analysis.corners import derive_speak_zones, segment_corners
from pitbuddy.analysis.laps import Lap, LapSplitter
from pitbuddy.geometry import CornerSpan, SpeakZone, pct_in_span
from pitbuddy.telemetry.frame import Frame
from tests.synthetic import TRACK_LENGTH_M, SyntheticCorner, synthetic_session_frames

L = TRACK_LENGTH_M
M = 1 / L  # 1m를 pct로


def middle_lap(**kwargs: Any) -> Lap:
    """같은 설정의 랩 3개 중 가운데(2랩). 출발선 앞뒤가 이웃 랩과 이어진다."""
    splitter = LapSplitter()
    laps = [
        lap
        for f in synthetic_session_frames([kwargs, kwargs, kwargs])
        if (lap := splitter.feed(f)) is not None
    ]
    assert laps[1].number == 2
    return laps[1]


def overlaps(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    return pct_in_span(a_start, b_start, b_end) or pct_in_span(b_start, a_start, a_end)


def min_speed_pct(lap: Lap, span: CornerSpan) -> float:
    inside = [f for f in lap.frames if pct_in_span(f.lap_dist_pct, span.start_pct, span.end_pct)]
    return min(inside, key=lambda f: f.speed).lap_dist_pct


def test_segments_three_synthetic_corners() -> None:
    lap = middle_lap()
    corners = segment_corners(lap, L)
    assert [c.number for c in corners] == [1, 2, 3]
    # 합성 브레이크 시작 = 코너 start_pct (600, 1500, 2400m)
    for c, brake_m in zip(corners, [600.0, 1500.0, 2400.0], strict=True):
        assert c.start_pct * TRACK_LENGTH_M == pytest.approx(brake_m, abs=5.0)
        assert pct_in_span(min_speed_pct(lap, c), c.start_pct, c.end_pct)


def test_full_throttle_while_steering_is_corner() -> None:
    # 합성 코너 1은 정점+5m(725m)부터 풀 스로틀이지만 900m(0.30)까지 핸들을 꺾는다.
    lap = middle_lap()
    c1 = segment_corners(lap, L)[0]
    assert c1.end_pct >= 0.30 - 1 * M
    assert c1.end_pct <= 0.30 + 10 * M
    for z in derive_speak_zones(lap, segment_corners(lap, L), L):
        assert not pct_in_span(z.start_pct, c1.start_pct, 0.30)


def test_partial_throttle_exit_falls_back() -> None:
    # 코너 1 탈출을 스로틀 0.9로(코너 끝 뒤 100m, 즉 1000m까지 유지). 속도는 900m에서 직선 속도.
    lap = middle_lap(exit_throttle={1: 0.9})
    c1 = segment_corners(lap, L)[0]
    # 풀 스로틀이 처음 성립하는 1000m가 아니라 다음 속도 극대점(약 900m, 평활 지연 포함).
    assert 900.0 - 1 <= c1.end_pct * TRACK_LENGTH_M <= 915.0


def test_no_brake_corner_starts_at_speed_drop() -> None:
    frames = middle_lap().frames
    lap = replace(middle_lap(), frames=tuple(replace(f, brake=0.0) for f in frames))
    c1 = segment_corners(lap, L)[0]
    # 브레이크 없이 속도가 직전 극대점보다 3% 떨어지는 지점(감속 17.5m/s²로 약 8m 뒤 + 평활).
    assert 600.0 <= c1.start_pct * TRACK_LENGTH_M <= 625.0


def test_straight_only_lap_has_no_corners() -> None:
    lap = middle_lap(corners=[])
    assert segment_corners(lap, L) == []
    assert derive_speak_zones(lap, [], L) == [SpeakZone(0.0, 1.0)]


def test_corners_leave_straights() -> None:
    lap = middle_lap()
    corners = segment_corners(lap, L)
    zones = derive_speak_zones(lap, corners, L)
    assert len(zones) == 3
    # 직선 3개: 코너 1 끝(900m)~코너 2 브레이크(1500m), 1800~2400m, 2640~600m(출발선 넘음)
    expected = [(900.0, 1500.0), (1800.0, 2400.0), (2640.0, 600.0)]
    for z, (start_m, end_m) in zip(zones, expected, strict=True):
        assert z.start_pct * TRACK_LENGTH_M == pytest.approx(start_m, abs=10.0)
        assert z.end_pct * TRACK_LENGTH_M == pytest.approx(end_m, abs=10.0)
    assert zones[2].end_pct < zones[2].start_pct


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"brake_shift_m": {1: -30, 2: 20}},
        {"corners": [SyntheticCorner(0.985, 0.06, 90), SyntheticCorner(0.40, 0.50, 120)]},
        {"exit_throttle": {2: 0.9}},
    ],
)
def test_speak_zones_avoid_corners(kwargs: dict[str, Any]) -> None:
    lap = middle_lap(**kwargs)
    corners = segment_corners(lap, L)
    zones = derive_speak_zones(lap, corners, L)
    assert zones
    for z in zones:
        for c in corners:
            assert not overlaps(z.start_pct, z.end_pct, c.start_pct, c.end_pct)


def test_short_straight_is_not_speak_zone() -> None:
    # 코너 1 끝(900m)과 코너 2 브레이크(990m) 사이 90m ≈ 1.3초 < 2.0초 → 발화 구간 아님.
    corners = [SyntheticCorner(0.20, 0.30, 90), SyntheticCorner(0.33, 0.40, 120)]
    lap = middle_lap(corners=corners)
    spans = segment_corners(lap, L)
    assert len(spans) == 2
    zones = derive_speak_zones(lap, spans, L)
    assert len(zones) == 1
    assert zones[0].start_pct * TRACK_LENGTH_M == pytest.approx(1200.0, abs=10.0)
    assert zones[0].end_pct * TRACK_LENGTH_M == pytest.approx(600.0, abs=10.0)


def test_close_corners_do_not_overlap() -> None:
    corners = [SyntheticCorner(0.20, 0.30, 90), SyntheticCorner(0.305, 0.40, 90)]
    spans = segment_corners(middle_lap(corners=corners), L)
    assert len(spans) == 2
    assert spans[0].end_pct <= spans[1].start_pct
    assert spans[1].start_pct * TRACK_LENGTH_M == pytest.approx(915.0, abs=5.0)


def test_corner_across_sf_line() -> None:
    # 브레이크 0.985(2955m), 정점은 출발선 뒤(0.015), 조향 끝 0.06(180m)
    lap = middle_lap(corners=[SyntheticCorner(0.985, 0.06, 90)])
    corners = segment_corners(lap, L)
    assert len(corners) == 1
    c = corners[0]
    assert c.number == 1 and c.end_pct < c.start_pct
    assert c.start_pct == pytest.approx(0.985, abs=5 * M)
    assert 0.06 - 1 * M <= c.end_pct <= 0.06 + 10 * M


def test_sf_corner_numbered_by_start() -> None:
    corners = [
        SyntheticCorner(0.20, 0.30, 90),
        SyntheticCorner(0.50, 0.60, 120),
        SyntheticCorner(0.985, 0.06, 90),
    ]
    spans = segment_corners(middle_lap(corners=corners), L)
    assert [c.number for c in spans] == [1, 2, 3]
    assert spans[2].start_pct == pytest.approx(0.985, abs=5 * M)
    assert spans[2].end_pct < spans[2].start_pct


def test_corner_ending_at_line() -> None:
    # 조향이 정확히 출발선(1.0)에서 끝나는 코너 → end는 0.0 근처(end < start)이고 랩 끝까지 덮는다.
    lap = middle_lap(corners=[SyntheticCorner(0.90, 1.0, 120)])
    corners = segment_corners(lap, L)
    assert len(corners) == 1
    c = corners[0]
    assert c.start_pct == pytest.approx(0.90, abs=5 * M)
    assert 0.0 <= c.end_pct <= 10 * M
    assert pct_in_span(lap.frames[-1].lap_dist_pct, c.start_pct, c.end_pct)
    assert not pct_in_span(0.5, c.start_pct, c.end_pct)


def test_segment_is_deterministic() -> None:
    lap = middle_lap()
    assert segment_corners(lap, L) == segment_corners(lap, L)


def profile_lap(
    knots: list[tuple[float, float]], brake: float = 0.0, throttle: float | None = None
) -> Lap:
    """(거리 m, 속도 m/s) 꺾은선 속도로 만든 랩. 조향 0, 브레이크는 상수.

    스로틀은 throttle을 주면 그 상수, 아니면 최고 속도 미만에서 0.5(부분 스로틀), 최고 속도에서 1.0.
    """
    d = np.arange(0.0, L, 0.5)
    v = np.interp(d, [k[0] for k in knots], [k[1] for k in knots])
    top = max(k[1] for k in knots)
    t = np.concatenate([[0.0], np.cumsum(0.5 / v[:-1])])
    frames = tuple(
        Frame(
            session_time=float(t[i]),
            lap=2,
            lap_dist=float(d[i]),
            lap_dist_pct=float(d[i] / L),
            speed=float(v[i]),
            throttle=throttle if throttle is not None else (1.0 if v[i] >= top - 1e-9 else 0.5),
            brake=brake,
            steering=0.0,
            gear=4,
            fuel_level=10.0,
            on_pit_road=False,
        )
        for i in range(len(d))
    )
    return Lap(2, frames, float(t[-1]), True, None, ())


def test_brakeless_entry_starts_at_adjacent_speed_max() -> None:
    # 70m/s 직선 → 얕은 감속(66.5, 코너 아님) → 가까운 극대점 67.5(1200~1300m) → 브레이크 없는 코너
    # (1500m에서 40m/s). 시작은 가장 높은 극대점(70, 900m) 기준이 아니라 가까운 극대점 기준 3% 감속.
    lap = profile_lap(
        [
            (0, 70),
            (900, 70),
            (1050, 66.5),
            (1200, 67.5),
            (1300, 67.5),
            (1500, 40),
            (1800, 70),
            (L, 70),
        ]
    )
    corners = segment_corners(lap, L)
    assert len(corners) == 1
    # 67.5 → 65.475m/s: 1300m에서 감속 0.1375(m/s)/m로 약 15m 뒤
    assert 1300.0 <= corners[0].start_pct * L <= 1325.0


def test_brakeless_shallow_corner_starts_at_deceleration_onset() -> None:
    # 85 → 82.6m/s(2.8%, 3%에 못 미침). 시작 = 감속이 시작되는 극대점(1300m, 평활로 약 7m 앞당겨짐).
    lap = profile_lap([(0, 85), (1300, 85), (1500, 82.6), (1700, 85), (L, 85)])
    corners = segment_corners(lap, L)
    assert len(corners) == 1
    c = corners[0]
    assert 1285.0 <= c.start_pct * L <= 1305.0
    assert pct_in_span(1500 / L, c.start_pct, c.end_pct)


def test_non_finite_samples_skipped() -> None:
    lap = middle_lap()
    frames = list(lap.frames)
    frames[100] = replace(frames[100], lap_dist_pct=math.nan, lap_dist=math.nan)
    frames[200] = replace(frames[200], speed=math.inf)
    dirty = replace(lap, frames=tuple(frames))
    assert segment_corners(dirty, L) == segment_corners(lap, L)
    assert derive_speak_zones(dirty, segment_corners(lap, L), L)


def test_invalid_track_length_gives_nothing() -> None:
    lap = middle_lap()
    assert segment_corners(lap, 0.0) == []
    assert segment_corners(lap, math.nan) == []
    assert derive_speak_zones(lap, [], math.nan) == []


def test_speak_zone_clipped_to_exact_corner_start() -> None:
    # 코너 시작 0.2001은 1m 격자(0.2000, 0.20033) 사이 → 구간 끝을 코너 시작에 정확히 맞춘다.
    lap = middle_lap(corners=[])
    corner = CornerSpan(1, 0.2001, 0.3001)
    zones = derive_speak_zones(lap, [corner], L)
    assert len(zones) == 1
    z = zones[0]
    assert z.end_pct == pytest.approx(0.2001, abs=1e-12)
    assert 0.3001 <= z.start_pct <= 0.3001 + 2 * M
    assert not overlaps(z.start_pct, z.end_pct, corner.start_pct, corner.end_pct)


def test_span_contains_minimum_when_exit_conditions_hold_at_minimum() -> None:
    # 최저속 지점(1500m)에서 이미 풀 스로틀·핸들 곧음 → 끝은 최저속 지점 뒤여야 구간에 포함된다.
    lap = profile_lap([(0, 70), (1300, 70), (1500, 40), (1700, 70), (L, 70)], throttle=1.0)
    corners = segment_corners(lap, L)
    assert len(corners) == 1
    c = corners[0]
    assert pct_in_span(1500 / L, c.start_pct, c.end_pct)
    assert c.end_pct * L == pytest.approx(1501.0, abs=0.5)
