from dataclasses import replace
from typing import Any

import pytest

from pitbuddy.analysis.corners import derive_speak_zones, segment_corners
from pitbuddy.analysis.laps import Lap, LapSplitter
from pitbuddy.geometry import CornerSpan, SpeakZone, pct_in_span
from tests.synthetic import TRACK_LENGTH_M, SyntheticCorner, synthetic_session_frames

M = 1 / TRACK_LENGTH_M  # 1m를 pct로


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
    corners = segment_corners(lap)
    assert [c.number for c in corners] == [1, 2, 3]
    # 합성 브레이크 시작 = 코너 start_pct (600, 1500, 2400m)
    for c, brake_m in zip(corners, [600.0, 1500.0, 2400.0], strict=True):
        assert c.start_pct * TRACK_LENGTH_M == pytest.approx(brake_m, abs=5.0)
        assert pct_in_span(min_speed_pct(lap, c), c.start_pct, c.end_pct)


def test_full_throttle_while_steering_is_corner() -> None:
    # 합성 코너 1은 정점+5m(725m)부터 풀 스로틀이지만 900m(0.30)까지 핸들을 꺾는다.
    lap = middle_lap()
    c1 = segment_corners(lap)[0]
    assert c1.end_pct >= 0.30 - 1 * M
    assert c1.end_pct <= 0.30 + 10 * M
    for z in derive_speak_zones(lap, segment_corners(lap)):
        assert not pct_in_span(z.start_pct, c1.start_pct, 0.30)


def test_partial_throttle_exit_falls_back() -> None:
    # 코너 1 탈출을 스로틀 0.9로(코너 끝 뒤 100m, 즉 1000m까지 유지). 속도는 900m에서 직선 속도.
    lap = middle_lap(exit_throttle={1: 0.9})
    c1 = segment_corners(lap)[0]
    # 풀 스로틀이 처음 성립하는 1000m가 아니라 다음 속도 극대점(약 900m, 평활 지연 포함).
    assert 900.0 - 1 <= c1.end_pct * TRACK_LENGTH_M <= 915.0


def test_no_brake_corner_starts_at_speed_drop() -> None:
    frames = middle_lap().frames
    lap = replace(middle_lap(), frames=tuple(replace(f, brake=0.0) for f in frames))
    c1 = segment_corners(lap)[0]
    # 브레이크 없이 속도가 직전 극대점보다 3% 떨어지는 지점(감속 17.5m/s²로 약 8m 뒤 + 평활).
    assert 600.0 <= c1.start_pct * TRACK_LENGTH_M <= 625.0


def test_straight_only_lap_has_no_corners() -> None:
    lap = middle_lap(corners=[])
    assert segment_corners(lap) == []
    assert derive_speak_zones(lap, []) == [SpeakZone(0.0, 1.0)]


def test_corners_leave_straights() -> None:
    lap = middle_lap()
    corners = segment_corners(lap)
    zones = derive_speak_zones(lap, corners)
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
    corners = segment_corners(lap)
    zones = derive_speak_zones(lap, corners)
    assert zones
    for z in zones:
        for c in corners:
            assert not overlaps(z.start_pct, z.end_pct, c.start_pct, c.end_pct)


def test_short_straight_is_not_speak_zone() -> None:
    # 코너 1 끝(900m)과 코너 2 브레이크(990m) 사이 90m ≈ 1.3초 < 2.0초 → 발화 구간 아님.
    corners = [SyntheticCorner(0.20, 0.30, 90), SyntheticCorner(0.33, 0.40, 120)]
    lap = middle_lap(corners=corners)
    spans = segment_corners(lap)
    assert len(spans) == 2
    zones = derive_speak_zones(lap, spans)
    assert len(zones) == 1
    assert zones[0].start_pct * TRACK_LENGTH_M == pytest.approx(1200.0, abs=10.0)
    assert zones[0].end_pct * TRACK_LENGTH_M == pytest.approx(600.0, abs=10.0)


def test_close_corners_do_not_overlap() -> None:
    corners = [SyntheticCorner(0.20, 0.30, 90), SyntheticCorner(0.305, 0.40, 90)]
    spans = segment_corners(middle_lap(corners=corners))
    assert len(spans) == 2
    assert spans[0].end_pct <= spans[1].start_pct
    assert spans[1].start_pct * TRACK_LENGTH_M == pytest.approx(915.0, abs=5.0)


def test_corner_across_sf_line() -> None:
    # 브레이크 0.985(2955m), 정점은 출발선 뒤(0.015), 조향 끝 0.06(180m)
    lap = middle_lap(corners=[SyntheticCorner(0.985, 0.06, 90)])
    corners = segment_corners(lap)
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
    spans = segment_corners(middle_lap(corners=corners))
    assert [c.number for c in spans] == [1, 2, 3]
    assert spans[2].start_pct == pytest.approx(0.985, abs=5 * M)
    assert spans[2].end_pct < spans[2].start_pct


def test_corner_ending_at_line() -> None:
    # 조향이 정확히 출발선(1.0)에서 끝나는 코너 → end는 0.0 근처(end < start)이고 랩 끝까지 덮는다.
    lap = middle_lap(corners=[SyntheticCorner(0.90, 1.0, 120)])
    corners = segment_corners(lap)
    assert len(corners) == 1
    c = corners[0]
    assert c.start_pct == pytest.approx(0.90, abs=5 * M)
    assert 0.0 <= c.end_pct <= 10 * M
    assert pct_in_span(lap.frames[-1].lap_dist_pct, c.start_pct, c.end_pct)
    assert not pct_in_span(0.5, c.start_pct, c.end_pct)


def test_segment_is_deterministic() -> None:
    lap = middle_lap()
    assert segment_corners(lap) == segment_corners(lap)
