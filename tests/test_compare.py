from dataclasses import replace
from typing import Any

import pytest

from pitbuddy.analysis.compare import (
    CornerMetrics,
    compare_laps,
    compare_occurrence,
    measure_corner,
    occurrence_samples,
)
from pitbuddy.analysis.laps import Lap, LapSplitter
from pitbuddy.geometry import CornerSpan
from pitbuddy.telemetry.frame import Frame
from tests.synthetic import (
    CORNERS,
    DT,
    TRACK_LENGTH_M,
    V_STRAIGHT,
    SyntheticCorner,
    synthetic_session_frames,
)

L = TRACK_LENGTH_M
SAMPLE_M = V_STRAIGHT * DT  # 직선에서 60Hz 샘플 간격(약 1.16m): 브레이크·스로틀 시작 위치의 양자화


def spans(corners: list[SyntheticCorner]) -> list[CornerSpan]:
    return [CornerSpan(i, c.start_pct, c.end_pct) for i, c in enumerate(corners, start=1)]


SPANS = spans(CORNERS)


def session_laps(laps: list[dict[str, Any]]) -> list[Lap]:
    """합성 세션을 LapSplitter로 나눈 완성 랩들(마지막 랩은 나오지 않는다)."""
    splitter = LapSplitter()
    return [lap for f in synthetic_session_frames(laps) if (lap := splitter.feed(f)) is not None]


def middle_lap(**kwargs: Any) -> Lap:
    """같은 설정 랩 3개 중 2랩(lead_in = 1랩)."""
    return session_laps([kwargs, kwargs, kwargs])[1]


def test_brake_early_detected() -> None:
    ref = middle_lap()
    lap = middle_lap(brake_shift_m={2: -12})
    d = compare_laps(lap, ref, SPANS, L)[1]
    assert d.corner == 2
    assert d.brake_m == pytest.approx(-12, abs=2)
    assert d.loss_s > 0.05


def test_brake_early_only_in_that_corner() -> None:
    deltas = compare_laps(middle_lap(brake_shift_m={2: -12}), middle_lap(), SPANS, L)
    assert [d.corner for d in deltas] == [1, 2, 3]
    for d in (deltas[0], deltas[2]):
        assert d.brake_m == pytest.approx(0, abs=SAMPLE_M)
        assert d.loss_s == pytest.approx(0, abs=0.005)


def test_identical_laps_zero_delta() -> None:
    # 같은 설정의 2랩과 3랩: 세션 시간축에서 샘플 위상이 서로 다르다.
    laps = session_laps([{}, {}, {}, {}])
    deltas = compare_laps(laps[2], laps[1], SPANS, L)
    assert len(deltas) == 3
    for d in deltas:
        assert d.loss_s == pytest.approx(0, abs=0.005)
        assert d.brake_m == pytest.approx(0, abs=SAMPLE_M)
        assert d.throttle_m == pytest.approx(0, abs=SAMPLE_M)
        assert d.min_speed == pytest.approx(0, abs=0.05)


def test_min_speed_delta() -> None:
    d = compare_laps(middle_lap(min_speed_delta_kmh={3: -5}), middle_lap(), SPANS, L)[2]
    assert d.corner == 3
    assert d.min_speed * 3.6 == pytest.approx(-5, abs=1)
    assert d.loss_s > 0


def test_metrics_of_default_corner() -> None:
    lap = middle_lap()
    m = measure_corner(occurrence_samples(lap, SPANS[1]), 2, SPANS[1], 0.30, L)
    assert m is not None
    # 코너 2: 브레이크 1500m(코너 시작), 정점 120km/h, 정점+5m(1625m)에서 가속 시작
    assert m.brake_m == pytest.approx(0, abs=1.5)
    assert m.min_speed * 3.6 == pytest.approx(120, abs=0.5)
    assert m.throttle_m == pytest.approx(125, abs=2)
    assert m.time_in_window > 450 / V_STRAIGHT  # 창 [1350, 1800]m를 직선 속도보다 느리게


def test_no_brake_corner_returns_none() -> None:
    lap = middle_lap()
    coasting = replace(
        lap,
        frames=tuple(replace(f, brake=0.0) for f in lap.frames),
        lead_in=tuple(replace(f, brake=0.0) for f in lap.lead_in),
    )
    m = measure_corner(occurrence_samples(coasting, SPANS[0]), 2, SPANS[0], 0.88, L)
    assert m is not None and m.brake_m is None
    d = compare_laps(coasting, lap, SPANS, L)[0]
    assert d.brake_m is None
    assert d.min_speed == pytest.approx(0, abs=0.05)


def test_previous_corner_end_limits_window() -> None:
    lap = middle_lap()
    samples = occurrence_samples(lap, SPANS[1])
    wide = measure_corner(samples, 2, SPANS[1], 0.30, L)  # 창 시작 = 1500-150 = 1350m
    narrow = measure_corner(samples, 2, SPANS[1], 0.47, L)  # 창 시작 = 직전 코너 끝 1410m
    assert wide is not None and narrow is not None
    assert wide.time_in_window - narrow.time_in_window == pytest.approx(60 / V_STRAIGHT, abs=1e-3)


def test_close_corner_ignores_previous_brake() -> None:
    # 코너 1: 600~720m, 코너 2: 750~900m. 코너 2의 start-150m(600m)는 코너 1 브레이크 지점이지만
    # 탐색 창은 직전 코너 끝(720m)부터다. 코너 1 브레이크만 6m 늦춘다.
    corners = [SyntheticCorner(0.20, 0.24, 90), SyntheticCorner(0.25, 0.30, 120)]
    ref = middle_lap(corners=corners)
    lap = middle_lap(corners=corners, brake_shift_m={1: 6})
    deltas = compare_laps(lap, ref, spans(corners), L)
    assert [d.corner for d in deltas] == [1, 2]
    assert deltas[0].brake_m == pytest.approx(6, abs=1.5)
    d2 = deltas[1]
    assert d2.brake_m == pytest.approx(0, abs=SAMPLE_M)
    assert d2.loss_s == pytest.approx(0, abs=0.005)


def test_dirty_window_returns_none() -> None:
    lap = middle_lap()
    # 코너 2의 창 [1350, 1800]m 안(0.52)에 트랙 이탈 프레임
    dirty = replace(
        lap,
        frames=tuple(
            replace(f, track_surface=0) if 0.52 <= f.lap_dist_pct <= 0.53 else f for f in lap.frames
        ),
    )
    assert measure_corner(occurrence_samples(dirty, SPANS[1]), 2, SPANS[1], 0.30, L) is None
    assert [d.corner for d in compare_laps(dirty, lap, SPANS, L)] == [1, 3]
    assert [d.corner for d in compare_laps(lap, dirty, SPANS, L)] == [1, 3]


def test_off_track_outside_window_has_no_effect() -> None:
    # 합성 off_track은 0.40~0.42(1200~1260m): 어느 코너 창에도 들지 않는다.
    deltas = compare_laps(middle_lap(off_track=True), middle_lap(), SPANS, L)
    assert [d.corner for d in deltas] == [1, 2, 3]


SF = SyntheticCorner(0.985, 0.06, 90)  # 브레이크 2955m, 정점은 출발선 뒤
SF_SPAN = CornerSpan(1, 0.985, 0.06)


def sf_occurrence(laps: list[Lap], entry: int) -> tuple[Frame, ...]:
    """entry 랩에 진입한 출발선 코너의 samples(다음 랩 전체를 next_head로 넘김)."""
    lap = next(lap for lap in laps if lap.number == entry)
    following = next(lap for lap in laps if lap.number == entry + 1)
    return occurrence_samples(lap, SF_SPAN, following.frames)


def test_corner_across_sf_measured_unrolled() -> None:
    # 2랩에 진입한 출발선 코너만 12m 일찍 브레이크
    ref_laps = session_laps([{"corners": [SF]}] * 4)
    laps = session_laps(
        [
            {"corners": [SF]},
            {"corners": [SF], "brake_shift_m": {1: -12}},
            {"corners": [SF]},
            {"corners": [SF]},
        ]
    )
    d = compare_occurrence(
        sf_occurrence(laps, 2), 2, sf_occurrence(ref_laps, 2), 2, SF_SPAN, 0.06, L
    )
    assert d is not None
    assert d.corner == 1
    assert d.brake_m == pytest.approx(-12, abs=2)
    assert d.loss_s > 0.05
    m = measure_corner(sf_occurrence(ref_laps, 2), 2, SF_SPAN, 0.06, L)
    assert m is not None
    assert m.brake_m == pytest.approx(0, abs=1.5)
    # 정점(시작 + 0.4 × 225m = 90m 뒤)은 출발선 너머. 펼친 거리라 한 바퀴(3000m) 차이가 없다.
    assert m.throttle_m == pytest.approx(95, abs=2)


def test_compare_laps_skips_corners_across_sf() -> None:
    laps = session_laps([{"corners": [SF]}] * 4)
    assert compare_laps(laps[2], laps[1], [SF_SPAN], L) == []


def test_sf_corner_entry_lap_chooses_occurrence() -> None:
    # 같은 samples(2랩 + 3랩)라도 entry_lap=3이면 3랩 끝의 진입(창이 samples 밖) → None
    laps = session_laps([{"corners": [SF]}] * 4)
    assert measure_corner(sf_occurrence(laps, 2), 3, SF_SPAN, 0.06, L) is None


def test_sf_window_time_independent_of_earlier_corner() -> None:
    # 앞 코너 브레이크가 바뀌어 랩타임(샘플 위상)이 달라져도,
    # 바뀌지 않은 출발선 코너의 창 시간은 같다(남는 차이는 60Hz 보간 오차 ~5µs).
    corners = [SyntheticCorner(0.20, 0.30, 90), SF]
    sf_span = CornerSpan(2, 0.985, 0.06)
    times: list[float] = []
    for shift in (0.0, -12.0, -7.3):
        laps = session_laps([{"corners": corners, "brake_shift_m": {1: shift}}] * 4)
        samples = occurrence_samples(laps[1], sf_span, laps[2].frames)
        m = measure_corner(samples, 2, sf_span, 0.30, L)
        assert m is not None
        times.append(m.time_in_window)
    assert times[1] == pytest.approx(times[0], abs=1e-5)
    assert times[2] == pytest.approx(times[0], abs=1e-5)


def test_corner_near_start_uses_lead_in() -> None:
    # 시작 0.02(60m): 창 시작 60-150 = -90m는 직전 랩(2910m)
    corners = [SyntheticCorner(0.02, 0.10, 90), SyntheticCorner(0.50, 0.60, 120)]
    near = spans(corners)[0]
    lap = middle_lap(corners=corners)
    m = measure_corner(occurrence_samples(lap, near), 2, near, 0.60, L)
    assert m is not None
    assert m.brake_m == pytest.approx(0, abs=1.5)
    no_lead = replace(lap, lead_in=())
    assert measure_corner(occurrence_samples(no_lead, near), 2, near, 0.60, L) is None
    deltas = compare_laps(
        middle_lap(corners=corners, brake_shift_m={1: -12}), lap, spans(corners), L
    )
    assert [d.corner for d in deltas] == [1, 2]
    assert deltas[0].brake_m == pytest.approx(-12, abs=2)


def test_corner_ending_at_line_measured() -> None:
    # 끝이 1.0에 닿는 코너는 T4가 end≈0.0(end<start)으로 낸다 → 다음 랩 첫 샘플이 있어야 측정된다.
    corners = [SyntheticCorner(0.90, 1.0, 120)]
    span = CornerSpan(1, 0.90, 0.0)
    laps = session_laps([{"corners": corners}] * 4)
    with_head = occurrence_samples(laps[1], span, laps[2].frames)
    assert with_head[-1] == laps[2].frames[0]
    m = measure_corner(with_head, 2, span, 0.0, L)
    assert m is not None
    assert m.brake_m == pytest.approx(0, abs=1.5)
    assert measure_corner(occurrence_samples(laps[1], span), 2, span, 0.0, L) is None
    d = compare_occurrence(with_head, 2, with_head, 2, span, 0.0, L)
    assert d is not None and d.loss_s == 0.0


def test_occurrence_samples_trims_next_head() -> None:
    laps = session_laps([{"corners": [SF]}] * 4)
    lap, nxt = laps[1], laps[2]
    # 출발선 코너: 다음 랩 머리는 코너 끝(0.06)을 처음 넘는 샘플까지
    samples = occurrence_samples(lap, SF_SPAN, nxt.frames)
    head = samples[len(lap.lead_in) + len(lap.frames) :]
    assert head[-1].lap_dist_pct >= 0.06 > head[-2].lap_dist_pct
    assert head == nxt.frames[: len(head)]
    # 랩 안에서 끝나는 코너: 다음 랩 머리는 넣지 않는다
    plain = CornerSpan(1, 0.20, 0.30)
    assert occurrence_samples(lap, plain, nxt.frames) == lap.lead_in + lap.frames


def test_unroll_uses_position_not_lap_counter() -> None:
    # 랩 카운터가 출발선 통과보다 2프레임 늦게, 또는 2프레임 일찍 바뀌어도 결과가 같다.
    laps = session_laps([{"corners": [SF]}] * 4)
    samples = sf_occurrence(laps, 2)
    base = measure_corner(samples, 2, SF_SPAN, 0.06, L)
    cross = next(i for i in range(1, len(samples)) if samples[i].lap > samples[i - 1].lap)

    late = list(samples)
    for i in (cross, cross + 1):
        late[i] = replace(late[i], lap=late[i].lap - 1)
    early = list(samples)
    for i in (cross - 2, cross - 1):
        early[i] = replace(early[i], lap=early[i].lap + 1)

    for variant in (late, early):
        m = measure_corner(variant, 2, SF_SPAN, 0.06, L)
        assert m == base


def test_metrics_type() -> None:
    m = measure_corner(occurrence_samples(middle_lap(), SPANS[0]), 2, SPANS[0], 0.88, L)
    assert isinstance(m, CornerMetrics)


def split_frames(frames: list[Frame]) -> list[Lap]:
    splitter = LapSplitter()
    return [lap for f in frames if (lap := splitter.feed(f)) is not None]


@pytest.mark.parametrize("shift", [-2, 2])
def test_counter_shift_before_split_keeps_sf_measurement(shift: int) -> None:
    # 랩 카운터 2→3 변화가 출발선 통과보다 2프레임 일찍(-2)/늦게(+2) 일어난 원본을
    # LapSplitter로 나눈다.
    # 일찍이면 3랩 머리에 출발선 전 샘플(pct 0.999x)이 들어간다.
    frames = synthetic_session_frames([{"corners": [SF]}] * 4)
    base_laps = split_frames(frames)
    base = measure_corner(sf_occurrence(base_laps, 2), 2, SF_SPAN, 0.06, L)
    assert base is not None

    cross = next(i for i in range(1, len(frames)) if frames[i].lap == 3 and frames[i - 1].lap == 2)
    shifted = list(frames)
    if shift < 0:
        for i in range(cross + shift, cross):
            shifted[i] = replace(shifted[i], lap=3)
    else:
        for i in range(cross, cross + shift):
            shifted[i] = replace(shifted[i], lap=2)
    laps = split_frames(shifted)
    if shift < 0:
        assert laps[2].frames[0].lap_dist_pct > 0.99  # 출발선 전 샘플이 3랩 머리에
    assert measure_corner(sf_occurrence(laps, 2), 2, SF_SPAN, 0.06, L) == base


def test_nan_position_off_track_frame_dirties_window() -> None:
    lap = middle_lap()
    i = next(i for i, f in enumerate(lap.frames) if f.lap_dist_pct >= 0.52)
    frames = list(lap.frames)
    frames[i] = replace(frames[i], lap_dist_pct=float("nan"), track_surface=0)
    dirty = replace(lap, frames=tuple(frames))
    assert measure_corner(occurrence_samples(dirty, SPANS[1]), 2, SPANS[1], 0.30, L) is None
    # 위치만 NaN이고 정상 주행인 프레임은 측정을 막지 않는다.
    frames[i] = replace(frames[i], track_surface=3)
    nan_only = replace(lap, frames=tuple(frames))
    assert measure_corner(occurrence_samples(nan_only, SPANS[1]), 2, SPANS[1], 0.30, L) is not None


def test_throttle_crossing_after_corner_end_is_none() -> None:
    lap = middle_lap()
    k = next(i for i, f in enumerate(lap.frames) if f.lap_dist_pct >= 0.30) - 1
    u0, u1 = lap.frames[k].lap_dist, lap.frames[k + 1].lap_dist
    end_pct = (u0 + 0.1 * (u1 - u0)) / L  # 코너 끝이 두 샘플 사이 앞쪽 10% 지점
    # 정점 뒤부터 샘플 k까지 스로틀 0, k+1부터 1.0 → 0.90 교차는 두 샘플 사이 90% 지점(코너 끝 뒤)
    frames = tuple(
        replace(f, throttle=0.0) if f.lap_dist_pct > 0.24 and i <= k else f
        for i, f in enumerate(lap.frames)
    )
    span = CornerSpan(1, 0.20, end_pct)
    m = measure_corner(occurrence_samples(replace(lap, frames=frames), span), 2, span, 0.88, L)
    assert m is not None
    assert m.throttle_m is None


def test_brake_already_on_at_window_start() -> None:
    # 창 시작 바로 앞 샘플에서 브레이크 1.0(놓는 중), 창 시작의 보간 값 ≥ 0.10 → 시작 = 창 시작
    lap = middle_lap()
    b = next(i for i, f in enumerate(lap.frames) if f.lap_dist_pct >= 1400 / L) - 1
    u0, u1 = lap.frames[b].lap_dist, lap.frames[b + 1].lap_dist
    w_start = u0 + 0.05 * (u1 - u0)
    frames = list(lap.frames)
    frames[b] = replace(frames[b], brake=1.0)
    braking = replace(lap, frames=tuple(frames))
    m = measure_corner(occurrence_samples(braking, SPANS[1]), 2, SPANS[1], w_start / L, L)
    assert m is not None
    assert m.brake_m == pytest.approx(w_start - 1500, abs=1e-6)


def test_nan_speed_ignored_for_apex() -> None:
    lap = middle_lap()
    first_in_corner = next(i for i, f in enumerate(lap.frames) if f.lap_dist_pct >= 0.50)
    frames = list(lap.frames)
    frames[first_in_corner] = replace(frames[first_in_corner], speed=float("nan"))
    m = measure_corner(
        occurrence_samples(replace(lap, frames=tuple(frames)), SPANS[1]), 2, SPANS[1], 0.30, L
    )
    assert m is not None
    assert m.min_speed * 3.6 == pytest.approx(120, abs=0.5)

    all_nan = tuple(
        replace(f, speed=float("nan")) if 0.50 <= f.lap_dist_pct <= 0.60 else f for f in lap.frames
    )
    assert (
        measure_corner(
            occurrence_samples(replace(lap, frames=all_nan), SPANS[1]), 2, SPANS[1], 0.30, L
        )
        is None
    )


def test_corner_end_exactly_on_next_turn_start() -> None:
    # 0.922 → 0.0(끝이 출발선). 2랩은 samples에서 두 번째 바퀴(lead_in이 첫 바퀴).
    # 다음 랩 첫 샘플을 정확히 pct 0.0으로 두면 그 샘플이 코너 끝을 감싸야 한다.
    corners = [SyntheticCorner(0.922, 1.0, 120)]
    span = CornerSpan(1, 0.922, 0.0)
    laps = session_laps([{"corners": corners}] * 4)
    head = (replace(laps[2].frames[0], lap_dist_pct=0.0, lap_dist=0.0), *laps[2].frames[1:])
    samples = occurrence_samples(laps[1], span, head)
    assert samples[-1] == head[0]
    assert measure_corner(samples, 2, span, 0.0, L) is not None


def test_throttle_onset_not_behind_min_speed_point() -> None:
    # 정점 직후 차가 2m 뒤로 밀린 샘플(스로틀 1.0)을 끼워 넣어도, 시작은 정점 앞으로 가지 않는다.
    lap = middle_lap()
    corner = [i for i, f in enumerate(lap.frames) if 0.50 <= f.lap_dist_pct <= 0.60]
    apex = min(corner, key=lambda i: lap.frames[i].speed)
    a, b = lap.frames[apex], lap.frames[apex + 1]
    back = replace(
        a,
        session_time=(a.session_time + b.session_time) / 2,
        lap_dist_pct=a.lap_dist_pct - 2 / L,
        lap_dist=a.lap_dist - 2,
        throttle=1.0,
        speed=a.speed + 0.1,
    )
    frames = (*lap.frames[: apex + 1], back, *lap.frames[apex + 1 :])
    m = measure_corner(
        occurrence_samples(replace(lap, frames=frames), SPANS[1]), 2, SPANS[1], 0.30, L
    )
    assert m is not None
    assert m.throttle_m == pytest.approx(125, abs=2)


def test_non_finite_value_at_search_start_ignored() -> None:
    # 창 시작이 정확히 샘플 b 위치이고 그 샘플의 브레이크가 inf
    # → 무시하고 실제 브레이크(1500m)를 찾는다.
    lap = middle_lap()
    b = next(i for i, f in enumerate(lap.frames) if f.lap_dist_pct >= 1400 / L)
    frames = list(lap.frames)
    frames[b] = replace(frames[b], brake=float("inf"))
    prev_end = frames[b].lap_dist_pct
    m = measure_corner(
        occurrence_samples(replace(lap, frames=tuple(frames)), SPANS[1]), 2, SPANS[1], prev_end, L
    )
    assert m is not None
    assert m.brake_m == pytest.approx(0, abs=SAMPLE_M)


def test_window_inside_one_sample_gap() -> None:
    # 창 [a + 0.2·간격, b]가 샘플 a와 b 사이에 들어가고 코너 끝이 정확히 샘플 b → 측정된다.
    lap = middle_lap()
    a = next(i for i, f in enumerate(lap.frames) if f.lap_dist_pct >= 1400 / L) - 1
    fa, fb = lap.frames[a], lap.frames[a + 1]
    gap = fb.lap_dist_pct - fa.lap_dist_pct
    span = CornerSpan(1, fa.lap_dist_pct + 0.3 * gap, fb.lap_dist_pct)
    prev_end = fa.lap_dist_pct + 0.2 * gap
    m = measure_corner(occurrence_samples(lap, span), 2, span, prev_end, L)
    assert m is not None
    assert m.min_speed == fb.speed
    assert m.time_in_window == pytest.approx(0.8 * (fb.session_time - fa.session_time), abs=1e-9)


def test_flat_out_corner_has_no_throttle_onset() -> None:
    # 정점에서 이미 스로틀 1.0이고 계속 유지 → 실제 교차가 없으므로 throttle_m은 None.
    lap = middle_lap()
    flat = tuple(
        replace(f, throttle=1.0) if 0.50 <= f.lap_dist_pct <= 0.60 else f for f in lap.frames
    )
    m = measure_corner(
        occurrence_samples(replace(lap, frames=flat), SPANS[1]), 2, SPANS[1], 0.30, L
    )
    assert m is not None
    assert m.throttle_m is None
    assert m.brake_m == pytest.approx(0, abs=SAMPLE_M)  # 브레이크는 그대로


def test_throttle_lift_after_apex_then_reapply_is_onset() -> None:
    # 정점에서 1.0 → 놓았다가(0.2) 다시 1.0 → 다시 밟은 교차가 시작.
    lap = middle_lap()
    corner = [i for i, f in enumerate(lap.frames) if 0.50 <= f.lap_dist_pct <= 0.60]
    apex = min(corner, key=lambda i: lap.frames[i].speed)
    apex_m = lap.frames[apex].lap_dist - 1500
    frames = tuple(
        replace(f, throttle=1.0)
        if i == apex
        else replace(f, throttle=0.2)
        if apex < i and f.lap_dist - 1500 < apex_m + 30
        else replace(f, throttle=1.0)
        if apex < i and f.lap_dist_pct <= 0.60
        else f
        for i, f in enumerate(lap.frames)
    )
    m = measure_corner(
        occurrence_samples(replace(lap, frames=frames), SPANS[1]), 2, SPANS[1], 0.30, L
    )
    assert m is not None
    assert m.throttle_m == pytest.approx(apex_m + 30, abs=SAMPLE_M)


def test_crossing_lap_time_ignores_sample_phase() -> None:
    # 같은 주행의 2·3랩: 마지막−첫 프레임은 샘플 위상에 따라 한 틱까지 다르지만,
    # 보간한 출발선 통과 시각의 차는 거의 같다.
    from pitbuddy.analysis.compare import crossing_lap_time

    five = session_laps([{}, {}, {}, {}, {}])
    t2 = crossing_lap_time(five[1], five[2].frames)
    t3 = crossing_lap_time(five[2], five[3].frames)
    assert t2 is not None and t3 is not None
    assert abs(t3 - t2) < 1e-4
    assert 47.7 < t2 < 47.85


def test_crossing_lap_time_needs_both_crossings() -> None:
    from pitbuddy.analysis.compare import crossing_lap_time

    laps = session_laps([{}, {}, {}, {}])
    assert crossing_lap_time(laps[1], ()) is None  # 다음 랩 첫 샘플이 없으면 끝 통과를 모른다
    assert crossing_lap_time(replace(laps[1], lead_in=()), laps[2].frames) is None
    # 다음 랩 첫 샘플 하나면 충분하다
    assert crossing_lap_time(laps[1], laps[2].frames[:1]) == crossing_lap_time(
        laps[1], laps[2].frames
    )


def test_crossing_lap_time_with_counter_skew() -> None:
    # 랩 카운터가 출발선보다 2프레임 늦게 바뀌어도(통과 뒤 샘플이 이 랩에 남음) 같은 값.
    from pitbuddy.analysis.compare import crossing_lap_time

    frames = synthetic_session_frames([{}, {}, {}, {}])
    base = split_frames(frames)
    cross = next(i for i in range(1, len(frames)) if frames[i].lap == 3 and frames[i - 1].lap == 2)
    late = list(frames)
    for i in (cross, cross + 1):
        late[i] = replace(late[i], lap=2)
    skewed = split_frames(late)
    assert crossing_lap_time(skewed[1], skewed[2].frames) == pytest.approx(
        crossing_lap_time(base[1], base[2].frames), abs=1e-9
    )


def test_brake_at_window_start_flag() -> None:
    lap = middle_lap()
    normal = measure_corner(occurrence_samples(lap, SPANS[1]), 2, SPANS[1], 0.30, L)
    assert normal is not None and normal.brake_at_window_start is False
    braking = tuple(replace(f, brake=1.0) if 1340 <= f.lap_dist <= 1500 else f for f in lap.frames)
    m = measure_corner(
        occurrence_samples(replace(lap, frames=braking), SPANS[1]), 2, SPANS[1], 0.30, L
    )
    assert m is not None and m.brake_at_window_start is True
    assert m.brake_m == pytest.approx(-150, abs=1e-6)
    d = compare_laps(replace(lap, frames=braking), lap, SPANS, L)[1]
    assert d.brake_clamped is True
    assert compare_laps(lap, lap, SPANS, L)[1].brake_clamped is False


def test_corner_end_tracker_uses_unrolled_position() -> None:
    from pitbuddy.analysis.compare import corner_end_tracker

    laps = session_laps([{"corners": [SF]}] * 4)
    found = corner_end_tracker(laps[1], SF_SPAN)
    assert found is not None
    tracker, end = found
    # 다음 랩 프레임을 넣으며 끝(0.06)을 처음 지나는 프레임을 찾는다
    passed = next(
        f for f in laps[2].frames if (p := tracker.update(f.lap_dist_pct)) is not None and p >= end
    )
    assert passed.lap_dist_pct >= 0.06
    assert passed == next(f for f in laps[2].frames if f.lap_dist_pct >= 0.06)


def test_non_finite_throttle_at_apex_does_not_arm() -> None:
    # 정점 샘플의 스로틀이 NaN이고 그 뒤로 계속 1.0 → 0.90 아래 값을 본 적이 없으므로 교차 없음.
    lap = middle_lap()
    corner = [i for i, f in enumerate(lap.frames) if 0.50 <= f.lap_dist_pct <= 0.60]
    apex = min(corner, key=lambda i: lap.frames[i].speed)
    frames = tuple(
        replace(f, throttle=float("nan"))
        if i == apex
        else replace(f, throttle=1.0)
        if i in corner and i > apex
        else f
        for i, f in enumerate(lap.frames)
    )
    m = measure_corner(
        occurrence_samples(replace(lap, frames=frames), SPANS[1]), 2, SPANS[1], 0.30, L
    )
    assert m is not None
    assert m.throttle_m is None


def test_unrolled_reuse_matches_fresh_measurement() -> None:
    # 랩을 한 번 펼쳐 모든 코너에 재사용해도(Unrolled, 묶음별 배열 재사용, 이분 탐색) 코너마다 새로
    # 펼쳐 잰 것과 정확히 같아야 한다. 위치가 NaN인 샘플과 잠깐 뒤로 가는 샘플을 섞는다.
    from pitbuddy.analysis.compare import Unrolled, lap_samples, line_tracker

    laps = session_laps([{}, {"brake_shift_m": {2: -12}}, {}])
    lap = laps[1]
    frames = list(lap.frames)
    k = next(i for i, f in enumerate(frames) if f.lap_dist_pct >= 0.45)
    frames[k] = replace(frames[k], lap_dist_pct=float("nan"))
    frames[k + 5] = replace(frames[k + 5], lap_dist_pct=frames[k + 2].lap_dist_pct)  # 뒤로
    lap = replace(lap, frames=tuple(frames))
    shared = lap_samples(lap, L)
    for span in SPANS:
        fresh = measure_corner(occurrence_samples(lap, span), lap.number, span, 0.0, L)
        reused = measure_corner(shared.samples, lap.number, span, 0.0, L, unrolled=shared)
        assert reused == fresh
    other = Unrolled(shared.samples, L)  # 묶음 정보 없이 펼친 것도 같다
    assert other.track(1.0).pos == shared.track(1.0).pos
    a, b = line_tracker(lap), line_tracker(lap, unrolled=shared)
    assert a is not None and b is not None
    assert (a[0].turn, a[1]) == (b[0].turn, b[1])
