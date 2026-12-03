from dataclasses import replace

from pitbuddy.telemetry.align import LapAligner
from pitbuddy.telemetry.frame import Frame
from tests.synthetic import synthetic_session_frames


def _shift_counter(frames: list[Frame], boundary_lap: int, shift: int) -> list[Frame]:
    """boundary_lap이 시작되는 랩 카운터 변화를 shift 프레임만큼 옮긴다(음수 = 일찍)."""
    i = next(k for k, f in enumerate(frames) if f.lap == boundary_lap)
    out = list(frames)
    if shift < 0:
        for k in range(i + shift, i):
            out[k] = replace(out[k], lap=boundary_lap)
    else:
        for k in range(i, i + shift):
            out[k] = replace(out[k], lap=boundary_lap - 1)
    return out


def _aligned(frames: list[Frame]) -> list[Frame]:
    aligner = LapAligner()
    return [aligner.align(f) for f in frames]


def test_normal_session_unchanged() -> None:
    frames = synthetic_session_frames([{}, {}, {}])
    assert _aligned(frames) == frames


def test_counter_early_or_late_is_realigned() -> None:
    frames = synthetic_session_frames([{}, {}, {}])
    for shift in (-3, -1, 1, 3):
        assert _aligned(_shift_counter(frames, 2, shift)) == frames, shift


def test_reset_passes_through() -> None:
    frames = synthetic_session_frames([{}, {}, {}])
    reset = [replace(f, lap=1) if f.lap == 3 else f for f in frames]  # 3랩이 1로 리셋
    assert [f.lap for f in _aligned(reset)] == [f.lap for f in reset]


def test_jump_passes_through() -> None:
    frames = synthetic_session_frames([{}, {}, {}])
    jumped = [replace(f, lap=7) if f.lap == 3 else f for f in frames]
    assert [f.lap for f in _aligned(jumped)] == [f.lap for f in jumped]


def test_early_counter_without_wrap_is_accepted_after_limit() -> None:
    # 카운터만 바뀌고 위치는 감싸지 않는 상태가 오래 이어지면(예: 견인) 카운터를 믿는다.
    lap1 = [f for f in synthetic_session_frames([{}, {}]) if f.lap == 1]
    base = lap1[-200:]  # 출발선 직전(위치 0.95 이후), 감싸기 전에 끊긴다
    stuck = [replace(f, lap=2) for f in base[100:]]
    out = _aligned(base[:100] + stuck)
    assert out[100].lap == 1  # 처음엔 일찍 바뀐 것으로 본다
    assert out[-1].lap == 2  # 한도를 넘으면 카운터를 따른다


def _f(lap: int, pct: float, t: float) -> Frame:
    return Frame(t, lap, pct * 3000, pct, 50.0, 1.0, 0.0, 0.0, 4, 30.0, False, 3, 0)


def _laps(points: list[tuple[int, float]]) -> list[int]:
    aligner = LapAligner(max_skew_frames=2)
    return [aligner.align(_f(lap, pct, i / 60)).lap for i, (lap, pct) in enumerate(points)]


def test_tow_jump_is_not_a_lap() -> None:
    # 0.75에서 0.05로 견인: 출발선 통과가 아니다.
    assert _laps([(2, 0.70), (2, 0.75), (2, 0.05), (2, 0.06)]) == [2, 2, 2, 2]


def test_nan_position_resets_baseline() -> None:
    assert _laps([(1, 0.998), (1, 0.999), (2, float("nan")), (2, 0.001), (2, 0.002)]) == [
        1,
        1,
        2,
        2,
        2,
    ]


def test_accepted_early_counter_not_counted_again_at_line() -> None:
    points = [(1, 0.990), (2, 0.992), (2, 0.994), (2, 0.996), (2, 0.998), (2, 0.001), (2, 0.003)]
    out = _laps(points)
    assert out[-2:] == [2, 2]  # 이미 받아들인 증가를 출발선에서 또 세지 않는다
    assert max(out) == 2


def _laps_l(points: list[tuple[int, float]], track_length_m: float | None = 3000.0) -> list[int]:
    aligner = LapAligner(max_skew_frames=2, track_length_m=track_length_m)
    return [aligner.align(_f(lap, pct, i / 60)).lap for i, (lap, pct) in enumerate(points)]


def test_start_inside_skew_window_counter_already_advanced() -> None:
    # 녹화가 카운터만 먼저 2로 바뀐 프레임에서 시작: 출발선에서 3을 만들면 안 된다.
    assert _laps_l([(2, 0.9990), (2, 0.9994), (2, 0.0003), (2, 0.0008)]) == [2, 2, 2, 2]


def test_start_inside_skew_window_counter_not_yet_advanced() -> None:
    assert _laps_l([(1, 0.9990), (1, 0.9994), (2, 0.0003), (2, 0.0008)]) == [1, 1, 2, 2]


def test_teleport_near_line_is_not_a_crossing() -> None:
    # 한 틱에 0.95 → 0.03(3000m 트랙에서 240m): 견인이지 통과가 아니다.
    assert _laps_l([(2, 0.949), (2, 0.950), (2, 0.030), (2, 0.031)]) == [2, 2, 2, 2]


def test_real_crossing_still_counted_with_track_length() -> None:
    # 기준이 분명한 랩 중간에서 시작해야 늦은 카운터를 보정한다.
    points = [(1, 0.5), (1, 0.9990), (1, 0.9995), (1, 0.0001), (2, 0.0006)]
    assert _laps_l(points) == [1, 1, 1, 2, 2]


def test_nan_clears_accepted_early_flag() -> None:
    # 카운터 증가를 일찍 받아들인 뒤 NaN이 통과를 가리면, 다음 랩의 늦은 카운터는 정상 보정된다.
    points = [
        (1, 0.990),
        (2, 0.992),
        (2, 0.994),
        (2, 0.996),
        (2, float("nan")),  # 통과가 NaN에 가림
        (2, 0.010),
        (2, 0.500),
        (2, 0.998),
        (2, 0.999),
        (2, 0.0004),
        (3, 0.0009),
    ]
    out = _laps_l(points)
    assert out[-2:] == [3, 3]  # 다음 통과에서 카운터가 한 프레임 늦어도 3으로 보정


def test_startup_ambiguity_expires_far_from_line() -> None:
    # 0.96에서 시작(통과까지 50프레임) → 시작 모호함은 사라진다.
    # 그래서 통과 때 2프레임 늦은 카운터를 보정한다.
    approach = [(1, 0.96 + 0.0008 * k) for k in range(50)]  # 0.96 → 0.9992, 프레임당 2.4m
    crossing = [(1, 0.0004), (1, 0.0009), (2, 0.0014)]
    out = _laps_l(approach + crossing)
    assert out[-3:] == [2, 2, 2]


def test_jump_into_pre_line_zone_keeps_counter() -> None:
    # 0.40에서 한 틱 만에 0.95로(1650m): 카운터 증가를 "일찍 바뀜"으로 보지 않고 바로 따른다.
    assert _laps_l([(2, 0.399), (2, 0.400), (3, 0.950), (3, 0.951)]) == [2, 2, 3, 3]
