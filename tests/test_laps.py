from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import pytest

from pitbuddy.analysis.laps import Lap, LapSplitter, window_is_clean
from pitbuddy.telemetry.frame import Frame
from tests.synthetic import synthetic_session_frames


def split(frames: Iterable[Frame]) -> list[Lap]:
    splitter = LapSplitter()
    laps: list[Lap] = []
    for f in frames:
        lap = splitter.feed(f)
        if lap is not None:
            laps.append(lap)
    return laps


def session(laps: list[dict[str, Any]], numbers: list[int] | None = None) -> list[Frame]:
    """합성 세션. numbers를 주면 i번째 랩의 랩 번호를 numbers[i]로 바꾼다."""
    frames = synthetic_session_frames(laps)
    if numbers is None:
        return frames
    return [replace(f, lap=numbers[f.lap - 1]) for f in frames]


def reasons(laps: list[Lap]) -> list[str | None]:
    return [lap.invalid_reason for lap in laps]


def test_first_lap_invalid_rest_valid() -> None:
    laps = split(session([{}, {}, {}, {}]))
    # 마지막(4) 랩은 끝나는 프레임이 없으므로 나오지 않는다.
    assert [lap.number for lap in laps] == [1, 2, 3]
    assert reasons(laps) == ["first", None, None]
    assert [lap.valid for lap in laps] == [False, True, True]


def test_lap_is_returned_on_first_frame_of_next_lap() -> None:
    frames = session([{}, {}])
    splitter = LapSplitter()
    first_of_lap2 = next(i for i, f in enumerate(frames) if f.lap == 2)
    results = [splitter.feed(f) for f in frames]
    assert all(r is None for i, r in enumerate(results) if i != first_of_lap2)
    lap = results[first_of_lap2]
    assert lap is not None and lap.number == 1
    assert lap.frames == tuple(f for f in frames if f.lap == 1)


def test_lap_time_is_last_minus_first_frame() -> None:
    frames = session([{}, {}, {}])
    lap2 = split(frames)[1]
    lap2_frames = [f for f in frames if f.lap == 2]
    assert lap2.lap_time == pytest.approx(
        lap2_frames[-1].session_time - lap2_frames[0].session_time
    )
    # 세션 전체 60Hz 시간축이라 첫·마지막 샘플 위치(위상)에 따라 실제 랩타임보다 최대 한 틱 짧다.
    assert lap2.lap_time == pytest.approx(47.767, abs=0.001)


def test_off_track_lap_invalid() -> None:
    laps = split(session([{}, {"off_track": True}, {}, {}]))
    assert reasons(laps) == ["first", "off_track", None]


def test_pit_lap_invalid() -> None:
    laps = split(session([{}, {"pit": True}, {}, {}]))
    assert reasons(laps) == ["first", "pit", None]


def test_pit_reported_before_off_track() -> None:
    laps = split(session([{}, {"pit": True, "off_track": True}, {}]))
    assert reasons(laps) == ["first", "pit"]


@pytest.mark.parametrize("surface", [-1, 1, 2])
def test_pit_surfaces_are_pit(surface: int) -> None:
    frames = session([{}, {}, {}])
    i = next(i for i, f in enumerate(frames) if f.lap == 2 and f.lap_dist_pct > 0.5)
    frames[i] = replace(frames[i], track_surface=surface)
    assert reasons(split(frames)) == ["first", "pit"]


def test_not_in_world_is_pit() -> None:
    frames = session([{}, {}, {}])
    i = next(i for i, f in enumerate(frames) if f.lap == 2 and f.lap_dist_pct > 0.7)
    frames[i] = replace(frames[i], track_surface=-1)
    assert reasons(split(frames)) == ["first", "pit"]


def test_missing_surface_skips_rule() -> None:
    frames = [replace(f, track_surface=None) for f in session([{}, {}, {}])]
    assert reasons(split(frames)) == ["first", None]


def test_missing_surface_keeps_pit_road_rule() -> None:
    frames = [replace(f, track_surface=None) for f in session([{}, {"pit": True}, {}])]
    assert reasons(split(frames)) == ["first", "pit"]


def test_incident_increase_invalid() -> None:
    frames = session([{}, {}, {}, {}])
    frames = [
        replace(f, incidents=2) if (f.lap == 2 and f.lap_dist_pct > 0.5) or f.lap > 2 else f
        for f in frames
    ]
    # 3랩은 사고 카운트가 2로 유지될 뿐 증가하지 않으므로 유효.
    assert reasons(split(frames)) == ["first", "incident", None]


def test_incident_increase_at_lap_start_belongs_to_new_lap() -> None:
    frames = session([{}, {}, {}, {}])
    frames = [replace(f, incidents=1) if f.lap >= 3 else f for f in frames]
    assert reasons(split(frames)) == ["first", None, "incident"]


def test_missing_incidents_skips_rule() -> None:
    frames = [replace(f, incidents=None) for f in session([{}, {}, {}])]
    assert reasons(split(frames)) == ["first", None]


def test_incidents_compared_across_missing_values() -> None:
    # 값이 없는 프레임을 건너 마지막으로 알려진 값과 비교한다.
    frames = session([{}, {}, {}])
    lap2 = [i for i, f in enumerate(frames) if f.lap == 2]
    mid = lap2[len(lap2) // 2]
    frames = [
        replace(f, incidents=None)
        if mid - 10 <= i < mid
        else replace(f, incidents=4)
        if i >= mid
        else f
        for i, f in enumerate(frames)
    ]
    assert reasons(split(frames)) == ["first", "incident"]


def test_incomplete_lap_invalid() -> None:
    frames = session([{}, {}, {}])
    # 2랩의 앞 5%를 잘라 커버리지를 0.95로 만든다.
    frames = [f for f in frames if not (f.lap == 2 and f.lap_dist_pct < 0.05)]
    assert reasons(split(frames)) == ["first", "incomplete"]


def test_lap_jump_invalid_then_recovers() -> None:
    laps = split(session([{}, {}, {}, {}, {}], numbers=[1, 2, 4, 5, 6]))
    assert [lap.number for lap in laps] == [1, 2, 4, 5]
    assert reasons(laps) == ["first", None, "lap_jump", None]


def test_lap_number_decrease_is_lap_jump() -> None:
    laps = split(session([{}, {}, {}, {}, {}], numbers=[1, 2, 3, 2, 3]))
    assert [lap.number for lap in laps] == [1, 2, 3, 2]
    assert reasons(laps) == ["first", None, None, "lap_jump"]


def test_lap_after_decrease_recovers() -> None:
    laps = split(session([{}, {}, {}, {}, {}, {}], numbers=[1, 2, 3, 1, 2, 3]))
    assert reasons(laps) == ["first", None, None, "lap_jump", None]


def test_jump_reason_comes_after_off_track() -> None:
    laps = split(session([{}, {}, {"off_track": True}, {}], numbers=[1, 2, 4, 5]))
    assert reasons(laps) == ["first", None, "off_track"]


def test_first_lap_reason_wins_even_if_number_not_one() -> None:
    laps = split(session([{}, {}, {}], numbers=[7, 8, 9]))
    assert reasons(laps) == ["first", None]


def test_lead_in_is_previous_lap() -> None:
    frames = session([{}, {}, {}])
    laps = split(frames)
    assert laps[0].lead_in == ()
    assert laps[1].lead_in == laps[0].frames
    assert laps[1].lead_in == tuple(f for f in frames if f.lap == 1)


def test_lead_in_kept_for_invalid_previous_lap() -> None:
    laps = split(session([{}, {"off_track": True}, {}, {}]))
    assert laps[2].lead_in == laps[1].frames


def test_lead_in_empty_after_lap_jump() -> None:
    laps = split(session([{}, {}, {}, {}, {}], numbers=[1, 2, 4, 5, 6]))
    assert laps[2].number == 4 and laps[2].lead_in == ()
    assert laps[3].number == 5 and laps[3].lead_in == laps[2].frames


def test_missing_surface_and_incidents_still_detects_jump() -> None:
    frames = [
        replace(f, track_surface=None, incidents=None)
        for f in session([{}, {}, {}, {}, {}], numbers=[1, 2, 4, 5, 6])
    ]
    assert reasons(split(frames)) == ["first", None, "lap_jump", None]


def window(frames: list[Frame], lap: int = 2) -> list[Frame]:
    """2랩 0.3~0.5 구간(합성 off_track 위치 0.40~0.42를 포함)."""
    return [f for f in frames if f.lap == lap and 0.3 <= f.lap_dist_pct <= 0.5]


def test_window_is_clean_normal() -> None:
    frames = session([{}, {}, {}])
    assert window_is_clean(window(frames))
    # 출발선을 넘는 창(랩 번호가 1 증가)도 정상.
    across = [f for f in frames if (f.lap == 1 and f.lap_dist_pct > 0.9) or f.lap == 2]
    assert window_is_clean(across)


def test_window_is_clean_rules() -> None:
    frames = session([{}, {}, {}])
    clean = window(frames)

    off = session([{}, {"off_track": True}, {}])
    assert not window_is_clean(window(off))

    pit = [replace(f, on_pit_road=True) if i == 3 else f for i, f in enumerate(clean)]
    assert not window_is_clean(pit)

    for surface in (-1, 1, 2):
        bad = [replace(f, track_surface=surface) if i == 3 else f for i, f in enumerate(clean)]
        assert not window_is_clean(bad)

    incident = [replace(f, incidents=1) if i >= 3 else f for i, f in enumerate(clean)]
    assert not window_is_clean(incident)

    skip = [replace(f, lap=4) if i >= 3 else f for i, f in enumerate(clean)]
    assert not window_is_clean(skip)

    back = [replace(f, lap=1) if i >= 3 else f for i, f in enumerate(clean)]
    assert not window_is_clean(back)


def test_window_is_clean_off_track_outside_window_ignored() -> None:
    off = session([{}, {"off_track": True}, {}])
    assert window_is_clean([f for f in off if f.lap == 2 and 0.5 <= f.lap_dist_pct <= 0.7])


def test_window_is_clean_skips_missing_values() -> None:
    frames = session([{}, {}, {}])
    none = [replace(f, track_surface=None, incidents=None) for f in window(frames)]
    assert window_is_clean(none)
    # 값이 빠진 프레임을 건너 마지막으로 알려진 값과 비교한다.
    mixed = [
        replace(f, incidents=None) if i == 3 else replace(f, incidents=1) if i > 3 else f
        for i, f in enumerate(window(frames))
    ]
    assert not window_is_clean(mixed)


def test_window_is_clean_empty() -> None:
    assert window_is_clean([])


def pit_stop_session(parked: int) -> list[Frame]:
    """1랩 주행 → 2랩: 피트로 들어와(주행 프레임) parked 프레임 정차 후 나감 → 3·4랩 주행."""
    base = session([{}, {}, {}, {}])
    lap1 = [f for f in base if f.lap == 1]
    drive2 = [replace(f, on_pit_road=True, track_surface=2) for f in base if f.lap == 2]
    t_stop = drive2[0].session_time
    stop = [
        replace(drive2[0], session_time=t_stop + i / 60, speed=0.0, track_surface=1)
        for i in range(parked)
    ]
    shift = parked / 60
    rest = [replace(f, session_time=f.session_time + shift) for f in base if f.lap >= 2]
    # 정차 뒤 2랩 주행 프레임(피트 출구), 그다음 3·4랩.
    lap2_out = [replace(f, on_pit_road=True, track_surface=2) for f in rest if f.lap == 2]
    return lap1 + stop + lap2_out + [f for f in rest if f.lap >= 3]


def test_parked_pit_frames_are_compacted() -> None:
    frames = pit_stop_session(36_000)
    laps = split(frames)
    pit = laps[1]
    assert pit.number == 2 and pit.invalid_reason == "pit"
    n_drive = sum(1 for f in frames if f.lap == 2 and f.speed >= 0.5)
    # 정차 프레임은 첫 프레임과 마지막 프레임만 남는다.
    assert len(pit.frames) == n_drive + 2
    parked = [f for f in pit.frames if f.speed < 0.5]
    lap2_parked = [f for f in frames if f.lap == 2 and f.speed < 0.5]
    assert parked == [lap2_parked[0], lap2_parked[-1]]


def test_lead_in_after_pit_is_compacted_lap() -> None:
    laps = split(pit_stop_session(36_000))
    assert laps[2].number == 3 and laps[2].lead_in == laps[1].frames
    assert len(laps[2].lead_in) < 5_000


def test_pit_lap_time_spans_whole_stop() -> None:
    frames = pit_stop_session(36_000)
    lap2 = [f for f in frames if f.lap == 2]
    pit = split(frames)[1]
    assert pit.lap_time == pytest.approx(lap2[-1].session_time - lap2[0].session_time)
    assert pit.lap_time > 600.0


def test_moving_pit_frames_are_kept() -> None:
    frames = session([{}, {"pit": True}, {}])
    assert split(frames)[1].frames == tuple(f for f in frames if f.lap == 2)
