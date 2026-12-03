import math
from dataclasses import replace
from typing import Any

import pytest

from pitbuddy.analysis.coach import MAX_BRAKE_ADVICE_M, Coach
from pitbuddy.analysis.compare import compare_laps, crossing_lap_time
from pitbuddy.analysis.laps import Lap, LapSplitter
from pitbuddy.geometry import CornerSpan
from pitbuddy.messages import Message, Priority
from pitbuddy.telemetry.frame import Frame
from tests.synthetic import CORNERS, TRACK_LENGTH_M, SyntheticCorner, synthetic_session_frames

L = TRACK_LENGTH_M


def spans(corners: list[SyntheticCorner]) -> list[CornerSpan]:
    return [CornerSpan(i, c.start_pct, c.end_pct) for i, c in enumerate(corners, start=1)]


SPANS = spans(CORNERS)
SF_CORNERS = [
    SyntheticCorner(0.20, 0.30, 90),
    SyntheticCorner(0.50, 0.60, 120),
    SyntheticCorner(0.985, 0.06, 90),  # 3번: 출발선을 넘는 코너
]
SF_SPANS = spans(SF_CORNERS)


def sf_laps(index: int = 2, n: int = 5, **lap: Any) -> list[dict[str, Any]]:
    """SF_CORNERS 트랙의 랩 n개. index번째(0부터) 랩에만 lap 설정을 더한다."""
    laps: list[dict[str, Any]] = [{"corners": SF_CORNERS} for _ in range(n)]
    laps[index] = {"corners": SF_CORNERS, **lap}
    return laps


def run(
    frames: list[Frame], corners: list[CornerSpan], *, spoken: bool = True, **kwargs: Any
) -> tuple[Coach, list[tuple[Frame, Message]]]:
    """모든 프레임을 Coach에 넣고 (메시지를 낸 프레임, 메시지) 목록을 돌려준다.

    spoken이면 낸 메시지를 바로 말한 것으로 표시한다(mark_spoken, 플레이어가 곧바로 재생한 경우).
    """
    coach = Coach(corners, L, **kwargs)
    out: list[tuple[Frame, Message]] = []
    for f in frames:
        for m in coach.feed(f):
            out.append((f, m))
            if spoken:
                coach.mark_spoken(m)
    return coach, out


def messages(frames: list[Frame], corners: list[CornerSpan] = SPANS, **kw: Any) -> list[Message]:
    return [m for _, m in run(frames, corners, **kw)[1]]


def laps_of(frames: list[Frame]) -> list[Lap]:
    splitter = LapSplitter()
    return [lap for f in frames if (lap := splitter.feed(f)) is not None]


def by_lap(out: list[tuple[Frame, Message]]) -> dict[int, list[Message]]:
    """메시지를 낸 프레임의 랩 번호별로 묶는다."""
    grouped: dict[int, list[Message]] = {}
    for f, m in out:
        grouped.setdefault(f.lap, []).append(m)
    return grouped


MISTAKE: dict[str, Any] = {"brake_shift_m": {2: -12}}


def test_no_reference_no_messages() -> None:
    coach, out = run(synthetic_session_frames([{}, {}, {}]), SPANS)
    assert out == []
    assert coach.reference is not None and coach.reference.number == 2


def test_single_mistake_is_light() -> None:
    frames = synthetic_session_frames([{}, {}, MISTAKE, {}])
    _, out = run(frames, SPANS)
    assert len(out) == 1
    f, m = out[0]
    assert m.template_id == "coach.brake_early"
    assert m.strength == "light"
    assert m.priority == Priority.COACHING
    assert m.params["corner"] == 2
    assert m.params["distance_m"] == MAX_BRAKE_ADVICE_M == 10
    laps = laps_of(frames)
    delta = compare_laps(laps[2], laps[1], SPANS, L)[1]
    assert m.params["loss_s"] == delta.loss_s  # 반올림하지 않은 원값(읽을 때 반올림)
    assert 0.05 <= m.params["loss_s"] < 1.0
    # 3랩이 끝나는 프레임(4랩 첫 프레임)에서 평가, 다음 진입은 4랩
    assert f.lap == 4 and f == next(x for x in frames if x.lap == 4)
    assert m.target_lap == 4
    assert m.corner_start_pct == 0.50
    lap3_time = crossing_lap_time(laps[2], [x for x in frames if x.lap == 4])
    assert lap3_time is not None
    assert m.created_at == f.session_time
    assert m.expires_at == pytest.approx(f.session_time + 2.5 * lap3_time)


def test_repeated_mistake_is_strong() -> None:
    out = by_lap(run(synthetic_session_frames([{}, {}, MISTAKE, MISTAKE, {}]), SPANS)[1])
    assert [m.strength for m in out[4]] == ["light"]
    assert [m.strength for m in out[5]] == ["strong"]
    assert all(m.template_id == "coach.brake_early" for m in out[4] + out[5])


def test_repeat_suppressed_on_third() -> None:
    out = by_lap(run(synthetic_session_frames([{}, {}, MISTAKE, MISTAKE, MISTAKE, {}]), SPANS)[1])
    assert len(out[4]) == 1 and len(out[5]) == 1
    assert 6 not in out  # 직전 두 유효 랩에서 연속으로 말했으므로 이번엔 건너뜀


def test_suppression_resets_after_a_lap_without_it() -> None:
    laps: list[dict[str, Any]] = [{}, {}, MISTAKE, MISTAKE, {"brake_shift_m": {2: -11.9}}, MISTAKE]
    out = by_lap(run(synthetic_session_frames([*laps, {}]), SPANS)[1])
    # 5랩도 같은 실수라 건너뜀(3·4랩 연속) → 6랩: 직전 두 랩(4 말함, 5 안 말함) → 다시 말함, strong
    assert 6 not in out
    assert [m.strength for m in out[7]] == ["strong"]


def test_max_two_per_lap() -> None:
    mistakes: dict[str, Any] = {"brake_shift_m": {1: -10, 2: -20, 3: -30}}
    frames = synthetic_session_frames([{}, {}, mistakes, {}])
    out = messages(frames)
    assert len(out) == 2
    laps = laps_of(frames)
    deltas = sorted(compare_laps(laps[2], laps[1], SPANS, L), key=lambda d: -d.loss_s)
    assert [m.params["corner"] for m in out] == [d.corner for d in deltas[:2]]
    assert out[0].params["loss_s"] >= out[1].params["loss_s"]


def test_max_per_lap_one() -> None:
    mistakes: dict[str, Any] = {"brake_shift_m": {1: -10, 2: -20, 3: -30}}
    assert len(messages(synthetic_session_frames([{}, {}, mistakes, {}]), max_per_lap=1)) == 1


def test_brake_advice_capped() -> None:
    out = messages(synthetic_session_frames([{}, {}, {"brake_shift_m": {1: -30}}, {}]))
    assert [m.template_id for m in out] == ["coach.brake_early"]
    assert out[0].params["distance_m"] == 10


def test_brake_late_and_min_speed_types() -> None:
    late = messages(synthetic_session_frames([{}, {}, {"min_speed_delta_kmh": {3: -8}}, {}]))
    assert [m.template_id for m in late] == ["coach.min_speed_low"]
    assert late[0].params["speed_kmh"] == 8
    assert set(late[0].params) == {"corner", "loss_s", "speed_kmh"}


def test_invalid_lap_silent() -> None:
    frames = synthetic_session_frames([{}, {}, {**MISTAKE, "off_track": True}, {}])
    assert messages(frames) == []


def test_faster_lap_replaces_reference_silently() -> None:
    # 2랩이 실수 랩(느림)이라 레퍼런스가 된 뒤, 3랩(정상, 더 빠름)이 레퍼런스를 교체한다.
    coach, out = run(synthetic_session_frames([{}, MISTAKE, {}, {}]), SPANS)
    assert out == []
    assert coach.reference is not None and coach.reference.number == 3


def test_flat_out_corner_is_not_throttle_late() -> None:
    # 레퍼런스: 코너 1을 정점부터 풀 스로틀(교차 없음 → throttle_m None).
    # 이번 랩: 정점 뒤 30m 늦게 풀 스로틀 + 정점 속도 -2.9km/h(-3 미만이 아니라 min_speed_low 아님).
    frames = synthetic_session_frames([{}, {}, {"min_speed_delta_kmh": {1: -2.9}}, {}])

    def corner1_apex_m(lap_no: int) -> float:
        inside = [f for f in frames if f.lap == lap_no and 0.20 <= f.lap_dist_pct <= 0.30]
        return min(inside, key=lambda f: f.speed).lap_dist

    ref_apex, lap_apex = corner1_apex_m(2), corner1_apex_m(3)

    def edit(f: Frame) -> Frame:
        if f.lap == 2 and ref_apex <= f.lap_dist <= 900:
            return replace(f, throttle=1.0)
        if f.lap == 3 and lap_apex < f.lap_dist < lap_apex + 30:
            return replace(f, throttle=0.2)
        if f.lap == 3 and lap_apex + 30 <= f.lap_dist <= 900:
            return replace(f, throttle=1.0)
        return f

    out = messages([edit(f) for f in frames])
    # 손실 0.06초 ≥ 0.05 → 후보. 레퍼런스의 throttle_m이 없으므로 throttle_late가 아니라 time_loss.
    assert [(m.template_id, m.params["corner"]) for m in out] == [("coach.time_loss", 1)]


def test_corner_at_line_targets_lap_after_next() -> None:
    # 시작이 0.0인 코너: 4랩 끝(5랩 첫 프레임)에 평가하면 5랩의 진입은 이미 지났다 → target_lap = 6
    corners = [SyntheticCorner(0.0, 0.08, 90), SyntheticCorner(0.50, 0.60, 120)]
    laps: list[dict[str, Any]] = [{"corners": corners} for _ in range(5)]
    laps[3] = {"corners": corners, "min_speed_delta_kmh": {1: -8}}
    frames = synthetic_session_frames(laps)
    out = run(frames, spans(corners))[1]
    assert [(f.lap, m.params["corner"], m.target_lap) for f, m in out] == [(5, 1, 6)]


def test_corner_ending_near_line_uses_next_head() -> None:
    # 끝이 0.9999인 코너: 랩의 마지막 샘플이 끝 전이어도 다음 랩 첫 샘플로 평가한다.
    corners = [SyntheticCorner(0.50, 0.60, 120), SyntheticCorner(0.92, 0.9999, 120)]
    corner_spans = spans(corners)
    session: list[dict[str, Any]] = [{"corners": corners} for _ in range(4)]
    session[2] = {"corners": corners, "brake_shift_m": {2: -12}}
    frames = synthetic_session_frames(session)
    laps = laps_of(frames)
    assert laps[2].frames[-1].lap_dist_pct < 0.9999
    assert compare_laps(laps[2], laps[1], corner_spans, L) == compare_laps(
        laps[2], laps[1], corner_spans[:1], L
    )  # compare_laps로는 이 코너를 잴 수 없다
    out = run(frames, corner_spans)[1]
    assert [(f.lap, m.template_id, m.params["corner"], m.target_lap) for f, m in out] == [
        (4, "coach.brake_early", 2, 4)
    ]


def test_sf_corner_advised_next_lap() -> None:
    sf = sf_laps(2, brake_shift_m={3: -12})
    frames = synthetic_session_frames(sf)
    out = run(frames, SF_SPANS)[1]
    assert len(out) == 1
    f, m = out[0]
    assert m.template_id == "coach.brake_early" and m.params["corner"] == 3
    assert m.target_lap == 4
    assert m.corner_start_pct == 0.985
    # 4랩에서 코너 끝(0.06)을 처음 지나는 프레임에서 평가
    lap4 = [x for x in frames if x.lap == 4]
    first_past = next(x for x in lap4 if x.lap_dist_pct >= 0.06)
    assert f == first_past


def test_sf_corner_dirty_head_skipped() -> None:
    sf = sf_laps(2, brake_shift_m={3: -12})
    frames = [
        replace(f, track_surface=0) if f.lap == 4 and 0.02 <= f.lap_dist_pct <= 0.021 else f
        for f in synthetic_session_frames(sf)
    ]
    assert messages(frames, SF_SPANS) == []


def test_sf_corner_ranked_with_others() -> None:
    sf = sf_laps(2, brake_shift_m={1: -8, 2: -10, 3: -30})
    frames = synthetic_session_frames(sf)
    out = run(frames, SF_SPANS)[1]
    assert len(out) == 2
    assert out[0][1].params["corner"] == 3  # 손실이 가장 큰 출발선 코너가 먼저
    # 모두 같은 프레임(4랩 코너 3 끝을 지난 첫 프레임)에서 함께 나온다
    lap4 = [x for x in frames if x.lap == 4]
    first_past = next(x for x in lap4 if x.lap_dist_pct >= 0.06)
    assert {f for f, _ in out} == {first_past}
    # 일반 코너 메시지는 4랩에서 이미 지난 진입이 아니므로 target_lap 4, 출발선 코너도 4
    assert [m.target_lap for _, m in out] == [4, 4]


def test_sf_corner_needs_valid_entry_lap() -> None:
    sf = sf_laps(2, brake_shift_m={3: -12}, off_track=True)
    assert messages(synthetic_session_frames(sf), SF_SPANS) == []


def test_sf_corner_not_candidate_when_entry_lap_becomes_reference() -> None:
    # 2랩: 일반 코너 실수(느림) → 레퍼런스. 3랩: 정상(더 빠름) → 레퍼런스 교체,
    # 그 랩에 진입한 출발선 코너도 후보가 아니다.
    sf = sf_laps(1, brake_shift_m={1: -20})
    coach, out = run(synthetic_session_frames(sf), SF_SPANS)
    assert out == []
    # 4랩은 3랩과 같은 주행: 보간한 통과 시각으로 재면 차이가 1ms 미만이라 레퍼런스를 유지한다
    assert coach.reference is not None and coach.reference.number == 3


def test_seeded_coach_with_splitter_handoff() -> None:
    # 엔진처럼: 자체 LapSplitter로 첫 유효 랩(2)을 찾은 순간 Coach에 그 랩과 splitter를 넘긴다.
    frames = synthetic_session_frames([{}, {}, MISTAKE, {}])
    splitter = LapSplitter()
    rest: list[Frame] = []
    seed: Lap | None = None
    for i, f in enumerate(frames):
        lap = splitter.feed(f)
        if lap is not None and lap.valid:
            seed, rest = lap, frames[i + 1 :]
            break
    assert seed is not None and seed.number == 2
    coach = Coach(SPANS, L, seed=seed, splitter=splitter)
    assert coach.reference is seed
    out = [m for f in rest for m in coach.feed(f)]
    assert [(m.template_id, m.params["corner"], m.target_lap) for m in out] == [
        ("coach.brake_early", 2, 4)
    ]
    assert out == messages(frames)


def test_seeded_coach_sf_corner_uses_reference_next_lap() -> None:
    sf = sf_laps(2, brake_shift_m={3: -12})
    frames = synthetic_session_frames(sf)
    splitter = LapSplitter()
    for i, f in enumerate(frames):
        lap = splitter.feed(f)
        if lap is not None and lap.valid:
            coach = Coach(SF_SPANS, L, seed=lap, splitter=splitter)
            out = [m for g in frames[i + 1 :] for m in coach.feed(g)]
            break
    else:
        raise AssertionError("유효 랩 없음")
    assert [(m.params["corner"], m.target_lap) for m in out] == [(3, 4)]


def test_pit_before_sf_corner_end_releases_held_messages() -> None:
    # 3랩: 일반 코너 2 실수 + 출발선 코너 3 실수. 4랩 머리(0.02)에서 피트에 10분 정차.
    # 출발선 코너 창이 피트 프레임으로 더러워지므로 첫 피트 프레임에서 바로 정리한다
    # (정차 동안 머리 프레임을 계속 쌓지 않음).
    frames = synthetic_session_frames(sf_laps(2, brake_shift_m={2: -12, 3: -12}))
    i = next(i for i, f in enumerate(frames) if f.lap == 4 and f.lap_dist_pct >= 0.02)
    stop = [
        replace(
            frames[i],
            session_time=frames[i].session_time + k / 60,
            speed=0.0,
            on_pit_road=True,
            track_surface=1,
        )
        for k in range(36_000)
    ]
    shift = len(stop) / 60
    after = [replace(f, session_time=f.session_time + shift) for f in frames[i:]]
    coach = Coach(SF_SPANS, L)
    out: list[tuple[Frame, Message]] = []
    for f in [*frames[:i], *stop, *after]:
        out += [(f, m) for m in coach.feed(f)]
    assert [(m.params["corner"], m.template_id) for _, m in out] == [(2, "coach.brake_early")]
    assert out[0][0] == stop[0]


def test_strength_and_suppression_follow_spoken_messages() -> None:
    # 메시지를 냈어도 말하지 않았으면(mark_spoken 없음) 강도·반복 억제에 세지 않는다.
    frames = synthetic_session_frames([{}, {}, MISTAKE, MISTAKE, MISTAKE, {}])
    out = by_lap(run(frames, SPANS, spoken=False)[1])
    assert [m.strength for lap in (4, 5, 6) for m in out[lap]] == ["light", "light", "light"]


def test_only_spoken_lap_counts() -> None:
    # 3랩 평가 메시지만 말하고(4랩 중 재생) 4·5랩 평가 메시지는 말하지 않는다.
    frames = synthetic_session_frames([{}, {}, MISTAKE, MISTAKE, MISTAKE, {}])
    coach = Coach(SPANS, L)
    got: dict[int, list[Message]] = {}
    for f in frames:
        for m in coach.feed(f):
            got.setdefault(f.lap, []).append(m)
            if f.lap == 4:
                coach.mark_spoken(m)
    assert [m.strength for m in got[4]] == ["light"]
    assert [m.strength for m in got[5]] == ["strong"]
    # 5랩 평가: 직전 두 유효 랩 중 3랩만 말함 → 억제하지 않고(둘 다 말해야 억제), 강도는 strong
    assert [m.strength for m in got[6]] == ["strong"]


def test_brake_distance_is_floored() -> None:
    frames = synthetic_session_frames([{}, {}, {"brake_shift_m": {2: -7.6}}, {}])
    out = messages(frames)
    laps = laps_of(frames)
    d = compare_laps(laps[2], laps[1], SPANS, L)[1]
    assert [m.template_id for m in out] == ["coach.brake_early"]
    assert out[0].params["distance_m"] == math.floor(min(abs(d.brake_m or 0), 10))


def test_brake_already_on_at_window_start_gives_no_brake_advice() -> None:
    # 3랩: 코너 1 창 시작(450m) 전부터 브레이크(→ 창 시작으로 잘림) + 정점 -2.9km/h(손실 0.06초)
    frames = synthetic_session_frames([{}, {}, {"min_speed_delta_kmh": {1: -2.9}}, {}])
    frames = [
        replace(f, brake=1.0) if f.lap == 3 and 440 <= f.lap_dist <= 600 else f for f in frames
    ]
    out = messages(frames)
    assert [(m.template_id, m.params["corner"]) for m in out] == [("coach.time_loss", 1)]


def test_identical_lap_keeps_seed_reference() -> None:
    frames = synthetic_session_frames([{}, {}, {}, {}, {}])
    splitter = LapSplitter()
    for i, f in enumerate(frames):
        lap = splitter.feed(f)
        if lap is not None and lap.valid:
            coach = Coach(SPANS, L, seed=lap, splitter=splitter)
            for g in frames[i + 1 :]:
                assert coach.feed(g) == []
            break
    else:
        raise AssertionError("유효 랩 없음")
    assert coach.reference is not None and coach.reference.number == 2


def test_evaluations_record_every_lap_with_late_deltas() -> None:
    sf = sf_laps(2, brake_shift_m={2: -12, 3: -12})
    sf[3] = {"corners": SF_CORNERS, "off_track": True}
    coach, out = run(synthetic_session_frames([*sf, {"corners": SF_CORNERS}]), SF_SPANS)
    evals = {e.lap.number: e for e in coach.evaluations}
    assert sorted(evals) == [1, 2, 3, 4, 5]
    assert evals[1].reference_number is None and evals[1].deltas == []
    assert evals[2].reference_number is None  # 레퍼런스가 된 랩
    e3 = evals[3]
    assert e3.reference_number == 2
    assert [d.corner for d in e3.deltas] == [1, 2, 3]  # 출발선 코너 델타는 다음 랩에서 붙는다
    assert e3.messages == [m for _, m in out]
    assert e3.lap_time is not None and e3.lap_time > 47.7
    assert evals[4].deltas == [] and evals[4].messages == []  # 무효 랩


def test_sf_exit_uses_unrolled_position_with_early_counter() -> None:
    # 랩 카운터 3→4가 출발선보다 2프레임 일찍 바뀌어도(0.999x 샘플이 4랩 번호), 코너 끝 판정은
    # 펼친 위치로 한다 → 메시지는 0.06을 처음 지나는 프레임에서.
    frames = synthetic_session_frames(sf_laps(2, brake_shift_m={3: -12}))
    cross = next(i for i in range(1, len(frames)) if frames[i].lap == 4 and frames[i - 1].lap == 3)
    for i in (cross - 2, cross - 1):
        frames[i] = replace(frames[i], lap=4)
    out = run(frames, SF_SPANS)[1]
    assert [(m.params["corner"], m.target_lap) for _, m in out] == [(3, 4)]
    assert out[0][0] == next(f for f in frames[cross:] if f.lap_dist_pct >= 0.06)


def test_early_counter_does_not_promote_identical_lap() -> None:
    # 3→4 랩 카운터가 출발선보다 2틱 일찍 바뀌어 3랩이 출발선 전 샘플에서 끝난다. 랩타임은 출발선을
    # 실제로 지난 샘플이 온 뒤 보간으로 재므로, 같은 주행인 3랩이 레퍼런스(2랩)를 바꾸지 않는다.
    frames = synthetic_session_frames([{}, {}, {}, {}, {}])
    cross = next(i for i in range(1, len(frames)) if frames[i].lap == 4 and frames[i - 1].lap == 3)
    for i in (cross - 2, cross - 1):
        frames[i] = replace(frames[i], lap=4)
    coach, out = run(frames, SPANS)
    assert out == []
    assert coach.reference is not None and coach.reference.number == 2
    e3 = next(e for e in coach.evaluations if e.lap.number == 3)
    assert e3.promoted is False
    assert e3.lap_time == pytest.approx(coach.reference_time, abs=1e-4)


def test_reference_next_must_follow_reference_lap() -> None:
    # 랩 번호 1,2,3,4,2,3,4,5(리셋으로 2부터 다시). 두 번째 "3"은 레퍼런스(2랩) 다음 랩이 아니다.
    numbers = [1, 2, 3, 4, 2, 3, 4, 5, 6]
    frames = [
        replace(f, lap=numbers[f.lap - 1])
        for f in synthetic_session_frames([{"corners": SF_CORNERS} for _ in numbers])
    ]
    coach, out = run(frames, SF_SPANS)
    assert out == []
    late = [d for e in coach.evaluations for d in e.deltas if d.corner == 3]
    assert len(late) >= 4
    assert all(abs(d.loss_s) < 0.005 for d in late)


def test_finish_releases_held_candidates_at_end_of_recording() -> None:
    # 3랩에 일반 코너 실수, 녹화가 4랩 4% 지점에서 끝남(출발선 코너 끝은 6%).
    frames = synthetic_session_frames(sf_laps(2, brake_shift_m={2: -12}))
    frames = [f for f in frames if f.lap < 4 or (f.lap == 4 and f.lap_dist_pct < 0.04)]
    coach, out = run(frames, SF_SPANS)
    assert out == []
    finished = coach.finish()
    assert [(m.template_id, m.params["corner"]) for m in finished] == [("coach.brake_early", 2)]
    e3 = next(e for e in coach.evaluations if e.lap.number == 3)
    assert [d.corner for d in e3.deltas] == [1, 2]  # 출발선 코너는 잴 수 없음
    assert coach.finish() == []  # 두 번 불러도 같은 메시지를 다시 내지 않는다


def test_finish_decides_lap_waiting_for_line_crossing() -> None:
    # 3랩이 끝난 직후(4랩 첫 프레임이 출발선 전, 카운터 일찍) 녹화가 끝남
    # → finish에서 대체 랩타임으로 판정한다.
    frames = synthetic_session_frames([{}, {}, MISTAKE, {}])
    cross = next(i for i in range(1, len(frames)) if frames[i].lap == 4 and frames[i - 1].lap == 3)
    frames[cross - 1] = replace(frames[cross - 1], lap=4)
    coach, out = run(frames[:cross], SPANS)
    assert out == []
    assert [m.template_id for m in coach.finish()] == ["coach.brake_early"]


def test_promoted_flag() -> None:
    coach, _ = run(synthetic_session_frames([{}, MISTAKE, {}, {}]), SPANS)
    promoted = {e.lap.number: e.promoted for e in coach.evaluations}
    assert promoted == {1: False, 2: True, 3: True}


def crossing_time(a: Frame, b: Frame) -> float:
    """두 샘플 사이에서 위치가 1.0(출발선)을 지나는 시각(선형 보간)."""
    pa, pb = a.lap_dist_pct, b.lap_dist_pct + 1.0
    return a.session_time + (1.0 - pa) / (pb - pa) * (b.session_time - a.session_time)


def test_reset_just_before_line_is_not_a_crossing() -> None:
    # 2·3랩은 같은 주행. 3랩 99.98% 직전에서 리셋해 1랩 5%로 돌아간다. 이 "통과"로 보간하면 3랩이
    # 조금 짧게 재져 레퍼런스를 바꾸지만, 정상 통과가 아니므로 레퍼런스 후보가 아니다.
    frames = synthetic_session_frames([{}, {}, {}, {}])
    cut = next(i for i, f in enumerate(frames) if f.lap == 4)
    cut -= sum(1 for f in frames[:cut] if f.lap == 3 and f.lap_dist_pct >= 0.9998)
    reset = [
        replace(f, lap=1, session_time=frames[cut - 1].session_time + (k + 1) / 60)
        for k, f in enumerate(g for g in frames[cut:] if g.lap_dist_pct >= 0.05)
    ]
    assert frames[cut - 1].lap_dist_pct < 0.9998
    coach, out = run(frames[:cut] + reset, SPANS)
    assert out == []
    assert coach.reference is not None and coach.reference.number == 2
    e3 = next(e for e in coach.evaluations if e.lap.number == 3)
    assert e3.promoted is False


def test_teleport_across_line_is_not_a_crossing() -> None:
    # 3랩 98.5%에서 한 틱 만에 4랩 2%로(견인·순간이동, 카운터는 +1). 보간한 끝 통과가 실제보다
    # 이르게 잡혀 3랩이 빨라 보이지만, 한 틱에 100m 넘게 간 것은 정상 통과가 아니다.
    frames = synthetic_session_frames([{}, {}, {}, {}, {}])
    cut = next(i for i, f in enumerate(frames) if f.lap == 3 and f.lap_dist_pct >= 0.985)
    jump = next(i for i, f in enumerate(frames) if f.lap == 4 and f.lap_dist_pct >= 0.02)
    shift = frames[jump].session_time - frames[cut].session_time
    rest = [replace(f, session_time=f.session_time - shift) for f in frames[jump:]]
    coach, out = run(frames[:cut] + rest, SPANS)
    assert coach.reference is not None and coach.reference.number == 2
    e3 = next(e for e in coach.evaluations if e.lap.number == 3)
    assert e3.promoted is False


def test_pit_entry_while_waiting_for_line_decides_without_buffering() -> None:
    # 카운터가 출발선 2틱 전에 바뀐 직후 피트 정차(출발선 전, 10분). 통과를 기다리는 동안
    # 정차 프레임을 쌓지 않고 첫 피트 프레임에서 3랩을 판정한다(정상 통과가 없으므로 후보 아님).
    frames = synthetic_session_frames([{}, {}, MISTAKE, {}])
    cross = next(i for i in range(1, len(frames)) if frames[i].lap == 4 and frames[i - 1].lap == 3)
    early = [replace(frames[cross - 2], lap=4), replace(frames[cross - 1], lap=4)]
    base = early[-1]
    stop = [
        replace(
            base,
            session_time=base.session_time + (k + 1) / 60,
            speed=0.0,
            on_pit_road=True,
            track_surface=1,
        )
        for k in range(36_000)
    ]
    coach = Coach(SPANS, L)
    out: list[Message] = []
    e3 = None
    for i, f in enumerate([*frames[: cross - 2], *early, *stop]):
        out += coach.feed(f)
        e3 = e3 or next((e for e in coach.evaluations if e.lap.number == 3), None)
        if e3 is not None and f.on_pit_road:
            assert e3.lap_time is not None  # 첫 피트 프레임에서 판정됨
            assert len(coach._head) <= 3  # pyright: ignore[reportPrivateUsage]
        if i > cross + 100:
            break
    assert e3 is not None and e3.promoted is False
    assert [m.template_id for m in out] == ["coach.brake_early"]


def test_new_reference_lap_reports_late_corner_deltas() -> None:
    # 2랩(첫 유효 랩)은 코너 1 실수로 느리고, 3랩은 정상이라 레퍼런스가 된다. 메시지는 없지만
    # 보고용으로 3랩의 출발선 코너 델타도 4랩에서 재서 붙인다.
    coach, out = run(synthetic_session_frames(sf_laps(1, brake_shift_m={1: -20})), SF_SPANS)
    assert out == []
    e3 = next(e for e in coach.evaluations if e.lap.number == 3)
    assert e3.promoted is True and e3.messages == []
    assert [d.corner for d in e3.deltas] == [1, 2, 3]
    assert abs(next(d for d in e3.deltas if d.corner == 3).loss_s) < 0.005


def test_seed_time_interpolated_when_recording_ends_in_next_lap() -> None:
    # 엔진처럼 첫 유효 랩(2)을 seed로 넘기고, 녹화는 3랩 중간에 끝난다. finish 뒤 seed 랩타임은
    # 출발선 통과를 보간한 값이다(마지막−첫 프레임이 아니라).
    frames = synthetic_session_frames([{}, {}, {}])
    frames = [f for f in frames if f.lap < 3 or f.lap_dist_pct < 0.5]
    splitter = LapSplitter()
    coach: Coach | None = None
    for f in frames:
        if coach is not None:
            coach.feed(f)
            continue
        lap = splitter.feed(f)
        if lap is not None and lap.valid:
            coach = Coach(SPANS, L, seed=lap, splitter=splitter)
    assert coach is not None and coach.reference_time is None
    coach.finish()
    i2 = next(i for i, f in enumerate(frames) if f.lap == 2)
    i3 = next(i for i, f in enumerate(frames) if f.lap == 3)
    expected = crossing_time(frames[i3 - 1], frames[i3]) - crossing_time(frames[i2 - 1], frames[i2])
    assert coach.reference_time == pytest.approx(expected, abs=1e-6)
    assert coach.reference is not None
    assert coach.reference_time != pytest.approx(coach.reference.lap_time, abs=1e-3)


def test_finish_right_after_handover_sets_seed_time() -> None:
    # seed를 넘겨받은 직후(그 뒤 feed가 한 번도 없음) 스트림이 끝나도 seed 랩타임을 보간한다.
    frames = synthetic_session_frames([{}, {}, {}])
    splitter = LapSplitter()
    coach: Coach | None = None
    i3 = 0
    for i, f in enumerate(frames):
        lap = splitter.feed(f)
        if lap is not None and lap.valid:
            coach, i3 = Coach(SPANS, L, seed=lap, splitter=splitter), i
            break
    assert coach is not None
    assert coach.finish() == []
    i2 = next(i for i, f in enumerate(frames) if f.lap == 2)
    expected = crossing_time(frames[i3 - 1], frames[i3]) - crossing_time(frames[i2 - 1], frames[i2])
    assert coach.reference_time == pytest.approx(expected, abs=1e-6)
