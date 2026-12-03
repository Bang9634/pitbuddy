import logging
import wave
from pathlib import Path

import numpy as np
import pytest

from pitbuddy.geometry import CornerSpan, SpeakZone
from pitbuddy.messages import Message, Priority
from pitbuddy.speech.scheduler import Scheduler, Utterance
from pitbuddy.speech.templates import Templates
from pitbuddy.speech.voicepack import VoicePack, build_voice_pack
from pitbuddy.telemetry.frame import Frame

TRACK_M = 5000.0
ZONES = [SpeakZone(0.92, 0.15), SpeakZone(0.35, 0.45)]
CORNERS = [CornerSpan(1, 0.20, 0.33), CornerSpan(2, 0.50, 0.90)]
BRAKE = {"corner": 3, "loss_s": 0.31, "distance_m": 10}
FULL_S = 4.4  # 강한 brake_early 렌더: 글자 40자 × 0.1초 + 간격 8 × 0.05초
SHORT_S = 1.65  # short 렌더: 글자 15자 × 0.1초 + 간격 3 × 0.05초


class FakeTTS:
    """글자 수 × 0.1초 길이의 무음 WAV를 16 kHz로 쓴다."""

    def synth(self, text: str, out: Path, lang: str) -> None:
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(np.zeros(len(text) * 1600, dtype="<i2").tobytes())


@pytest.fixture(scope="module")
def templates() -> Templates:
    return Templates.load("ko")


@pytest.fixture(scope="module")
def pack(templates: Templates, tmp_path_factory: pytest.TempPathFactory) -> VoicePack:
    folder = tmp_path_factory.mktemp("pack")
    build_voice_pack(templates, folder, FakeTTS())
    return VoicePack([folder])


def make(
    templates: Templates,
    pack: VoicePack,
    zones: list[SpeakZone] = ZONES,
    corners: list[CornerSpan] = CORNERS,
) -> Scheduler:
    return Scheduler(zones, corners, templates, pack, TRACK_M)


def frame(lap: int, pct: float, speed: float = 50.0, t: float = 10.0) -> Frame:
    return Frame(
        session_time=t,
        lap=lap,
        lap_dist=pct * TRACK_M,
        lap_dist_pct=pct,
        speed=speed,
        throttle=1.0,
        brake=0.0,
        steering=0.0,
        gear=5,
        fuel_level=50.0,
        on_pit_road=False,
    )


def coach(
    corner_start: float | None = 0.50,
    target_lap: int | None = 2,
    template_id: str = "coach.brake_early",
    priority: Priority = Priority.COACHING,
    created_at: float = 0.0,
    expires_at: float = 1000.0,
) -> Message:
    params = BRAKE if template_id == "coach.brake_early" else {"corner": 3, "loss_s": 0.31}
    return Message(
        template_id, params, priority, "strong", created_at, expires_at, corner_start, target_lap
    )


def test_pack_durations(templates: Templates, pack: VoicePack) -> None:
    m = coach()
    assert pack.duration(templates.render(m)) == pytest.approx(FULL_S)
    assert pack.duration(templates.render(m, "short")) == pytest.approx(SHORT_S)


def test_silent_outside_zone(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    s.submit([coach()])
    assert s.tick(frame(2, 0.25), busy=False) is None
    assert len(s.queued) == 1  # 코너 앞에 zone이 남아 있으니 기다린다


def test_speaks_in_zone_before_corner(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    m = coach()
    s.submit([m])
    u = s.tick(frame(2, 0.36), busy=False)
    assert isinstance(u, Utterance)
    assert (u.message, u.pieces, u.variant) == (m, templates.render(m), "full")
    assert u.duration == pytest.approx(FULL_S)
    assert s.queued == []
    assert s.tick(frame(2, 0.37), busy=False) is None  # 한 번만 말한다


def test_speaks_in_second_last_zone_too(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    s.submit([coach()])
    u = s.tick(frame(2, 0.05), busy=False)
    assert u is not None
    assert u.variant == "full"


def test_third_last_zone_waits(templates: Templates, pack: VoicePack) -> None:
    zones = [SpeakZone(0.05, 0.10), SpeakZone(0.20, 0.25), SpeakZone(0.35, 0.45)]
    s = make(templates, pack, zones, [CornerSpan(2, 0.50, 0.90)])
    s.submit([coach()])
    assert s.tick(frame(2, 0.06), busy=False) is None  # 코너 앞 세 번째 zone
    assert s.tick(frame(2, 0.21), busy=False) is not None  # 두 번째 zone


def test_entry_more_than_one_lap_ahead_waits(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    s.submit([coach()])  # 진입: 2랩 0.50
    assert s.tick(frame(1, 0.40), busy=False) is None  # 1.10랩 앞
    assert len(s.queued) == 1
    assert s.tick(frame(2, 0.36), busy=False) is not None


def test_zone_wrapping_sf(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    s.submit([coach(corner_start=0.20)])
    assert s.tick(frame(2, 0.05), busy=False) is not None


def test_zone_wrapping_sf_before_line(templates: Templates, pack: VoicePack) -> None:
    # 출발선을 걸친 zone의 앞부분(1랩 끝)도 2랩 0.20 진입 직전 zone이다.
    s = make(templates, pack)
    s.submit([coach(corner_start=0.20)])
    assert s.tick(frame(1, 0.95), busy=False) is not None


# 코너 1이 0.02에서 시작한다. 그 진입 직전 zone은 직전 랩 끝(0.85~0.98)에 있다.
NEAR_LINE_ZONES = [SpeakZone(0.85, 0.98), SpeakZone(0.60, 0.70), SpeakZone(0.35, 0.45)]
NEAR_LINE_CORNERS = [
    CornerSpan(1, 0.02, 0.10),
    CornerSpan(2, 0.50, 0.58),
    CornerSpan(3, 0.75, 0.80),
]


def test_corner_near_start_line_spoken_on_previous_lap(
    templates: Templates, pack: VoicePack
) -> None:
    zones, corners = NEAR_LINE_ZONES, NEAR_LINE_CORNERS
    s = make(templates, pack, zones, corners)
    m = coach(corner_start=0.02, target_lap=3)
    s.submit([m])
    assert s.tick(frame(2, 0.36), busy=False) is None  # 0.66랩 앞이지만 진입 앞 세 번째 zone
    u = s.tick(frame(2, 0.95), busy=False)
    assert u is not None
    assert u.message == m


def test_corner_near_start_line_not_spoken_on_target_lap(
    templates: Templates, pack: VoicePack
) -> None:
    zones, corners = NEAR_LINE_ZONES, NEAR_LINE_CORNERS
    s = make(templates, pack, zones, corners)
    s.submit([coach(corner_start=0.02, target_lap=3)])
    assert s.tick(frame(3, 0.36), busy=False) is None  # 3랩 0.02 진입은 이미 지났다
    assert s.queued == []
    assert s.tick(frame(3, 0.95), busy=False) is None


def test_dropped_after_target_corner_passed(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    s.submit([coach(corner_start=0.20)])
    assert s.tick(frame(2, 0.25), busy=False) is None
    assert s.queued == []
    assert s.tick(frame(2, 0.36), busy=False) is None
    assert s.tick(frame(3, 0.05), busy=False) is None


def test_too_close_retargets_to_next_lap(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    m = coach()  # 2랩 0.50 진입. 0.46에서는 앞에 말할 구간이 없다 → 3랩 진입으로 한 번 옮긴다
    s.submit([m])
    assert s.tick(frame(2, 0.46), busy=False) is None
    assert s.queued == [m]
    assert s.tick(frame(3, 0.05), busy=False) is not None  # 3랩 0.50 앞 두 번째 구간


def test_too_close_twice_drops(
    templates: Templates, pack: VoicePack, caplog: pytest.LogCaptureFixture
) -> None:
    s = make(templates, pack)
    s.submit([coach()])
    assert s.tick(frame(2, 0.46), busy=False) is None  # 한 번 옮김 → 3랩
    with caplog.at_level(logging.DEBUG, logger="pitbuddy.speech.scheduler"):
        assert s.tick(frame(3, 0.46), busy=False) is None  # 또 늦음 → 버림
    assert s.queued == []
    assert "coach.brake_early" in caplog.text


def test_lap_end_advice_for_corner_after_line_is_retargeted(
    templates: Templates, pack: VoicePack
) -> None:
    # Coach는 랩이 끝날 때 조언을 확정한다. 0.02 코너를 3랩 대상으로 3랩 0.001에 넣으면
    # 접근 구간이 이미 지났으므로 4랩 진입으로 옮겨 3랩 끝(0.95)에 말한다.
    s = make(templates, pack, NEAR_LINE_ZONES, NEAR_LINE_CORNERS)
    m = coach(corner_start=0.02, target_lap=3)
    s.submit([m])
    assert s.tick(frame(3, 0.001), busy=False) is None
    assert s.queued == [m]
    assert s.tick(frame(3, 0.36), busy=False) is None  # 4랩 0.02 앞 세 번째 구간
    u = s.tick(frame(3, 0.95), busy=False)
    assert u is not None
    assert u.message == m


def test_margin_blocks_tight_fit(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    s.submit([coach()])
    # zone 끝까지 50m, 30 m/s: 0.8 × 50 / 30 − 0.3 = 1.03초 < short 1.65초
    assert s.tick(frame(2, 0.44, speed=30.0), busy=False) is None
    assert len(s.queued) == 1


def test_short_variant_when_full_too_long(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    m = coach()
    s.submit([m])
    # zone 끝까지 100m, 30 m/s: 0.8 × 100 / 30 − 0.3 = 2.37초. full 4.4초 > 2.37 ≥ short 1.65초
    u = s.tick(frame(2, 0.43, speed=30.0), busy=False)
    assert u is not None
    assert u.variant == "short"
    assert u.pieces == templates.render(m, "short")
    assert u.duration == pytest.approx(SHORT_S)


def test_slow_speed_uses_10_mps_floor(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    s.submit([coach()])
    # zone 끝까지 100m, 속도 2 m/s → 10 m/s로 계산: 0.8 × 100 / 10 − 0.3 = 7.7초
    u = s.tick(frame(2, 0.43, speed=2.0), busy=False)
    assert u is not None
    assert u.variant == "full"


def test_corner_inside_zone_limits_time(templates: Templates, pack: VoicePack) -> None:
    corners = [*CORNERS, CornerSpan(9, 0.40, 0.48)]  # zone (0.35, 0.45)를 파고드는 코너
    s = make(templates, pack, corners=corners)
    s.submit([coach()])
    # 다음 코너 시작 0.40까지 200m: 0.8 × 200 / 50 − 0.3 = 2.9초 → short
    u = s.tick(frame(2, 0.36), busy=False)
    assert u is not None
    assert u.variant == "short"


def test_inside_corner_overlapping_zone_is_silent(templates: Templates, pack: VoicePack) -> None:
    corners = [*CORNERS, CornerSpan(9, 0.40, 0.48)]
    s = make(templates, pack, corners=corners)
    s.submit([coach(corner_start=None, target_lap=None)])
    assert s.tick(frame(2, 0.41), busy=False) is None
    assert len(s.queued) == 1


def test_expired_dropped(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    s.submit([coach(expires_at=20.0)])
    assert s.tick(frame(2, 0.25, t=21.0), busy=False) is None
    assert s.queued == []
    assert s.tick(frame(2, 0.36, t=22.0), busy=False) is None


def test_busy_blocks(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    s.submit([coach()])
    assert s.tick(frame(2, 0.36), busy=True) is None
    assert s.tick(frame(2, 0.37), busy=False) is not None


def test_message_without_corner_speaks_in_any_zone(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    s.submit([coach(corner_start=None, target_lap=None)])
    assert s.tick(frame(7, 0.95), busy=False) is not None


def test_priority_then_creation_order(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    late = coach(None, None, "coach.time_loss", Priority.COACHING, created_at=2.0)
    early = coach(None, None, "coach.time_loss", Priority.COACHING, created_at=1.0)
    urgent = coach(None, None, "coach.time_loss", Priority.URGENT, created_at=3.0)
    s.submit([late, early])
    s.submit([urgent])
    spoken = [s.tick(frame(2, 0.36), busy=False) for _ in range(3)]
    assert [u.message for u in spoken if u is not None] == [urgent, early, late]


def test_shorter_lower_priority_message_fills_gap(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    long = coach(None, None, priority=Priority.STRATEGY)  # short 1.65초
    quick = coach(None, None, "coach.time_loss", Priority.COACHING)
    s.submit([long, quick])
    # zone 끝까지 110m, 50 m/s: 0.8 × 110 / 50 − 0.3 = 1.46초.
    # brake_early short 1.65초는 안 들어가고,
    # time_loss short 1.2초(7조각: 글자 9자 + 간격 6)는 들어간다
    u = s.tick(frame(2, 0.428), busy=False)
    assert u is not None
    assert u.message == quick
    assert u.variant == "short"
    assert u.duration == pytest.approx(1.2)
    assert s.queued == [long]


def test_unassemblable_dropped(
    templates: Templates, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    s = make(templates, VoicePack([tmp_path]))
    s.submit([coach()])
    with caplog.at_level(logging.WARNING):
        assert s.tick(frame(2, 0.36), busy=False) is None
    assert s.queued == []
    assert "coach.brake_early" in caplog.text


def test_unrenderable_dropped(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    unknown = Message("coach.unknown", {"corner": 3}, Priority.COACHING, "strong", 0, 1000)
    too_big = Message(
        "coach.time_loss", {"corner": 3, "loss_s": 12345.0}, Priority.COACHING, "strong", 0, 1000
    )
    s.submit([unknown, too_big])
    assert s.tick(frame(2, 0.36), busy=False) is None
    assert s.queued == []


def test_waiting_urgent_blocks_lower_priority(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    urgent = coach(None, None, priority=Priority.URGENT)  # short 1.65초
    quick = coach(None, None, "coach.time_loss", Priority.COACHING)  # short 1.2초
    s.submit([urgent, quick])
    assert s.tick(frame(2, 0.428), busy=False) is None  # 1.46초: 긴급이 안 들어가니 아무것도 안 함
    assert s.queued == [urgent, quick]
    u = s.tick(frame(2, 0.36), busy=False)
    assert u is not None
    assert u.message == urgent


def test_ineligible_urgent_does_not_block(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    urgent = coach(corner_start=0.50, target_lap=5, priority=Priority.URGENT)  # 아직 먼 진입
    quick = coach(None, None, "coach.time_loss", Priority.COACHING)
    s.submit([urgent, quick])
    u = s.tick(frame(2, 0.36), busy=False)
    assert u is not None
    assert u.message == quick


def test_wrapping_zone_counted_again_before_target(templates: Templates, pack: VoicePack) -> None:
    # 지금 있는 zone(0.90~0.15)이 같은 랩 0.90에 다시 나오므로, 0.985 진입 앞 세 번째 구간이다.
    zones = [SpeakZone(0.90, 0.15), SpeakZone(0.45, 0.60)]
    corners = [CornerSpan(1, 0.985, 0.03), CornerSpan(2, 0.20, 0.40)]
    s = make(templates, pack, zones, corners)
    s.submit([coach(corner_start=0.985, target_lap=2)])
    assert s.tick(frame(2, 0.05), busy=False) is None
    assert s.tick(frame(2, 0.50), busy=False) is not None  # 두 번째 구간


def test_pct_one_is_end_of_lap(templates: Templates, pack: VoicePack) -> None:
    # 2랩 pct 1.0 = 2랩 끝(= 3랩 0.0). 2랩 0.20 진입은 지났고, 3랩 0.20 진입은 0.2랩 앞이다.
    s = make(templates, pack)
    passed = coach(corner_start=0.20, target_lap=2)
    s.submit([passed])
    assert s.tick(frame(2, 1.0), busy=False) is None
    assert s.queued == []
    upcoming = coach(corner_start=0.20, target_lap=3)
    s.submit([upcoming])
    u = s.tick(frame(2, 1.0), busy=False)
    assert u is not None
    assert u.message == upcoming


def test_zone_inside_corner_is_not_an_approach_window(
    templates: Templates, pack: VoicePack
) -> None:
    # 트랙 파일 zone (0.42, 0.46)이 코너 9 안에 통째로 들어 있으면 말할 구간이 아니다.
    # 그래서 0.10은 0.50 진입 앞 두 번째 구간(0.05~0.15 다음은 0.20~0.35뿐)이다.
    zones = [SpeakZone(0.05, 0.15), SpeakZone(0.20, 0.35), SpeakZone(0.42, 0.46)]
    corners = [CornerSpan(9, 0.40, 0.48), CornerSpan(2, 0.50, 0.90)]
    s = make(templates, pack, zones, corners)
    s.submit([coach()])
    assert s.tick(frame(2, 0.10), busy=False) is not None


def test_full_lap_zone_has_a_lap_of_room(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack, [SpeakZone(0.0, 1.0)], [])
    s.submit([coach(None, None)])
    u = s.tick(frame(2, 0.0), busy=False)
    assert u is not None
    assert u.variant == "full"


def test_coaching_cap_counts_played_lap(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack)
    moved = coach()  # 2랩 0.46에서 늦어 3랩 0.50 진입으로 옮겨진다
    s.submit([moved])
    assert s.tick(frame(2, 0.46), busy=False) is None
    tip_b = coach(None, None, "coach.time_loss", created_at=1.0)
    tip_c = coach(None, None, "coach.time_loss", created_at=2.0)
    s.submit([tip_b, tip_c])  # 3랩에 말할 수 있는 코칭이 셋
    played = [s.tick(frame(3, 0.36), busy=False) for _ in range(3)]
    assert [u.message for u in played if u is not None] == [moved, tip_b]
    assert played[2] is None
    assert s.queued == [tip_c]
    # 상한은 코칭에만: 긴급은 같은 랩에도 말한다
    urgent = coach(None, None, "coach.time_loss", Priority.URGENT, created_at=3.0)
    s.submit([urgent])
    u = s.tick(frame(3, 0.37), busy=False)
    assert u is not None
    assert u.message == urgent
    # 다음 랩에는 다시 말한다
    u = s.tick(frame(4, 0.36), busy=False)
    assert u is not None
    assert u.message == tip_c


def test_coaching_cap_setting(templates: Templates, pack: VoicePack) -> None:
    s = Scheduler(ZONES, CORNERS, templates, pack, TRACK_M, max_coaching_per_lap=1)
    s.submit([coach(None, None, created_at=1.0), coach(None, None, created_at=2.0)])
    assert s.tick(frame(2, 0.36), busy=False) is not None
    assert s.tick(frame(2, 0.36), busy=False) is None
    assert s.tick(frame(3, 0.36), busy=False) is not None


def test_full_lap_zone_room_near_line(templates: Templates, pack: VoicePack) -> None:
    s = make(templates, pack, [SpeakZone(0.0, 1.0)], [])
    s.submit([coach(None, None)])
    u = s.tick(frame(2, 0.995), busy=False)
    assert u is not None
    assert u.variant == "full"


def test_window_start_membership_is_exact(templates: Templates, pack: VoicePack) -> None:
    # 진행도 2.01 − 0.01을 1로 나눈 나머지는 부동소수점 오차로 0.9999…가 된다.
    s = make(templates, pack, [SpeakZone(0.01, 0.09)], [CornerSpan(1, 0.10, 0.50)])
    m = coach(corner_start=0.10, target_lap=2)
    s.submit([m])
    u = s.tick(frame(2, 0.01), busy=False)
    assert u is not None
    assert u.message == m


def test_duplicate_zones_counted_once(templates: Templates, pack: VoicePack) -> None:
    zones = [SpeakZone(0.92, 0.15), SpeakZone(0.35, 0.45), SpeakZone(0.35, 0.45)]
    s = make(templates, pack, zones)
    s.submit([coach()])
    assert s.tick(frame(2, 0.05), busy=False) is not None  # 0.50 진입 앞 두 번째 구간


def test_overlapping_zones_count_as_one_window(templates: Templates, pack: VoicePack) -> None:
    # 같은 직선을 겹치는 세 구간으로 적어도 접근 구간 하나로 센다.
    zones = [
        SpeakZone(0.92, 0.15),
        SpeakZone(0.35, 0.42),
        SpeakZone(0.38, 0.45),
        SpeakZone(0.40, 0.44),
    ]
    s = make(templates, pack, zones)
    s.submit([coach()])
    assert s.tick(frame(2, 0.05), busy=False) is not None  # 0.50 진입 앞 두 번째 구간


def test_adjacent_zones_across_line_merge(templates: Templates, pack: VoicePack) -> None:
    # 0.90–1.0과 0.0–0.15는 출발선에서 이어지는 한 직선이다.
    zones = [SpeakZone(0.90, 0.0), SpeakZone(0.0, 0.15), SpeakZone(0.35, 0.45)]
    s = make(templates, pack, zones)
    s.submit([coach()])
    assert s.tick(frame(2, 0.05), busy=False) is not None


def test_union_merges_all_overlaps_across_line(templates: Templates, pack: VoicePack) -> None:
    zones = [
        SpeakZone(0.92, 0.15),
        SpeakZone(0.01, 0.02),
        SpeakZone(0.04, 0.20),
        SpeakZone(0.35, 0.45),
    ]
    s = make(templates, pack, zones)
    s.submit([coach()])
    assert s.tick(frame(2, 0.005), busy=False) is not None  # 0.92–0.20 하나 + 0.35–0.45


def test_missing_clips_already_reported_are_skipped_silently(
    templates: Templates, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # 팩을 불러올 때(preload) 빠진 조각을 한 번 경고했으면, 그 조각 때문에 조립할 수 없는 메시지는
    # 재생 중에 경고 없이 버린다.
    pack = VoicePack([tmp_path])
    pack.preload(templates.all_pieces())  # 여기서 한 번 경고
    caplog.clear()
    s = make(templates, pack)
    s.submit([coach()])
    with caplog.at_level(logging.WARNING):
        assert s.tick(frame(2, 0.36), busy=False) is None
    assert s.queued == []
    assert caplog.records == []


def test_unrenderable_still_warns_after_preload(
    templates: Templates, pack: VoicePack, caplog: pytest.LogCaptureFixture
) -> None:
    s = make(templates, pack)
    too_big = Message(
        "coach.time_loss", {"corner": 3, "loss_s": 12345.0}, Priority.COACHING, "strong", 0, 1000
    )
    s.submit([too_big])
    with caplog.at_level(logging.WARNING):
        assert s.tick(frame(2, 0.36), busy=False) is None
    assert "coach.time_loss" in caplog.text
