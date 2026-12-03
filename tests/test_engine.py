"""엔진 수용 테스트: 합성 세션을 엔진에 넣어 실제로 말한 기록(SpokenRecord)을 검사한다.

기대값은 합성 생성 조건에서 정한다(어느 코너의 브레이크를 몇 m 일찍 밟았는지 등).
코너 안 무발화는 엔진이 쓰는 코너가 아니라 합성 트랙의 실제 코너 구간과 대조한다.
"""

import time
import wave
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pitbuddy.engine as engine_module
from pitbuddy.cli import main
from pitbuddy.engine import Engine, EngineStartError, SpokenRecord
from pitbuddy.geometry import CornerSpan, SpeakZone
from pitbuddy.messages import Priority
from pitbuddy.speech.player import SilentPlayer
from pitbuddy.speech.templates import Templates
from pitbuddy.speech.voicepack import build_voice_pack
from pitbuddy.telemetry.frame import Frame, SessionInfo
from pitbuddy.telemetry.npz import write_npz
from pitbuddy.track import TrackFile
from tests.synthetic import (
    CORNERS,
    SyntheticCorner,
    synthetic_session,
    synthetic_session_frames,
)

SF_CORNERS = [
    SyntheticCorner(0.20, 0.30, 90),
    SyntheticCorner(0.50, 0.60, 120),
    SyntheticCorner(0.985, 0.06, 90),  # 3번: 출발선을 넘는 코너
]

# 1랩 아웃랩(무효), 2랩 첫 유효 랩(레퍼런스), 3랩 같은 주행, 4랩 코너 2를 15m·코너 3을 6m 일찍
# 브레이크, 5·6랩 정상(4랩 조언을 5랩에서 말하는 것을 관찰).
MAIN = [{}, {}, {}, {"brake_shift_m": {2: -15, 3: -6}}, {}, {}]


class FakeTTS:
    """글자 수 × rate초 길이의 무음 WAV."""

    def __init__(self, rate: float = 0.1) -> None:
        self.rate = rate

    def synth(self, text: str, out: Path, lang: str) -> None:
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(np.zeros(round(len(text) * self.rate * 16000), dtype="<i2").tobytes())


@pytest.fixture(scope="module")
def pack_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("voices-ko")
    build_voice_pack(Templates.load("ko"), folder, FakeTTS())
    return folder


@pytest.fixture(scope="module")
def slow_pack_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """말이 느린 팩(글자당 0.2초): 한 구간에 하나만 들어가 조언이 다음 랩으로 밀리기 쉽다."""
    folder = tmp_path_factory.mktemp("voices-ko-slow")
    build_voice_pack(Templates.load("ko"), folder, FakeTTS(0.2))
    return folder


class ListSource:
    def __init__(self, frames: list[Frame], session: SessionInfo | None = None) -> None:
        self._frames = frames
        self._session = session or synthetic_session()

    @property
    def session(self) -> SessionInfo:
        return self._session

    @property
    def realtime(self) -> bool:
        return False

    def frames(self) -> Iterator[Frame]:
        yield from self._frames


def run_engine(
    frames: list[Frame],
    pack: Path,
    *,
    player: Any = None,
    max_per_lap: int = 2,
    track_dirs: list[Path] | None = None,
) -> Engine:
    engine = Engine(
        ListSource(frames),
        lang="ko",
        pack_dirs=[pack],
        track_dirs=track_dirs or [],
        player=player or SilentPlayer(),
        max_per_lap=max_per_lap,
    )
    engine.run()
    return engine


def unrolled_corners(corners: list[SyntheticCorner], laps: int) -> list[tuple[float, float]]:
    """랩마다 펼친 코너 구간 [lap + start, lap + end). 출발선을 넘는 코너는 다음 랩까지."""
    out: list[tuple[float, float]] = []
    for lap in range(laps + 2):
        for c in corners:
            end = c.end_pct if c.end_pct > c.start_pct else c.end_pct + 1.0
            out.append((lap + c.start_pct, lap + end))
    return out


def assert_never_inside_corner(
    records: list[SpokenRecord], corners: list[SyntheticCorner], laps: int
) -> None:
    for r in records:
        assert r.end_progress >= r.start_progress
        for a, b in unrolled_corners(corners, laps):
            assert r.end_progress <= a or r.start_progress >= b, (r, (a, b))


def coaching_per_lap(records: list[SpokenRecord]) -> Counter[int]:
    return Counter(r.start_lap for r in records if r.priority == Priority.COACHING)


@pytest.fixture(scope="module")
def main_run(pack_dir: Path) -> Engine:
    return run_engine(synthetic_session_frames(MAIN), pack_dir)


def test_speech_actually_happens(main_run: Engine) -> None:
    assert len(main_run.records) >= 1


def test_never_speaks_inside_corner(main_run: Engine) -> None:
    assert_never_inside_corner(main_run.records, CORNERS, len(MAIN))


def test_records_carry_evaluation_and_target_laps(main_run: Engine) -> None:
    # 4랩의 실수 → 4랩 평가에서 고른 조언, 대상은 5랩 진입, 5랩에서 재생
    assert [(r.evaluated_lap, r.target_lap, r.start_lap) for r in main_run.records] == [
        (4, 5, 5),
        (4, 5, 5),
    ]
    for r in main_run.records:
        assert r.end_time > r.start_time
        assert 5.0 <= r.start_progress < r.end_progress < 6.0


def test_speaks_about_worst_corner(main_run: Engine) -> None:
    # 코너 2를 15m, 코너 3을 6m 일찍 밟았다 → 코너 2의 손실이 더 크다
    first = main_run.records[0]
    assert first.template_id == "coach.brake_early"
    assert first.params["corner"] == 2
    assert first.params["distance_m"] == 10  # 15m 차이, 상한 10m
    second = main_run.records[1]
    assert second.params["corner"] == 3
    assert second.params["distance_m"] == 6


def test_no_forced_stops_on_synthetic(main_run: Engine) -> None:
    assert [r for r in main_run.records if r.forced_stop] == []


def test_at_most_two_coaching_per_lap(main_run: Engine, slow_pack_dir: Path) -> None:
    assert max(coaching_per_lap(main_run.records).values()) <= 2


def competing_session() -> tuple[list[Frame], tuple[float, float]]:
    """재지정된 조언과 새 조언이 같은 재생 랩에서 경쟁하는 세션.

    3·4랩에서 세 코너 모두 손실이 다른 실수. 말이 느린 팩(글자당 0.2초)이라 3랩 조언 중 하나는
    접근 구간을 놓쳐 다음 진입으로 옮겨지고, 4랩 0.55부터 랩 끝까지 다른 소리가 나서(busy) 4랩에서는
    말하지 못한다 → 5랩에서 4랩의 새 조언 2개와 함께 기다린다.
    """
    laps: list[dict[str, Any]] = [
        {},
        {},
        {"brake_shift_m": {1: -9, 2: -15, 3: -12}},
        {"brake_shift_m": {1: -12, 2: -9, 3: -15}},
        {},
        {},
        {},
    ]
    frames = synthetic_session_frames(laps)
    t0 = next(f.session_time for f in frames if f.lap == 4 and f.lap_dist_pct >= 0.55)
    t1 = next(f.session_time for f in frames if f.lap == 5)
    return frames, (t0, t1)


@pytest.mark.parametrize("cap", [2, 1])
def test_cap_holds_when_retargeted_and_new_advice_compete(slow_pack_dir: Path, cap: int) -> None:
    frames, (t0, t1) = competing_session()
    engine = run_engine(frames, slow_pack_dir, player=BlockingPlayer(t0, t1), max_per_lap=cap)
    records = engine.records
    per_lap = coaching_per_lap(records)
    assert records and max(per_lap.values()) <= cap
    assert_never_inside_corner(records, CORNERS, 7)
    if cap == 1:
        return
    # 경쟁이 실제로 일어났다: 5랩에 3랩에서 고른(원래 4랩 대상) 조언과 4랩의 새 조언이 함께 있고,
    # 상한에 걸린 4랩 조언 하나는 다음 랩으로 밀렸다.
    lap5 = [r for r in records if r.start_lap == 5]
    assert per_lap[5] == 2
    assert [(r.evaluated_lap, r.target_lap) for r in lap5] == [(3, 4), (4, 5)]
    pushed = [r for r in records if r.evaluated_lap == 4 and r.start_lap > 5]
    assert len(pushed) == 1


def test_cap_setting_one(pack_dir: Path) -> None:
    engine = run_engine(synthetic_session_frames(MAIN), pack_dir, max_per_lap=1)
    assert len(engine.records) == 1
    assert engine.records[0].params["corner"] == 2
    assert max(coaching_per_lap(engine.records).values()) <= 1


def test_forced_stop_path(pack_dir: Path) -> None:
    # 5랩에서 코너 3 조언을 0.30 구간에서 말하기 시작한 직후, 차가 순간적으로 코너 2 안(0.52)으로
    # 들어간다(0.32~0.52 프레임을 빼고 이후 시각을 당김 = 급가속/프레임 누락).
    frames = synthetic_session_frames(MAIN)
    gap = [i for i, f in enumerate(frames) if f.lap == 5 and 0.32 <= f.lap_dist_pct < 0.52]
    lo, hi = gap[0], gap[-1] + 1
    shift = frames[hi].session_time - frames[lo].session_time
    frames = frames[:lo] + [replace(f, session_time=f.session_time - shift) for f in frames[hi:]]
    stopped_at = frames[lo]  # 처음 관측된 코너 안 프레임
    engine = run_engine(frames, pack_dir)
    forced = [r for r in engine.records if r.forced_stop]
    assert len(forced) == 1
    r = forced[0]
    assert r.params["corner"] == 3
    assert r.start_lap == 5 and r.start_progress < 5.32
    assert r.end_time == stopped_at.session_time
    assert r.end_progress == stopped_at.lap + stopped_at.lap_dist_pct  # 보정하지 않은 실제 위치


def test_sf_corner_session_acceptance(pack_dir: Path) -> None:
    # 출발선을 넘는 코너 3. 4랩에서 코너 2(-15m)·코너 3(-8m) 실수.
    laps: list[dict[str, Any]] = [{"corners": SF_CORNERS} for _ in range(7)]
    laps[3] = {"corners": SF_CORNERS, "brake_shift_m": {2: -15, 3: -8}}
    engine = run_engine(synthetic_session_frames(laps), pack_dir)
    records = engine.records
    assert len(records) >= 1
    assert_never_inside_corner(records, SF_CORNERS, len(laps))
    assert max(coaching_per_lap(records).values()) <= 2
    assert [r for r in records if r.forced_stop] == []
    assert {r.params["corner"] for r in records} == {2, 3}
    assert all(r.evaluated_lap == 4 for r in records)


def skew_counter(frames: list[Frame], shift: int) -> list[Frame]:
    """랩 카운터를 shift프레임 어긋나게 한다(음수 = 출발선보다 일찍, 양수 = 늦게 바뀜)."""
    out = list(frames)
    cuts = [i for i in range(1, len(frames)) if frames[i].lap != frames[i - 1].lap]
    for i in cuts:
        if shift < 0:
            for k in range(i + shift, i):
                out[k] = replace(frames[k], lap=frames[i].lap)
        else:
            for k in range(i, i + shift):
                out[k] = replace(frames[k], lap=frames[i - 1].lap)
    return out


@pytest.mark.parametrize("shift", [-2, 2])
def test_counter_skew_session(main_run: Engine, pack_dir: Path, shift: int) -> None:
    frames = synthetic_session_frames(MAIN)
    skewed = skew_counter(frames, shift)
    assert skewed != frames
    engine = run_engine(skewed, pack_dir)
    assert engine.records == main_run.records


def test_first_valid_lap_becomes_reference(pack_dir: Path) -> None:
    engine = run_engine(synthetic_session_frames([{}, {}, {}, {}]), pack_dir)
    assert engine.coach is not None
    assert engine.coach.reference is not None and engine.coach.reference.number == 2
    assert engine.records == []


def test_no_new_playback_inside_corner(pack_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 파일 로더는 코너와 겹치는 zone을 거부하므로 메모리에서 주입한다.
    spans = [CornerSpan(i, c.start_pct, c.end_pct) for i, c in enumerate(CORNERS, start=1)]
    track = TrackFile(
        track_id=999999,
        config="",
        name="Overlapping",
        corners=spans,
        speak_zones=[SpeakZone(0.25, 0.55), SpeakZone(0.85, 0.22), SpeakZone(0.52, 0.58)],
    )
    monkeypatch.setattr(engine_module, "find_track_file", lambda session, dirs: track)
    engine = run_engine(synthetic_session_frames(MAIN), pack_dir)
    assert engine.records  # 코너 밖 부분에서는 말한다
    for r in engine.records:
        pct = r.start_progress % 1.0
        assert not any(c.start_pct <= pct < c.end_pct for c in spans), r
    assert_never_inside_corner(engine.records, CORNERS, len(MAIN))


def test_track_file_corners_used_without_seed(
    pack_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spans = [CornerSpan(i, c.start_pct, c.end_pct) for i, c in enumerate(CORNERS, start=1)]
    track = TrackFile(
        999999, "", "Synthetic", spans, [SpeakZone(0.31, 0.49), SpeakZone(0.61, 0.79)]
    )
    monkeypatch.setattr(engine_module, "find_track_file", lambda session, dirs: track)
    engine = run_engine(synthetic_session_frames(MAIN), pack_dir)
    assert engine.coach is not None and engine.coach.reference is not None
    assert engine.coach.reference.number == 2
    assert [r.params["corner"] for r in engine.records] == [2, 3]


def test_missing_voice_pack_is_error(tmp_path: Path) -> None:
    frames = synthetic_session_frames([{}])
    with pytest.raises(EngineStartError, match="음성 팩"):
        Engine(
            ListSource(frames),
            lang="ko",
            pack_dirs=[tmp_path / "없음"],
            track_dirs=[],
            player=SilentPlayer(),
        ).run()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(EngineStartError, match="음성 팩"):
        Engine(
            ListSource(frames), lang="ko", pack_dirs=[empty], track_dirs=[], player=SilentPlayer()
        ).run()


def test_silent_session_is_not_an_error(pack_dir: Path) -> None:
    engine = run_engine(synthetic_session_frames([{}, {"off_track": True}]), pack_dir)
    assert engine.records == []
    assert engine.coach is None


class BlockingPlayer(SilentPlayer):
    """[t0, t1) 동안 다른 소리가 나는 것처럼 busy를 돌려준다."""

    def __init__(self, t0: float, t1: float) -> None:
        super().__init__()
        self.window = (t0, t1)

    def busy(self, now: float) -> bool:
        return super().busy(now) or self.window[0] <= now < self.window[1]


def test_selected_but_unplayed_not_suppressed(pack_dir: Path) -> None:
    # 4·5·6랩 모두 코너 2 실수. 모두 말하면 6랩 조언은 직전 두 유효 랩(4·5)에서 말했으므로 억제.
    mistake = {"brake_shift_m": {2: -15}}
    laps = [{}, {}, {}, mistake, dict(mistake), dict(mistake), {}, {}]
    frames = synthetic_session_frames(laps)
    played = run_engine(frames, pack_dir)
    assert played.coach is not None
    e6 = next(e for e in played.coach.evaluations if e.lap.number == 6)
    assert e6.messages == []
    assert [r.evaluated_lap for r in played.records] == [4, 5]

    # 5랩 내내 다른 소리가 나서 4랩 조언을 말하지 못하면, 6랩 조언은 억제되지 않는다.
    lap5 = [f.session_time for f in frames if f.lap == 5]
    blocked = run_engine(frames, pack_dir, player=BlockingPlayer(lap5[0], lap5[-1] + 1))
    assert blocked.coach is not None
    e6 = next(e for e in blocked.coach.evaluations if e.lap.number == 6)
    assert [m.params["corner"] for m in e6.messages] == [2]
    assert [r.evaluated_lap for r in blocked.records] == [5, 6]


def test_nan_position_blocks_playback(pack_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 한 바퀴 전체가 말할 구간인 트랙에서도 위치가 NaN인 프레임에서는 재생을 시작하지 않는다.
    track = TrackFile(999999, "", "Open", [CornerSpan(1, 0.50, 0.60)], [SpeakZone(0.0, 1.0)])
    monkeypatch.setattr(engine_module, "find_track_file", lambda session, dirs: track)
    frames = synthetic_session_frames(MAIN)
    nan_from = next(i for i, f in enumerate(frames) if f.lap == 5)
    nan_frames = [
        replace(f, lap_dist_pct=float("nan")) if f.lap == 5 and f.lap_dist_pct < 0.45 else f
        for f in frames
    ]
    assert nan_from < len(frames)
    engine = run_engine(nan_frames, pack_dir)
    for r in engine.records:
        assert not (r.start_lap == 5 and r.start_progress % 1.0 < 0.45)


def test_pace_sleeps_to_session_time(pack_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    sleeps: list[float] = []

    def fake_sleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    monkeypatch.setattr(engine_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(engine_module.time, "sleep", fake_sleep)
    frames = synthetic_session_frames([{}])[:5]
    Engine(
        ListSource(frames),
        lang="ko",
        pack_dirs=[pack_dir],
        track_dirs=[],
        player=SilentPlayer(),
        pace=True,
    ).run()
    # 절대 마감: 첫 프레임 기준 k/60초 뒤
    assert now[0] == pytest.approx(100.0 + frames[-1].session_time - frames[0].session_time)
    assert len(sleeps) == 4


def write_session(tmp_path: Path, laps: list[dict[str, Any]]) -> Path:
    path = tmp_path / "s.npz"
    write_npz(path, synthetic_session(), synthetic_session_frames(laps))
    return path


def test_replay_fast_cli(
    tmp_path: Path, pack_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_session(tmp_path, MAIN)
    assert main(["replay", str(path), "--voices", str(pack_dir), "--fast"]) == 0
    out = capsys.readouterr().out
    assert "발화 2개" in out
    assert "coach.brake_early" in out
    assert "corner=2" in out and "distance_m=10" in out


def test_replay_missing_voices_is_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_session(tmp_path, [{}, {}])
    monkeypatch.chdir(tmp_path)  # 기본 경로 voices/ko가 없다
    assert main(["replay", str(path), "--fast"]) == 1
    err = capsys.readouterr().err
    assert "음성 팩" in err and str(Path("voices") / "ko") in err


def teleport_session() -> list[Frame]:
    """2랩 98.5%에서 한 틱 만에 3랩 2%로(견인·순간이동, 카운터 +1). 이후 시각은 당긴다."""
    frames = synthetic_session_frames([{}, {}, {}, {}, {}, {}])
    cut = next(i for i, f in enumerate(frames) if f.lap == 2 and f.lap_dist_pct >= 0.985)
    jump = next(i for i, f in enumerate(frames) if f.lap == 3 and f.lap_dist_pct >= 0.02)
    shift = frames[jump].session_time - frames[cut].session_time
    return frames[:cut] + [replace(f, session_time=f.session_time - shift) for f in frames[jump:]]


def test_seed_needs_normal_finishing_crossing(pack_dir: Path) -> None:
    # 2랩은 순간이동으로 끝나 seed가 아니다. 3랩도 그 순간이동으로 시작했으므로 아니고, 정상으로
    # 시작·끝난 4랩이 seed가 된다.
    engine = run_engine(teleport_session(), pack_dir)
    assert engine.coach is not None and engine.coach.reference is not None
    assert engine.coach.reference.number == 4


def test_analyze_seed_needs_normal_finishing_crossing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "t.npz"
    write_npz(path, synthetic_session(), teleport_session())
    assert main(["analyze", str(path)]) == 0
    out = capsys.readouterr().out
    assert "랩 4" in out and "레퍼런스(첫 유효 랩)" in out
    seed_line = next(line for line in out.splitlines() if "레퍼런스(첫 유효 랩)" in line)
    assert seed_line.startswith("랩 4 ")


def test_session_caches_released_after_run(pack_dir: Path) -> None:
    import gc
    import weakref

    from pitbuddy.analysis import compare, corners

    engine = run_engine(synthetic_session_frames([{}, {}, {}, {}]), pack_dir)
    assert engine.coach is not None and engine.coach.reference is not None
    seed = weakref.ref(engine.coach.reference)
    assert compare._COLUMNS == {}  # pyright: ignore[reportPrivateUsage]
    assert corners._last_resample is None  # pyright: ignore[reportPrivateUsage]
    del engine
    gc.collect()
    assert seed() is None  # 끝난 세션의 랩이 모듈 캐시에 남지 않는다


def test_run_twice_starts_fresh(pack_dir: Path) -> None:
    engine = Engine(
        ListSource(synthetic_session_frames(MAIN)),
        lang="ko",
        pack_dirs=[pack_dir],
        track_dirs=[],
        player=SilentPlayer(),
    )
    engine.run()
    first, coach = engine.records, engine.coach
    assert coach is not None
    engine.run()
    assert engine.records == first and len(first) == 2
    assert engine.coach is not coach  # 이전 세션의 Coach·기록을 이어 쓰지 않는다
    assert engine.coach is not None
    assert [e.lap.number for e in engine.coach.evaluations] == [3, 4, 5]
    assert [e.lap.number for e in coach.evaluations] == [3, 4, 5]


class RecordingPlayer(SilentPlayer):
    def __init__(self) -> None:
        super().__init__()
        self.closed: list[float] = []

    def close(self, now: float) -> None:
        self.closed.append(now)
        super().close(now)


def test_player_closed_even_for_empty_stream(pack_dir: Path) -> None:
    player = RecordingPlayer()
    run_engine([], pack_dir, player=player)
    assert player.closed == [0.0]


def test_replay_device_error_exits_1(
    tmp_path: Path,
    pack_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from tests.test_player import FakeSoundDevice

    monkeypatch.setitem(sys.modules, "sounddevice", FakeSoundDevice(fail_play=True))
    monkeypatch.setattr(engine_module.time, "sleep", lambda s: None)
    path = write_session(tmp_path, MAIN)
    assert main(["replay", str(path), "--voices", str(pack_dir)]) == 1
    err = capsys.readouterr().err
    assert "오디오" in err and "Invalid device" in err and "--fast" in err
    assert "Traceback" not in err


def test_replay_missing_device_exits_1(
    tmp_path: Path,
    pack_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from tests.test_player import FakeSoundDevice

    monkeypatch.setitem(sys.modules, "sounddevice", FakeSoundDevice(no_device=True))
    path = write_session(tmp_path, MAIN)
    assert main(["replay", str(path), "--voices", str(pack_dir)]) == 1
    assert "--fast" in capsys.readouterr().err


class AudioPlayer(SilentPlayer):
    """재생한 오디오를 모아 둔다."""

    def __init__(self) -> None:
        super().__init__()
        self.played: list[np.ndarray[Any, Any]] = []

    def play(self, audio: Any, utt: Any, at: float) -> None:
        self.played.append(audio)
        super().play(audio, utt, at)


def override_dir(tmp_path: Path) -> Path:
    """코너 번호 "이"(2) 조각 하나만 든 사용자 폴더. 값이 1234인 소리라 쓰였는지 알 수 있다."""
    from pitbuddy.speech.voicepack import write_wav

    custom = tmp_path / "custom"
    custom.mkdir()
    write_wav(custom / "num.이.wav", np.full(2400, 1234, dtype=np.int16))
    return custom


def test_override_dir_with_default_pack(tmp_path: Path, pack_dir: Path) -> None:
    player = AudioPlayer()
    engine = Engine(
        ListSource(synthetic_session_frames(MAIN)),
        lang="ko",
        pack_dirs=[override_dir(tmp_path), pack_dir],
        track_dirs=[],
        player=player,
    )
    engine.run()
    assert [r.params["corner"] for r in engine.records] == [2, 3]  # 나머지 조각은 기본 팩에서
    assert any(bool((a == 1234).any()) for a in player.played)  # 코너 2 조언에 덮어쓴 조각


def test_replay_voices_fall_back_to_default_dir(
    tmp_path: Path,
    pack_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # --voices로 조각 하나만 덮어써도 기본 폴더 voices/<lang>의 나머지 조각을 쓴다.
    import shutil

    shutil.copytree(pack_dir, tmp_path / "voices" / "ko")
    custom = override_dir(tmp_path)
    path = write_session(tmp_path, MAIN)
    monkeypatch.chdir(tmp_path)
    assert main(["replay", str(path), "--voices", str(custom), "--fast"]) == 0
    assert "발화 2개" in capsys.readouterr().out


class FlipPlayer(SilentPlayer):
    """같은 시각에 busy를 두 번째 부르면 False(첫 호출과 둘째 호출 사이에 장치가 끝난 것처럼)."""

    def __init__(self) -> None:
        super().__init__()
        self.plays = 0
        self._last_now: float | None = None

    def play(self, audio: Any, utt: Any, at: float) -> None:
        self.plays += 1
        super().play(audio, utt, at)

    def busy(self, now: float) -> bool:
        again = now == self._last_now
        self._last_now = now
        return False if again else super().busy(now)


def test_busy_sampled_once_per_tick(pack_dir: Path) -> None:
    # 한 틱 안에서 busy를 여러 번 읽으면 기록을 닫지 않은 채 새 재생을 시작해 기록이 사라질 수 있다.
    # 4랩 코너 1·2 실수: 5랩 시작에서 두 조언이 연달아 말할 자격을 가진다.
    laps: list[dict[str, Any]] = [{}, {}, {}, {"brake_shift_m": {1: -12, 2: -15}}, {}, {}]
    player = FlipPlayer()
    engine = run_engine(synthetic_session_frames(laps), pack_dir, player=player)
    assert player.plays == 2
    assert len(engine.records) == player.plays
    first, second = engine.records
    assert second.start_time >= first.end_time  # 겹쳐 재생하지 않음


def early_counter_with_nan(frames: list[Frame], lap: int) -> list[Frame]:
    """lap → lap+1 카운터가 2프레임 일찍 바뀌고, 바뀌는 프레임의 위치가 NaN."""
    out = list(frames)
    b = next(i for i, f in enumerate(frames) if f.lap == lap + 1)
    out[b - 2] = replace(frames[b - 2], lap=lap + 1, lap_dist_pct=float("nan"))
    out[b - 1] = replace(frames[b - 1], lap=lap + 1)
    return out


def test_seed_pending_until_crossing_can_be_judged(pack_dir: Path) -> None:
    frames = early_counter_with_nan(synthetic_session_frames([{}, {}, {}, {}]), 2)
    engine = run_engine(frames, pack_dir)
    assert engine.coach is not None and engine.coach.reference is not None
    assert engine.coach.reference.number == 2


def test_analyze_seed_pending_until_crossing_can_be_judged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "n.npz"
    write_npz(
        path,
        synthetic_session(),
        early_counter_with_nan(synthetic_session_frames([{}, {}, {}, {}]), 2),
    )
    assert main(["analyze", str(path)]) == 0
    seed_line = next(
        line for line in capsys.readouterr().out.splitlines() if "레퍼런스(첫 유효 랩)" in line
    )
    assert seed_line.startswith("랩 2 ")


def test_missing_clip_warns_once(
    tmp_path: Path, pack_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # 가벼운(light) brake_early 문장 조각 하나가 없으면 시작 때 한 번만 경고하고, 재생 중에는 조용히
    # 그 변형을 건너뛴다(짧은 변형으로 말함).
    import logging
    import shutil

    partial = tmp_path / "partial"
    shutil.copytree(pack_dir, partial)
    removed = sorted(partial.glob("tpl.coach.brake_early.light.*.wav"))
    assert removed
    removed[0].unlink()
    with caplog.at_level(logging.WARNING):
        engine = run_engine(synthetic_session_frames(MAIN), partial)
    assert [r.params["corner"] for r in engine.records] == [2, 3]
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1, [r.getMessage() for r in warnings]
    assert removed[0].stem in warnings[0].getMessage()


def timed_run(
    session: SessionInfo, frames: list[Frame], pack: Path
) -> tuple[Engine, list[tuple[float, float, Frame]]]:
    """엔진을 돌리며 프레임마다 (처리 시간, 그 안의 GC 시간, 프레임)을 잰다."""
    import gc

    ticks: list[tuple[float, float, Frame]] = []
    gc_time = [0.0]
    started: list[float] = []

    def on_gc(phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            started.append(time.perf_counter())
        elif started:
            gc_time[0] += time.perf_counter() - started.pop()

    class TimedSource(ListSource):
        def frames(self) -> Iterator[Frame]:
            for f in self._frames:
                gc_time[0] = 0.0
                t0 = time.perf_counter()
                yield f
                ticks.append((time.perf_counter() - t0, gc_time[0], f))

    gc.callbacks.append(on_gc)
    try:
        engine = Engine(
            TimedSource(frames, session),
            lang="ko",
            pack_dirs=[pack],
            track_dirs=[],
            player=SilentPlayer(),
        )
        engine.run()
    finally:
        gc.callbacks.remove(on_gc)
    return engine, ticks


def tick_report(ticks: list[tuple[float, float, Frame]]) -> str:
    worst = sorted(ticks, key=lambda x: -(x[0] - x[1]))[:3]
    gcs = sorted((g for _, g, _ in ticks if g > 0), reverse=True)[:3]
    shown = ", ".join(
        f"{(d - g) * 1000:.1f}ms(랩 {f.lap} {f.lap_dist_pct:.4f})" for d, g, f in worst
    )
    return f"최장 틱(GC 제외) {shown}; GC {', '.join(f'{g * 1000:.1f}ms' for g in gcs) or '없음'}"


@pytest.mark.perf
@pytest.mark.parametrize(("length", "corners"), [(5000.0, 20), (7000.0, 25)])
def test_tick_budget(pack_dir: Path, length: float, corners: int) -> None:
    """실제 크기 트랙(5km·코너 20개, 7km·코너 25개)에서 엔진 프레임 처리의 최장 틱이 60Hz 예산
    (16.7ms) 안. 파이썬 순환 GC 시간은 빼고 따로 보고한다."""
    from tests.synthetic import realistic_session

    session, frames = realistic_session(length, corners)
    engine, ticks = timed_run(session, frames, pack_dir)
    report = tick_report(ticks)
    print(f"\n{length / 1000:.0f}km·코너 {corners}개: {report}")
    assert engine.coach is not None and len(engine.coach.evaluations) >= 2
    assert max(d - g for d, g, _ in ticks) < 1 / 60, report


@pytest.mark.perf
def test_tick_report_long_lap(pack_dir: Path) -> None:
    """긴 합성 랩(약 8분, 코너 70개): 보고만 한다(1단계에서는 예산 초과를 받아들임)."""
    from tests.synthetic import long_track_session

    session, frames = long_track_session(laps=4)
    engine, ticks = timed_run(session, frames, pack_dir)
    print(f"\n29km·코너 70개: {tick_report(ticks)}")
    assert engine.coach is not None  # 2랩 seed, 3랩 평가(랩 경계 틱 포함), 4랩은 미완성
    assert [e.lap.number for e in engine.coach.evaluations] == [3]
