import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

from pitbuddy.messages import Message, Priority
from pitbuddy.speech.player import AudioDeviceError, SilentPlayer, SoundDevicePlayer
from pitbuddy.speech.scheduler import Utterance
from pitbuddy.speech.voicepack import SAMPLE_RATE


def utterance(duration: float) -> Utterance:
    msg = Message(
        template_id="coach.time_loss",
        params={"corner": 1, "loss_s": 0.2},
        priority=Priority.COACHING,
        strength="light",
        created_at=0.0,
        expires_at=100.0,
    )
    return Utterance(msg, [], "full", duration)


def audio(seconds: float) -> np.ndarray[Any, np.dtype[np.int16]]:
    return np.zeros(round(seconds * SAMPLE_RATE), dtype=np.int16)


def test_silent_player_busy_for_audio_length() -> None:
    p = SilentPlayer()
    assert not p.busy(0.0)
    p.play(audio(1.5), utterance(1.5), at=10.0)
    assert p.busy(10.0)
    assert p.busy(11.49)
    assert not p.busy(11.5)


def test_silent_player_stop_ends_at_that_time() -> None:
    p = SilentPlayer()
    p.play(audio(2.0), utterance(2.0), at=10.0)
    p.stop(10.5)
    assert not p.busy(10.5)
    p.play(audio(1.0), utterance(1.0), at=20.0)
    p.close(20.2)
    assert not p.busy(20.3)
    assert not p.busy(20.1)  # close 뒤에는 이전 재생이 남지 않는다(엔진을 다시 돌릴 때)


class FakePortAudioError(Exception):
    pass


class FakeStream:
    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.active = True
        self.log = log

    def abort(self, ignore_errors: bool = True) -> None:
        self.log.append(("abort", ignore_errors))  # 남은 버퍼를 버리고 즉시 멈춤
        self.active = False

    def stop(self, ignore_errors: bool = True) -> None:
        self.log.append(("stream.stop", ignore_errors))  # 남은 버퍼를 다 재생한 뒤 멈춤

    def close(self, ignore_errors: bool = True) -> None:
        self.log.append(("close", ignore_errors))
        self.active = False


class FakeSoundDevice(types.ModuleType):
    PortAudioError = FakePortAudioError

    def __init__(self, fail_play: bool = False, no_device: bool = False) -> None:
        super().__init__("sounddevice")
        self.calls: list[tuple[str, Any]] = []
        self.stream: FakeStream | None = None
        self.fail_play = fail_play
        self.no_device = no_device

    def query_devices(self, device: Any = None, kind: str | None = None) -> dict[str, Any]:
        if self.no_device:
            raise FakePortAudioError("Error querying device -1")
        return {"name": "fake", "max_output_channels": 2}

    def play(self, data: Any, samplerate: int) -> None:
        if self.fail_play:
            raise FakePortAudioError("Error opening OutputStream: Invalid device")
        self.calls.append(("play", (len(data), samplerate)))
        self.stream = FakeStream(self.calls)

    def stop(self, ignore_errors: bool = True) -> None:
        # sd.stop()은 stream.stop()(버퍼를 다 재생) 뒤 close한다: 코너 안에서 소리가 남을 수 있다
        self.calls.append(("sd.stop", ignore_errors))

    def get_stream(self) -> FakeStream:
        if self.stream is None:
            raise RuntimeError("play()/rec()/playrec() was not called yet")
        return self.stream


def test_sounddevice_player_uses_device_state(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeSoundDevice()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    p = SoundDevicePlayer()
    assert not p.busy(0.0)  # 아직 재생한 적 없음
    p.play(audio(0.5), utterance(0.5), at=1.0)
    assert fake.calls == [("play", (12000, SAMPLE_RATE))]
    assert p.busy(1.1)
    assert fake.stream is not None
    fake.stream.active = False  # 장치가 재생을 마침
    assert not p.busy(1.2)


def test_stop_aborts_buffered_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeSoundDevice()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    p = SoundDevicePlayer()
    p.play(audio(0.5), utterance(0.5), at=2.0)
    fake.calls.clear()
    p.stop(2.1)
    # 버퍼를 다 재생하는 stop이 아니라 즉시 버리는 abort
    assert fake.calls == [("abort", True), ("close", True)]
    assert not p.busy(2.1)
    p.close(3.0)  # 이미 멈춘 뒤 close는 아무것도 하지 않는다
    assert fake.calls == [("abort", True), ("close", True)]


def test_close_aborts_playing_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeSoundDevice()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    p = SoundDevicePlayer()
    p.close(0.0)  # 재생한 적 없어도 오류 없음
    p.play(audio(0.5), utterance(0.5), at=1.0)
    p.close(1.2)
    assert ("abort", True) in fake.calls and ("sd.stop", True) not in fake.calls


def test_close_closes_stream_after_natural_end(monkeypatch: pytest.MonkeyPatch) -> None:
    # 재생이 저절로 끝나 busy가 False가 된 뒤에도 close는 스트림을 닫는다(장치를 놓아 준다).
    fake = FakeSoundDevice()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    p = SoundDevicePlayer()
    p.play(audio(0.5), utterance(0.5), at=1.0)
    assert fake.stream is not None
    fake.stream.active = False
    assert not p.busy(2.0)
    fake.calls.clear()
    p.close(3.0)
    assert ("close", True) in fake.calls
    fake.calls.clear()
    p.close(4.0)  # 두 번 닫지 않는다
    assert fake.calls == []


def test_play_device_error_is_translated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", FakeSoundDevice(fail_play=True))
    p = SoundDevicePlayer()
    with pytest.raises(AudioDeviceError, match="Invalid device"):
        p.play(audio(0.5), utterance(0.5), at=1.0)


def test_missing_output_device_is_translated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", FakeSoundDevice(no_device=True))
    with pytest.raises(AudioDeviceError, match="출력 장치"):
        SoundDevicePlayer()


def test_sounddevice_import_is_lazy() -> None:
    # 엔진·플레이어 모듈만 불러와서는 오디오 장치 라이브러리를 불러오지 않는다(CI에 장치 없음)
    code = (
        "import sys, pitbuddy.engine, pitbuddy.speech.player; print('sounddevice' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
