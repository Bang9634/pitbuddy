import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

from pitbuddy.messages import Message, Priority
from pitbuddy.speech.player import SilentPlayer, SoundDevicePlayer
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


class FakeStream:
    def __init__(self) -> None:
        self.active = True


class FakeSoundDevice(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("sounddevice")
        self.calls: list[tuple[str, Any]] = []
        self.stream = FakeStream()

    def play(self, data: Any, samplerate: int) -> None:
        self.calls.append(("play", (len(data), samplerate)))
        self.stream.active = True

    def stop(self) -> None:
        self.calls.append(("stop", None))
        self.stream.active = False

    def get_stream(self) -> FakeStream:
        return self.stream


def test_sounddevice_player_uses_device_state(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeSoundDevice()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    p = SoundDevicePlayer()
    assert not p.busy(0.0)  # 아직 재생한 적 없음
    p.play(audio(0.5), utterance(0.5), at=1.0)
    assert fake.calls == [("play", (12000, SAMPLE_RATE))]
    assert p.busy(1.1)
    fake.stream.active = False  # 장치가 재생을 마침
    assert not p.busy(1.2)
    p.play(audio(0.5), utterance(0.5), at=2.0)
    p.stop(2.1)
    assert fake.calls[-1] == ("stop", None)
    assert not p.busy(2.1)
    p.close(3.0)
    assert fake.calls[-1] == ("stop", None)


def test_sounddevice_import_is_lazy() -> None:
    # 엔진·플레이어 모듈만 불러와서는 오디오 장치 라이브러리를 불러오지 않는다(CI에 장치 없음)
    code = (
        "import sys, pitbuddy.engine, pitbuddy.speech.player; print('sounddevice' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
