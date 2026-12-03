"""오디오 재생.

모든 플레이어는 mono int16, VoicePack.SAMPLE_RATE(24 kHz) 오디오를 받는다. 시각 인자는 모두
텔레메트리의 session_time(초)이다. 플레이어는 트랙 위치를 모른다(발화 기록은 엔진이 만든다).
"""

import importlib
from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt

from pitbuddy.speech.scheduler import Utterance
from pitbuddy.speech.voicepack import SAMPLE_RATE

type Audio = npt.NDArray[np.int16]


class Player(Protocol):
    def play(self, audio: Audio, utt: Utterance, at: float) -> None:
        """at(session_time)에 재생을 시작한다. 기다리지 않고 바로 돌아온다."""
        ...

    def busy(self, now: float) -> bool:
        """now에 아직 소리를 내고 있는지. 실제 장치는 출력 상태를 따른다."""
        ...

    def stop(self, now: float) -> None:
        """즉시 멈춘다."""
        ...

    def close(self, now: float) -> None:
        """소스가 끝났다: 재생을 멈추고 정리한다."""
        ...


class SilentPlayer:
    """소리 없이 시간만 흉내 낸다(--fast·테스트).

    at부터 오디오 길이만큼 busy. stop하면 그 시각에 끝난다.
    """

    def __init__(self) -> None:
        self._end: float | None = None

    def play(self, audio: Audio, utt: Utterance, at: float) -> None:
        self._end = at + len(audio) / SAMPLE_RATE

    def busy(self, now: float) -> bool:
        return self._end is not None and now < self._end

    def stop(self, now: float) -> None:
        if self._end is not None:
            self._end = min(self._end, now)

    def close(self, now: float) -> None:
        self.stop(now)


class _Stream(Protocol):
    @property
    def active(self) -> bool: ...


class _SoundDevice(Protocol):
    """sounddevice 모듈에서 쓰는 부분(타입 정보가 없는 라이브러리라 여기서 모양을 정한다)."""

    def play(self, data: Any, samplerate: int) -> None: ...
    def stop(self) -> None: ...
    def get_stream(self) -> _Stream: ...


class SoundDevicePlayer:
    """sounddevice로 기본 출력 장치에 비동기 재생한다.

    sounddevice(PortAudio)는 이 클래스를 만들 때 불러온다. 그래서 오디오 장치가 없는 환경(CI)에서도
    pitbuddy의 다른 부분은 그대로 쓸 수 있다. busy는 장치 스트림이 실제로 출력 중인지를 따른다.
    재생 속도 맞추기(페이싱)는 엔진이 time.monotonic 절대 마감으로 한다.
    """

    def __init__(self) -> None:
        self._sd = cast(_SoundDevice, importlib.import_module("sounddevice"))
        self._playing = False

    def play(self, audio: Audio, utt: Utterance, at: float) -> None:
        self._sd.play(audio, SAMPLE_RATE)
        self._playing = True

    def busy(self, now: float) -> bool:
        if not self._playing:
            return False
        try:
            self._playing = bool(self._sd.get_stream().active)
        except RuntimeError:  # 스트림이 없음(이미 정리됨)
            self._playing = False
        return self._playing

    def stop(self, now: float) -> None:
        self._sd.stop()
        self._playing = False

    def close(self, now: float) -> None:
        self.stop(now)
