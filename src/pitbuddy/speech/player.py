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
        self._end = None  # 정리: 다음 세션에서 이전 재생이 남아 있지 않게


class AudioDeviceError(RuntimeError):
    """오디오 출력 장치를 열거나 쓸 수 없음(PortAudio 오류, 라이브러리 없음 등)."""


class _Stream(Protocol):
    @property
    def active(self) -> bool: ...

    def abort(self, ignore_errors: bool = True) -> None: ...
    def close(self, ignore_errors: bool = True) -> None: ...


class _SoundDevice(Protocol):
    """sounddevice 모듈에서 쓰는 부분(타입 정보가 없는 라이브러리라 여기서 모양을 정한다)."""

    PortAudioError: type[Exception]

    def query_devices(self, device: Any = None, kind: str | None = None) -> Any: ...
    def play(self, data: Any, samplerate: int) -> None: ...
    def get_stream(self) -> _Stream: ...


class SoundDevicePlayer:
    """sounddevice로 기본 출력 장치에 비동기 재생한다.

    sounddevice(PortAudio)는 이 클래스를 만들 때 불러오고 기본 출력 장치를 확인한다. 그래서 오디오
    장치가 없는 환경(CI)에서도 pitbuddy의 다른 부분은 그대로 쓸 수 있다. busy는 장치 스트림이 실제로
    출력 중인지를 따른다. stop·close는 남은 버퍼를 기다리지 않고 버린다(abort: 코너 안에서 소리가
    이어지지 않게. sounddevice.stop()은 버퍼를 다 재생한 뒤 멈춘다). 장치 오류는 AudioDeviceError.
    재생 속도 맞추기(페이싱)는 엔진이 time.monotonic 절대 마감으로 한다.
    """

    def __init__(self) -> None:
        try:
            self._sd = cast(_SoundDevice, importlib.import_module("sounddevice"))
        except (ImportError, OSError) as e:  # PortAudio 라이브러리 없음 등
            raise AudioDeviceError(f"오디오 라이브러리를 불러올 수 없음: {e}") from e
        try:
            self._sd.query_devices(kind="output")
        except self._sd.PortAudioError as e:
            raise AudioDeviceError(f"기본 오디오 출력 장치를 찾을 수 없음: {e}") from e
        self._playing = False  # 지금 소리를 내는 중인지(busy)
        self._owns_stream = False  # 닫지 않은 재생 스트림이 있는지(재생이 끝나도 close로 닫는다)

    def play(self, audio: Audio, utt: Utterance, at: float) -> None:
        try:
            self._sd.play(audio, SAMPLE_RATE)
        except self._sd.PortAudioError as e:
            raise AudioDeviceError(f"오디오 출력 장치에 재생할 수 없음: {e}") from e
        self._playing = True
        self._owns_stream = True

    def busy(self, now: float) -> bool:
        if not self._playing:
            return False
        try:
            self._playing = bool(self._sd.get_stream().active)
        except RuntimeError:  # 스트림이 없음(이미 정리됨)
            self._playing = False
        return self._playing

    def stop(self, now: float) -> None:
        self._playing = False
        if not self._owns_stream:
            return
        self._owns_stream = False
        try:
            stream = self._sd.get_stream()
        except RuntimeError:
            return
        stream.abort(ignore_errors=True)  # 남은 버퍼를 즉시 버린다
        stream.close(ignore_errors=True)

    def close(self, now: float) -> None:
        self.stop(now)
