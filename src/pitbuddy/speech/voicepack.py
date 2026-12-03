"""음성 팩: 조각 WAV를 찾아 이어 붙이고, OS 내장 TTS로 기본 팩을 만든다 (docs/design.md 6.1절).

파일 이름은 `<폴더>/<Piece.key>.wav`이다. 여러 폴더를 주면 앞 폴더가 우선한다(사용자 커스텀 → 기본).
key와 파일 이름은 NFC로 맞춰 비교한다(macOS는 한글 파일 이름을 NFD로 저장할 수 있다).

재생 경로(assemble, duration)는 예외를 내지 않는다. 조각이 없거나 읽을 수 없으면 경고 로그를
남기고 None을 돌려준다. 팩 만들기(build_voice_pack)는 오프라인 명령이라 문제가 있으면 예외를 낸다.
"""

import logging
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import wave
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from pitbuddy.speech.templates import Piece, Templates

SAMPLE_RATE = 24000  # 모든 조각은 mono 16-bit 24kHz WAV로 정규화
GAP_S = 0.05  # 조각 사이 무음
MAX_CLIP_S = 30  # 조각 하나의 최대 길이. 넘으면 읽을 수 없는 파일로 본다(메모리 보호)
MIN_RATE, MAX_RATE = 8000, 192000  # 받아들이는 샘플레이트 범위

type Audio = npt.NDArray[np.int16]

log = logging.getLogger(__name__)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def read_wav(path: Path) -> Audio:
    """정수 PCM WAV(8/16/24/32비트, 채널·샘플레이트 무관)를 SAMPLE_RATE 모노 int16으로 읽는다.

    PCM이 아니거나, 잘렸거나, 비었거나, 샘플레이트가 MIN_RATE~MAX_RATE 밖이거나,
    MAX_CLIP_S보다 긴 파일은 ValueError. 길이는 데이터를 읽기 전에 헤더로 확인한다.
    """
    try:
        with wave.open(str(path), "rb") as w:
            channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            frames = w.getnframes()
            if channels < 1 or not MIN_RATE <= rate <= MAX_RATE:
                raise ValueError(f"{path.name}: 채널 {channels}, 샘플레이트 {rate}")
            if frames == 0:
                raise ValueError(f"{path.name}: 소리가 없음(0프레임)")
            if frames / rate > MAX_CLIP_S:
                raise ValueError(f"{path.name}: {frames / rate:.1f}초 (최대 {MAX_CLIP_S}초)")
            raw = w.readframes(frames)
    except (wave.Error, EOFError) as e:
        raise ValueError(f"{path.name}: 정수 PCM WAV가 아님 ({e})") from e
    if len(raw) < frames * width * channels:
        raise ValueError(f"{path.name}: 파일이 잘림({len(raw)}/{frames * width * channels}바이트)")
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128) * 256
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        value = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        data = (np.where(value >= 1 << 23, value - (1 << 24), value) / 256).astype(np.float64)
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 65536
    else:
        raise ValueError(f"{path.name}: {width * 8}비트 샘플은 지원하지 않음")
    data = data[: len(data) - len(data) % channels].reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE and len(data) > 0:
        n_out = round(len(data) * SAMPLE_RATE / rate)
        positions = np.arange(n_out) * (rate / SAMPLE_RATE)
        data = np.interp(positions, np.arange(len(data)), data)
    return np.clip(np.round(data), -32768, 32767).astype(np.int16)


def write_wav(path: Path, audio: Audio) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(audio.astype("<i2").tobytes())


class VoicePack:
    """파일: <폴더>/<Piece.key>.wav. 앞 폴더가 우선한다.

    폴더 목록은 만들 때 한 번 읽고, 읽은 조각은 메모리에 둔다.
    """

    def __init__(self, dirs: list[Path]) -> None:
        self.dirs = list(dirs)
        self._index: list[dict[str, Path]] = [self._scan(d) for d in self.dirs]
        self._cache: dict[str, Audio | None] = {}
        self._reported: set[str] = set()  # 이미 경고한 빠진 조각(같은 경고를 되풀이하지 않음)

    @staticmethod
    def _scan(folder: Path) -> dict[str, Path]:
        index: dict[str, Path] = {}
        try:
            entries = sorted(folder.iterdir())
        except OSError as e:
            log.warning("음성 팩 폴더를 읽을 수 없음: %s (%s)", folder, e)
            return index
        for path in entries:
            if path.suffix.lower() != ".wav":
                continue
            try:
                is_file = path.is_file()
            except OSError as e:  # 읽을 수 없는 링크 등. 이 파일만 건너뛴다
                log.warning("음성 조각 파일을 확인할 수 없어 건너뜀: %s (%s)", path, e)
                continue
            if is_file:
                index.setdefault(_nfc(path.stem), path)
        return index

    def _clip(self, key: str) -> Audio | None:
        key = _nfc(key)
        if key in self._cache:
            return self._cache[key]
        clip: Audio | None = None
        for index in self._index:
            path = index.get(key)
            if path is None:
                continue
            try:
                clip = read_wav(path)
                break
            except (OSError, ValueError) as e:
                log.warning("음성 조각 %s를 읽을 수 없어 다음 폴더를 찾음: %s (%s)", key, path, e)
        self._cache[key] = clip
        return clip

    def preload(self, pieces: list[Piece]) -> list[str]:
        """pieces를 모두 미리 읽어 메모리에 둔다(세션 시작 때, 재생 경로에서 파일을 읽지 않게).

        어느 폴더에도 없거나 읽을 수 없는 조각의 key 목록을 돌려준다(빠진 것이 있으면 경고 한 번).
        """
        missing = [p.key for p in pieces if self._clip(p.key) is None]
        self._reported.update(_nfc(k) for k in missing)
        if missing:
            shown = ", ".join(missing[:5]) + (" …" if len(missing) > 5 else "")
            log.warning(
                "음성 조각 %d개가 없음(그 조각이 든 대사는 건너뜀): %s", len(missing), shown
            )
        return missing

    def reported_missing(self, pieces: list[Piece]) -> bool:
        """pieces 중 없는 조각이 있고, 그것들을 모두 이미 경고했는지(조용히 건너뛰어도 되는지)."""
        missing = [_nfc(p.key) for p in pieces if self._clip(p.key) is None]
        return bool(missing) and all(k in self._reported for k in missing)

    def _clips(self, pieces: list[Piece]) -> list[Audio] | None:
        clips = [self._clip(p.key) for p in pieces]
        missing = [p.key for p, c in zip(pieces, clips, strict=True) if c is None]
        if missing:
            new = [k for k in missing if _nfc(k) not in self._reported]
            if new:
                log.warning("음성 조각이 없어 이 대사를 건너뜀: %s", ", ".join(new))
                self._reported.update(_nfc(k) for k in new)
            else:
                log.debug("음성 조각이 없어 이 대사를 건너뜀(이미 알림): %s", ", ".join(missing))
            return None
        return [c for c in clips if c is not None]

    def assemble(self, pieces: list[Piece]) -> Audio | None:
        """조각을 GAP_S 간격으로 이어 붙인다. 하나라도 없으면 None(경고 로그)."""
        clips = self._clips(pieces)
        if clips is None:
            return None
        gap = np.zeros(round(GAP_S * SAMPLE_RATE), dtype=np.int16)
        parts: list[Audio] = []
        for i, clip in enumerate(clips):
            if i:
                parts.append(gap)
            parts.append(clip)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)

    def duration(self, pieces: list[Piece]) -> float | None:
        """assemble 결과의 길이(초). 하나라도 없으면 None(경고 로그)."""
        clips = self._clips(pieces)
        if clips is None:
            return None
        gaps = round(GAP_S * SAMPLE_RATE) * max(len(clips) - 1, 0)
        return (sum(len(c) for c in clips) + gaps) / SAMPLE_RATE


class SystemTTS(Protocol):
    def synth(self, text: str, out: Path, lang: str) -> None:
        """text를 읽은 WAV(정수 PCM, 샘플레이트·채널 무관)를 out에 쓴다."""
        ...


_SAY_LINE = re.compile(r"^(.+?)\s+[a-z]{2,3}_[A-Za-z0-9]+\s+#")


def parse_say_voices(listing: str) -> list[str]:
    """`say -v ?` 출력에서 음성 이름 목록을 뽑는다."""
    return [m.group(1).strip() for line in listing.splitlines() if (m := _SAY_LINE.match(line))]


class MacTTS:
    """macOS `say`로 AIFF를 만들고 `afconvert`로 24 kHz 모노 16-bit WAV로 바꾼다."""

    VOICES = {"ko": "Yuna", "en": "Samantha"}

    def __init__(self) -> None:
        self._installed: list[str] | None = None

    def installed_voices(self) -> list[str]:
        if self._installed is None:
            listing = subprocess.run(
                ["say", "-v", "?"], capture_output=True, text=True, check=True
            ).stdout
            self._installed = parse_say_voices(listing)
        return self._installed

    def voice_for(self, lang: str) -> str:
        voice = self.VOICES.get(lang)
        if voice is None:
            raise ValueError(f"{lang}: 지원하는 언어는 {sorted(self.VOICES)}")
        # `say`는 없는 음성을 주면 오류 없이 기본 음성으로 읽으므로 미리 확인한다.
        # 이름에 언어가 붙어 "Yuna (한국어(한국))"처럼 나올 수 있다.
        if not any(v == voice or v.startswith(f"{voice} (") for v in self.installed_voices()):
            raise RuntimeError(
                f"macOS 음성 {voice!r}가 설치되어 있지 않음. "
                "시스템 설정 > 손쉬운 사용 > 읽기 및 말하기에서 추가하세요."
            )
        return voice

    def synth(self, text: str, out: Path, lang: str) -> None:
        voice = self.voice_for(lang)
        with tempfile.TemporaryDirectory() as tmp:
            aiff = Path(tmp) / "piece.aiff"
            # 글자는 표준 입력으로 넘긴다("-"로 시작하는 문장이 옵션으로 읽히지 않게).
            subprocess.run(
                ["say", "-v", voice, "-o", str(aiff)],
                input=text,
                text=True,
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1"]
                + [str(aiff), str(out)],
                check=True,
                capture_output=True,
                text=True,
            )


_POWERSHELL_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
  $culture = [System.Globalization.CultureInfo]::new($env:PITBUDDY_TTS_CULTURE)
  $voice = $s.GetInstalledVoices($culture) | Where-Object { $_.Enabled } | Select-Object -First 1
  if (-not $voice) {
    [Console]::Error.WriteLine("no voice for $($env:PITBUDDY_TTS_CULTURE)")
    exit 3
  }
  $s.SelectVoice($voice.VoiceInfo.Name)
  $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
    $env:PITBUDDY_TTS_RATE,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
  $s.SetOutputToWaveFile($env:PITBUDDY_TTS_OUT, $format)
  $s.Speak($env:PITBUDDY_TTS_TEXT)
} finally {
  $s.Dispose()
}
"""


class WindowsTTS:
    """Windows System.Speech(SAPI)로 24 kHz 모노 16-bit WAV를 만든다.

    음성은 언어 문화권(ko-KR, en-US)으로 고른다.
    """

    CULTURES = {"ko": "ko-KR", "en": "en-US"}

    def synth(self, text: str, out: Path, lang: str) -> None:
        culture = self.CULTURES.get(lang)
        if culture is None:
            raise ValueError(f"{lang}: 지원하는 언어는 {sorted(self.CULTURES)}")
        # 글자와 경로는 환경 변수로 넘겨 PowerShell 인용 문제를 피한다.
        env = dict(os.environ)
        env.update(
            PITBUDDY_TTS_CULTURE=culture,
            PITBUDDY_TTS_RATE=str(SAMPLE_RATE),
            PITBUDDY_TTS_OUT=str(out),
            PITBUDDY_TTS_TEXT=text,
        )
        command = ["powershell", "-NoProfile", "-NonInteractive", "-Command", _POWERSHELL_SCRIPT]
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        if result.returncode == 3:
            raise RuntimeError(
                f"Windows 음성({culture})이 설치되어 있지 않음. "
                "설정 > 시간 및 언어 > 음성에서 해당 언어 음성을 추가하세요."
            )
        if result.returncode != 0:
            raise RuntimeError(f"Windows TTS 실패: {result.stderr.strip()}")


def system_tts() -> SystemTTS:
    """현재 OS의 내장 TTS. macOS와 Windows만 지원한다."""
    if sys.platform == "darwin":
        return MacTTS()
    if sys.platform == "win32":
        return WindowsTTS()
    raise RuntimeError(f"{sys.platform}: 내장 TTS는 macOS와 Windows만 지원")


def build_voice_pack(templates: Templates, out_dir: Path, tts: SystemTTS) -> int:
    """templates.all_pieces()를 모두 읽어 out_dir/<key>.wav로 쓴다. 개수를 돌려준다.

    TTS가 어떤 형식으로 쓰든 24 kHz 모노 16-bit로 맞춰 저장한다.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pieces = templates.all_pieces()
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "piece.wav"
        for piece in pieces:
            tts.synth(piece.text, raw, templates.lang)
            write_wav(out_dir / f"{_nfc(piece.key)}.wav", read_wav(raw))
            raw.unlink(missing_ok=True)
    return len(pieces)
