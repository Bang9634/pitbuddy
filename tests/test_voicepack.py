import logging
import os
import re
import struct
import sys
import unicodedata
import wave
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest

from pitbuddy.messages import Message, Priority
from pitbuddy.speech.templates import Piece, Templates
from pitbuddy.speech.voicepack import (
    GAP_S,
    SAMPLE_RATE,
    MacTTS,
    VoicePack,
    build_voice_pack,
    parse_say_voices,
    system_tts,
)

FAKE_RATE = 16000  # 기본 팩과 다른 샘플레이트로 써서 변환을 거치게 한다
GAP = round(GAP_S * SAMPLE_RATE)  # 1200
UNSAFE = re.compile(r'[/\\:*?"<>|\s]')


def write_wav(
    path: Path, samples: npt.ArrayLike, rate: int = SAMPLE_RATE, channels: int = 1
) -> None:
    data = np.asarray(samples, dtype="<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


class FakeTTS:
    """글자 수 × 0.1초 길이의 무음 WAV를 16 kHz로 쓴다."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def synth(self, text: str, out: Path, lang: str) -> None:
        self.calls.append((text, lang))
        write_wav(out, np.zeros(len(text) * FAKE_RATE // 10), FAKE_RATE)


def _msg() -> Message:
    params = {"corner": 3, "loss_s": 0.31, "distance_m": 10}
    return Message("coach.brake_early", params, Priority.COACHING, "strong", 0, 100)


def _clip_samples(text: str) -> int:
    return len(text) * SAMPLE_RATE // 10  # FakeTTS 길이를 24 kHz로 바꾼 샘플 수


def test_build_then_assemble(tmp_path: Path) -> None:
    templates = Templates.load("ko")
    tts = FakeTTS()
    count = build_voice_pack(templates, tmp_path, tts)
    assert count == len(templates.all_pieces()) == 67
    assert {lang for _, lang in tts.calls} == {"ko"}
    for piece in templates.all_pieces():
        with wave.open(str(tmp_path / f"{piece.key}.wav"), "rb") as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, SAMPLE_RATE)
            assert w.getnframes() == _clip_samples(piece.text)

    pieces = templates.render(_msg())
    audio = VoicePack([tmp_path]).assemble(pieces)
    assert audio is not None
    assert audio.dtype == np.int16
    expected = sum(_clip_samples(p.text) for p in pieces) + GAP * (len(pieces) - 1)
    assert len(audio) == expected == 105600  # 9조각, 글자 40자 × 2400 + 간격 8 × 1200
    assert VoicePack([tmp_path]).duration(pieces) == pytest.approx(4.4)


def test_custom_dir_overrides(tmp_path: Path) -> None:
    custom, default = tmp_path / "custom", tmp_path / "default"
    custom.mkdir()
    default.mkdir()
    write_wav(custom / "num.삼.wav", np.full(100, 1000))
    write_wav(default / "num.삼.wav", np.full(200, 2000))
    audio = VoicePack([custom, default]).assemble([Piece("num.삼", "삼")])
    assert audio is not None
    assert audio.tolist() == [1000] * 100


def test_missing_clip_falls_back(tmp_path: Path) -> None:
    custom, default = tmp_path / "custom", tmp_path / "default"
    custom.mkdir()
    default.mkdir()
    write_wav(custom / "num.삼.wav", np.full(100, 1000))
    write_wav(default / "num.삼.wav", np.full(200, 2000))
    write_wav(default / "num.십.wav", np.full(50, 3000))
    pack = VoicePack([custom, default])
    audio = pack.assemble([Piece("num.삼", "삼"), Piece("num.십", "십")])
    assert audio is not None
    assert audio.tolist() == [1000] * 100 + [0] * GAP + [3000] * 50
    assert pack.duration([Piece("num.삼", "삼"), Piece("num.십", "십")]) == pytest.approx(
        (100 + GAP + 50) / SAMPLE_RATE
    )


def test_missing_everywhere_returns_none(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    write_wav(tmp_path / "num.삼.wav", np.full(100, 1000))
    pack = VoicePack([tmp_path, tmp_path / "does-not-exist"])
    pieces = [Piece("num.삼", "삼"), Piece("num.사", "사")]
    with caplog.at_level(logging.WARNING, logger="pitbuddy.speech.voicepack"):
        assert pack.assemble(pieces) is None
        assert pack.duration(pieces) is None
    assert "num.사" in caplog.text


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_all_keys_are_safe_filenames(lang: Literal["ko", "en"]) -> None:
    for piece in Templates.load(lang).all_pieces():
        assert not UNSAFE.search(piece.key), piece.key


def test_nfd_filename_found(tmp_path: Path) -> None:
    nfd = unicodedata.normalize("NFD", "num.삼")
    assert nfd != "num.삼"
    write_wav(tmp_path / f"{nfd}.wav", np.full(10, 500))
    # 찾는 쪽 key가 NFD여도 같은 파일이다.
    for key in ("num.삼", nfd):
        audio = VoicePack([tmp_path]).assemble([Piece(key, "삼")])
        assert audio is not None
        assert audio.tolist() == [500] * 10


def test_user_clip_resampled_and_downmixed(tmp_path: Path) -> None:
    # 48 kHz 스테레오 0.5초, 왼쪽 1000 · 오른쪽 3000 → 24 kHz 모노 12000샘플, 값 2000
    frames = np.tile([1000, 3000], 24000)
    write_wav(tmp_path / "num.삼.wav", frames, rate=48000, channels=2)
    audio = VoicePack([tmp_path]).assemble([Piece("num.삼", "삼")])
    assert audio is not None
    assert len(audio) == 12000
    assert set(audio.tolist()) == {2000}


def test_non_pcm_is_treated_as_missing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    custom, default = tmp_path / "custom", tmp_path / "default"
    custom.mkdir()
    default.mkdir()
    (custom / "num.삼.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVEnot really a wav")
    write_wav(default / "num.삼.wav", np.full(10, 700))
    with caplog.at_level(logging.WARNING, logger="pitbuddy.speech.voicepack"):
        audio = VoicePack([custom, default]).assemble([Piece("num.삼", "삼")])
        assert audio is not None
        assert audio.tolist() == [700] * 10
        assert VoicePack([custom]).assemble([Piece("num.삼", "삼")]) is None
    assert "num.삼" in caplog.text


def test_float_wav_rejected(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    # 형식 태그 3(IEEE float) WAV: 32비트 float 샘플 4개
    data = np.zeros(4, dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, SAMPLE_RATE, SAMPLE_RATE * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(data)) + data
    (tmp_path / "num.삼.wav").write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    with caplog.at_level(logging.WARNING, logger="pitbuddy.speech.voicepack"):
        assert VoicePack([tmp_path]).assemble([Piece("num.삼", "삼")]) is None
    assert "PCM" in caplog.text


def test_8bit_and_24bit_pcm_read(tmp_path: Path) -> None:
    with wave.open(str(tmp_path / "num.일.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(bytes([128 + 4] * 10))  # 8비트는 부호 없음: 132 → +4 × 256
    with wave.open(str(tmp_path / "num.이.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((-256 * 1000).to_bytes(3, "little", signed=True) * 10)
    pack = VoicePack([tmp_path])
    assert pack.assemble([Piece("num.일", "일")]).tolist() == [1024] * 10  # type: ignore[union-attr]
    assert pack.assemble([Piece("num.이", "이")]).tolist() == [-1000] * 10  # type: ignore[union-attr]


def test_clips_are_cached(tmp_path: Path) -> None:
    write_wav(tmp_path / "num.삼.wav", np.full(10, 500))
    pack = VoicePack([tmp_path])
    assert pack.assemble([Piece("num.삼", "삼")]) is not None
    (tmp_path / "num.삼.wav").unlink()
    audio = pack.assemble([Piece("num.삼", "삼")])
    assert audio is not None
    assert audio.tolist() == [500] * 10


def test_preload_reads_once_and_reports_missing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write_wav(tmp_path / "num.삼.wav", np.full(100, 1000))
    pack = VoicePack([tmp_path])
    pieces = [Piece("num.삼", "삼"), Piece("num.사", "사"), Piece("num.오", "오")]
    with caplog.at_level(logging.WARNING, logger="pitbuddy.speech.voicepack"):
        assert pack.preload(pieces) == ["num.사", "num.오"]
    assert len(caplog.records) == 1  # 경고는 한 번
    (tmp_path / "num.삼.wav").unlink()  # 이미 읽어 둔 조각은 파일 없이도 조립된다
    assert pack.duration([pieces[0]]) == pytest.approx(100 / 24000)


def test_empty_piece_list(tmp_path: Path) -> None:
    pack = VoicePack([tmp_path])
    audio = pack.assemble([])
    assert audio is not None
    assert len(audio) == 0
    assert pack.duration([]) == 0.0


def test_parse_say_voices() -> None:
    listing = (
        "Samantha            en_US    # Hello! My name is Samantha.\n"
        "Yuna (한국어(한국))      ko_KR    # 안녕하세요. 제 이름은 유나입니다.\n"
        "Eddy (English (UK)) en_GB    # Hello! My name is Eddy.\n"
    )
    assert parse_say_voices(listing) == ["Samantha", "Yuna (한국어(한국))", "Eddy (English (UK))"]


def test_mac_tts_missing_voice_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tts = MacTTS()
    monkeypatch.setattr(tts, "installed_voices", lambda: ["Samantha"])
    with pytest.raises(RuntimeError, match="Yuna"):
        tts.synth("삼", tmp_path / "x.wav", "ko")


def test_mac_tts_accepts_variant_voice_name(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = MacTTS()
    monkeypatch.setattr(tts, "installed_voices", lambda: ["Yuna (한국어(한국))"])
    assert tts.voice_for("ko") == "Yuna"


def test_unknown_lang_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = MacTTS()
    monkeypatch.setattr(tts, "installed_voices", lambda: ["Samantha", "Yuna"])
    with pytest.raises(ValueError, match="fr"):
        tts.voice_for("fr")


REAL_TTS = os.environ.get("PITBUDDY_TTS") == "1"


@pytest.mark.skipif(not (REAL_TTS and sys.platform == "darwin"), reason="macOS + PITBUDDY_TTS=1")
@pytest.mark.parametrize("lang,text", [("ko", "번 코너"), ("en", "meters later.")])
def test_real_mac_tts(tmp_path: Path, lang: str, text: str) -> None:
    out = tmp_path / "x.wav"
    system_tts().synth(text, out, lang)
    with wave.open(str(out), "rb") as w:
        assert w.getnframes() > SAMPLE_RATE // 10


@pytest.mark.skipif(not (REAL_TTS and sys.platform == "win32"), reason="Windows + PITBUDDY_TTS=1")
@pytest.mark.parametrize("lang,text", [("ko", "번 코너"), ("en", "meters later.")])
def test_real_windows_tts(tmp_path: Path, lang: str, text: str) -> None:
    out = tmp_path / "x.wav"
    system_tts().synth(text, out, lang)
    with wave.open(str(out), "rb") as w:
        assert w.getnframes() > SAMPLE_RATE // 10


def _two_dirs(tmp_path: Path) -> tuple[Path, Path]:
    custom, default = tmp_path / "custom", tmp_path / "default"
    custom.mkdir()
    default.mkdir()
    write_wav(default / "num.삼.wav", np.full(10, 700))
    return custom, default


def _assert_falls_back(custom: Path, default: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="pitbuddy.speech.voicepack"):
        audio = VoicePack([custom, default]).assemble([Piece("num.삼", "삼")])
    assert audio is not None
    assert audio.tolist() == [700] * 10
    assert "num.삼" in caplog.text


def test_truncated_clip_falls_back(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    custom, default = _two_dirs(tmp_path)
    path = custom / "num.삼.wav"
    write_wav(path, np.full(1000, 1000))  # 헤더는 1000프레임(2000바이트)이라고 적혀 있다
    path.write_bytes(path.read_bytes()[:-500])
    _assert_falls_back(custom, default, caplog)


def test_empty_clip_falls_back(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    custom, default = _two_dirs(tmp_path)
    write_wav(custom / "num.삼.wav", np.zeros(0))
    _assert_falls_back(custom, default, caplog)


@pytest.mark.parametrize("rate", [1, 7999, 192001])
def test_bad_framerate_falls_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, rate: int
) -> None:
    custom, default = _two_dirs(tmp_path)
    write_wav(custom / "num.삼.wav", np.full(10, 1000), rate=rate)
    _assert_falls_back(custom, default, caplog)


def test_too_long_clip_falls_back(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    custom, default = _two_dirs(tmp_path)
    write_wav(custom / "num.삼.wav", np.zeros(8000 * 31), rate=8000)  # 31초 > 상한 30초
    _assert_falls_back(custom, default, caplog)


def test_clip_at_length_limit_is_read(tmp_path: Path) -> None:
    write_wav(tmp_path / "num.삼.wav", np.zeros(8000 * 30), rate=8000)
    audio = VoicePack([tmp_path]).assemble([Piece("num.삼", "삼")])
    assert audio is not None
    assert len(audio) == 30 * SAMPLE_RATE


def test_scan_survives_entry_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    write_wav(tmp_path / "num.삼.wav", np.full(10, 500))
    write_wav(tmp_path / "num.사.wav", np.full(10, 400))
    original = Path.is_file

    def is_file(self: Path) -> bool:
        if self.name == "num.사.wav":
            raise PermissionError("denied")
        return original(self)

    monkeypatch.setattr(Path, "is_file", is_file)
    with caplog.at_level(logging.WARNING, logger="pitbuddy.speech.voicepack"):
        pack = VoicePack([tmp_path])
    assert "num.사.wav" in caplog.text
    audio = pack.assemble([Piece("num.삼", "삼")])
    assert audio is not None
    assert audio.tolist() == [500] * 10
    assert pack.assemble([Piece("num.사", "사")]) is None
