import io
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from pitbuddy.cli import main
from pitbuddy.speech import voicepack


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == "pitbuddy 0.1.0"


def test_no_command_prints_help_and_returns_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage: pitbuddy" in capsys.readouterr().out


def test_help_on_cp1252_stdout_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    # Windows에서 출력을 파일로 돌리면 stdout이 한국어를 못 쓰는 인코딩일 수 있다.
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    assert main([]) == 2
    stream.flush()
    assert b"usage: pitbuddy" in raw.getvalue()


def test_bad_argument_on_cp1252_stderr_keeps_text(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", errors="backslashreplace")
    monkeypatch.setattr(sys, "stderr", stream)
    with pytest.raises(SystemExit) as exc:
        main(["테스트"])
    assert exc.value.code == 2
    stream.flush()
    assert b"\\ud14c" in raw.getvalue()  # '테'가 ???로 사라지지 않고 이스케이프로 남는다


def test_voices_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class SilentTTS:
        def synth(self, text: str, out: Path, lang: str) -> None:
            with wave.open(str(out), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\x00\x00" * 160)

    monkeypatch.setattr(voicepack, "system_tts", SilentTTS)
    out = tmp_path / "pack"
    assert main(["voices", "build", "--lang", "en", "--out", str(out)]) == 0
    assert len(list(out.glob("*.wav"))) == 80
    assert "80" in capsys.readouterr().out


def test_voices_build_tts_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken() -> voicepack.SystemTTS:
        raise RuntimeError("음성 Yuna가 설치되어 있지 않음")

    monkeypatch.setattr(voicepack, "system_tts", broken)
    assert main(["voices", "build", "--lang", "ko", "--out", str(tmp_path)]) == 1
    assert "Yuna" in capsys.readouterr().err


def test_voices_without_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["voices"]) == 2
    assert "build" in capsys.readouterr().out


def test_voices_build_tool_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FailingTTS:
        def synth(self, text: str, out: Path, lang: str) -> None:
            raise subprocess.CalledProcessError(
                1, ["afconvert", "-f", "WAVE"], stderr="Error: unsupported file\n"
            )

    monkeypatch.setattr(voicepack, "system_tts", FailingTTS)
    assert main(["voices", "build", "--lang", "ko", "--out", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "afconvert" in err
    assert "Error: unsupported file" in err
    assert "Traceback" not in err
