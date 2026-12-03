import io
import sys

import pytest

from pitbuddy.cli import main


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
