from pathlib import Path
from typing import Any

import pytest

from pitbuddy.cli import main
from pitbuddy.telemetry.npz import write_npz
from tests.synthetic import synthetic_session, synthetic_session_frames

TRACK_YAML = """\
track_id: 999999
config: ""
name: Synthetic
corners:
  - {number: 1, start_pct: 0.20, end_pct: 0.30}
  - {number: 2, start_pct: 0.50, end_pct: 0.60}
  - {number: 3, start_pct: 0.80, end_pct: 0.88}
speak_zones:
  - {start_pct: 0.31, end_pct: 0.49}
"""


def npz(tmp_path: Path, laps: list[dict[str, Any]]) -> Path:
    path = tmp_path / "s.npz"
    write_npz(path, synthetic_session(), synthetic_session_frames(laps))
    return path


def test_analyze_cli_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = npz(tmp_path, [{}, {}, {"brake_shift_m": {2: -12}}, {}])
    assert main(["analyze", str(path)]) == 0
    out = capsys.readouterr().out
    assert "coach.brake_early" in out
    assert "distance_m=10" in out
    assert "랩 1" in out and "무효(first)" in out
    assert "레퍼런스" in out
    assert "코너 3개" in out
    # 3랩의 코너별 델타 표
    assert "브레이크" in out and "손실" in out


def test_analyze_only_out_lap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = npz(tmp_path, [{}])
    assert main(["analyze", str(path)]) == 0
    out = capsys.readouterr().out
    assert "coach." not in out
    assert "유효 랩 없음" in out


def test_analyze_no_valid_lap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = npz(tmp_path, [{}, {"off_track": True}, {}])
    assert main(["analyze", str(path)]) == 0
    out = capsys.readouterr().out
    assert "무효(off_track)" in out and "유효 랩 없음" in out and "coach." not in out


def test_analyze_uses_track_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    (tracks / "synthetic.yaml").write_text(TRACK_YAML, encoding="utf-8")
    path = npz(tmp_path, [{}, {}, {"brake_shift_m": {2: -12}}, {}])
    assert main(["analyze", str(path), "--track-dir", str(tracks)]) == 0
    out = capsys.readouterr().out
    assert "코너 3개 (트랙 파일 Synthetic)" in out
    assert "coach.brake_early" in out


def test_analyze_max_per_lap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = npz(tmp_path, [{}, {}, {"brake_shift_m": {1: -10, 2: -20, 3: -30}}, {}])
    assert main(["analyze", str(path), "--max-per-lap", "1"]) == 0
    assert capsys.readouterr().out.count("coach.") == 1


def test_analyze_ibt_not_supported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "s.ibt"
    path.write_bytes(b"")
    assert main(["analyze", str(path)]) == 2
    assert "ibt 미지원" in capsys.readouterr().err


def test_analyze_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["analyze", str(tmp_path / "nope.npz")]) == 1
    assert "nope.npz" in capsys.readouterr().err


def test_analyze_bad_track_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    (tracks / "bad.yaml").write_text(TRACK_YAML.replace("number: 1", "number: 9"), "utf-8")
    path = npz(tmp_path, [{}, {}, {}])
    assert main(["analyze", str(path), "--track-dir", str(tracks)]) == 1
    assert "bad.yaml" in capsys.readouterr().err


def test_analyze_bad_zip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "broken.npz"
    path.write_bytes(b"PK\x03\x04 not really a zip")
    assert main(["analyze", str(path)]) == 1
    assert "broken.npz" in capsys.readouterr().err


def test_analyze_finish_at_end_of_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from tests.synthetic import SyntheticCorner

    corners = [SyntheticCorner(0.20, 0.30, 90), SyntheticCorner(0.985, 0.06, 90)]
    laps: list[dict[str, Any]] = [{"corners": corners} for _ in range(4)]
    laps[2] = {"corners": corners, "brake_shift_m": {1: -12}}
    frames = [
        f
        for f in synthetic_session_frames(laps)
        if f.lap < 4 or (f.lap == 4 and f.lap_dist_pct < 0.04)
    ]
    path = tmp_path / "s.npz"
    write_npz(path, synthetic_session(), frames)
    assert main(["analyze", str(path)]) == 0
    assert "coach.brake_early" in capsys.readouterr().out
