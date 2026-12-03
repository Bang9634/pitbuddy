"""pitbuddy 명령줄 진입점."""

import argparse
import io
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pitbuddy import __version__

if TYPE_CHECKING:
    from pitbuddy.analysis.compare import CornerDelta
    from pitbuddy.analysis.laps import Lap
    from pitbuddy.geometry import CornerSpan
    from pitbuddy.messages import Message
    from pitbuddy.telemetry.frame import Frame

# 패키지에 들어 있는 트랙 파일 폴더(T11에서 채움). --track-dir 다음에 찾는다.
_BUILTIN_TRACK_DIR = Path(__file__).parent / "data" / "tracks"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pitbuddy",
        description="iRacing용 AI 레이스 엔지니어",
    )
    parser.add_argument("--version", action="version", version=f"pitbuddy {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    voices = commands.add_parser("voices", help="음성 팩 관리")
    voices.set_defaults(voices_parser=voices)
    voices_commands = voices.add_subparsers(dest="voices_command", metavar="<voices-command>")
    build = voices_commands.add_parser("build", help="OS 내장 TTS로 기본 음성 팩을 만든다")
    build.add_argument("--lang", choices=["ko", "en"], required=True)
    build.add_argument("--out", type=Path, required=True, help="WAV를 쓸 폴더")

    analyze = commands.add_parser(
        "analyze", help="녹화 파일을 분석해 랩·코너 델타·코칭 메시지를 출력"
    )
    analyze.add_argument("file", type=Path, help=".npz 녹화 파일 (.ibt는 아직 미지원)")
    analyze.add_argument("--track-dir", type=Path, help="트랙 파일(YAML)을 찾을 폴더")
    analyze.add_argument(
        "--max-per-lap", type=int, choices=[1, 2], default=2, help="랩당 메시지 수"
    )
    return parser


def _voices(args: argparse.Namespace) -> int:
    if args.voices_command is None:
        cast(argparse.ArgumentParser, args.voices_parser).print_help()
        return 2
    # 무거운 모듈(numpy)은 필요한 명령에서만 불러온다.
    from pitbuddy.speech import voicepack
    from pitbuddy.speech.templates import Templates

    lang = cast(str, args.lang)
    out = cast(Path, args.out)
    try:
        tts = voicepack.system_tts()
        count = voicepack.build_voice_pack(Templates.load("ko" if lang == "ko" else "en"), out, tts)
    except subprocess.CalledProcessError as e:
        cmd = cast(object, e.cmd)
        first = cast("list[object]", cmd)[0] if isinstance(cmd, list | tuple) else cmd
        tool = Path(str(first)).name
        detail = e.stderr.strip() if isinstance(e.stderr, str) else ""
        print(f"음성 팩을 만들지 못함: {tool} 실패(종료 코드 {e.returncode})", file=sys.stderr)
        if detail:
            print(detail, file=sys.stderr)
        return 1
    except (RuntimeError, OSError, ValueError) as e:
        print(f"음성 팩을 만들지 못함: {e}", file=sys.stderr)
        return 1
    print(f"조각 {count}개를 {out}에 만들었음")
    return 0


def _lap_line(lap: "Lap", note: str = "") -> str:
    state = "유효" if lap.valid else f"무효({lap.invalid_reason})"
    return f"랩 {lap.number}  {lap.lap_time:7.3f}s  {state}{note}"


def _signed(value: float | None, digits: int) -> str:
    return "—" if value is None else f"{value:+.{digits}f}"


def _delta_table(deltas: "list[CornerDelta]") -> list[str]:
    lines = ["  코너  브레이크(m)  최저속(km/h)  스로틀(m)   손실(s)"]
    for d in deltas:
        lines.append(
            f"  {d.corner:>4}  {_signed(d.brake_m, 1):>11}  {_signed(d.min_speed * 3.6, 1):>12}"
            f"  {_signed(d.throttle_m, 1):>9}  {_signed(d.loss_s, 3):>8}"
        )
    return lines


def _message_line(frame: "Frame", m: "Message") -> str:
    params = " ".join(f"{k}={v}" for k, v in m.params.items())
    return (
        f"  → 메시지 [랩 {frame.lap} {frame.lap_dist_pct:.3f} 지점] {m.template_id} {params}"
        f"  대상 랩 {m.target_lap}  {m.strength}"
    )


def _corner_lines(corners: "list[CornerSpan]", source: str) -> list[str]:
    lines = [f"코너 {len(corners)}개 ({source})"]
    for c in corners:
        across = "  (출발선을 넘음)" if c.end_pct < c.start_pct else ""
        lines.append(f"  코너 {c.number}  {c.start_pct:.3f} → {c.end_pct:.3f}{across}")
    return lines


def _analyze(args: argparse.Namespace) -> int:
    from pitbuddy.analysis.coach import Coach
    from pitbuddy.analysis.compare import compare_laps
    from pitbuddy.analysis.corners import segment_corners
    from pitbuddy.analysis.laps import LapSplitter
    from pitbuddy.telemetry.npz import NpzSource
    from pitbuddy.track import find_track_file

    class RecordingSplitter(LapSplitter):
        """Coach 안에서 끝난 랩도 출력할 수 있게 낸 Lap을 모아 둔다."""

        def __init__(self) -> None:
            super().__init__()
            self.completed: list[Lap] = []

        def feed(self, frame: "Frame") -> "Lap | None":
            lap = super().feed(frame)
            if lap is not None:
                self.completed.append(lap)
            return lap

    path = cast(Path, args.file)
    if path.suffix.lower() == ".ibt":
        print("ibt 미지원(T11): .npz 파일을 쓰세요", file=sys.stderr)
        return 2
    track_dir = cast("Path | None", args.track_dir)
    dirs = ([track_dir] if track_dir is not None else []) + [_BUILTIN_TRACK_DIR]
    try:
        source = NpzSource(path)
        session = source.session
        track = find_track_file(session, dirs)
    except (OSError, ValueError, KeyError) as e:
        print(f"{path}: 읽을 수 없음: {e}", file=sys.stderr)
        return 1

    length = session.track_length_m
    print(
        f"세션: {session.track_name} (track_id {session.track_id}, config {session.track_config!r})"
        f"  길이 {length:.0f}m  차 {session.car_name}"
    )
    splitter = RecordingSplitter()
    coach: Coach | None = None
    corners: list[CornerSpan] = []
    last: Frame | None = None
    for frame in source.frames():
        last = frame
        if coach is None:
            lap = splitter.feed(frame)
            if lap is None:
                continue
            splitter.completed.clear()
            if not lap.valid:
                print(_lap_line(lap))
                continue
            print(_lap_line(lap, "  → 레퍼런스(첫 유효 랩)"))
            if track is not None:
                corners = list(track.corners)
                print("\n".join(_corner_lines(corners, f"트랙 파일 {track.name}")))
            else:
                corners = segment_corners(lap, length)
                print("\n".join(_corner_lines(corners, f"랩 {lap.number}에서 자동 분할")))
            coach = Coach(corners, length, args.max_per_lap, seed=lap, splitter=splitter)
            continue
        before = coach.reference
        emitted = coach.feed(frame)
        for lap in splitter.completed:
            note = ""
            if lap.valid and coach.reference is lap:
                note = f"  → 레퍼런스 교체(이전 랩 {before.number if before else '-'})"
            elif lap.valid and before is not None:
                note = f"  (레퍼런스 랩 {before.number} 대비)"
            print(_lap_line(lap, note))
            if lap.valid and before is not None:
                print("\n".join(_delta_table(compare_laps(lap, before, corners, length))))
        splitter.completed.clear()
        for m in emitted:
            print(_message_line(frame, m))

    if last is not None:
        print(f"랩 {last.lap}  미완성(파일 끝) — 평가하지 않음")
    if coach is None:
        print("유효 랩 없음 — 코칭 메시지 없음")
    elif any(c.end_pct < c.start_pct for c in corners):
        print("참고: 출발선을 넘는 코너는 표에 없고, 다음 랩에서 코너 끝을 지날 때 평가한다")
    return 0


def _tolerate_unencodable_output() -> None:
    """한국어를 못 쓰는 인코딩(예: Windows cp1252 리다이렉트)에서도 stdout 출력이 죽지 않게 한다.

    stderr는 Python 기본값(backslashreplace)이 이미 안전하므로 건드리지 않는다.
    """
    stdout = sys.stdout
    if isinstance(stdout, io.TextIOWrapper):
        cast("io.TextIOWrapper[Any]", stdout).reconfigure(errors="backslashreplace")


def main(argv: list[str] | None = None) -> int:
    _tolerate_unencodable_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    if args.command == "voices":
        return _voices(args)
    if args.command == "analyze":
        return _analyze(args)
    return 0
