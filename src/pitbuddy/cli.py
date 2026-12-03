"""pitbuddy 명령줄 진입점."""

import argparse
import io
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

from pitbuddy import __version__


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
    return 0
