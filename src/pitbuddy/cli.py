"""pitbuddy 명령줄 진입점."""

import argparse
import io
import sys
from typing import Any, cast

from pitbuddy import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pitbuddy",
        description="iRacing용 AI 레이스 엔지니어",
    )
    parser.add_argument("--version", action="version", version=f"pitbuddy {__version__}")
    parser.add_subparsers(dest="command", metavar="<command>")
    return parser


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
    return 0
