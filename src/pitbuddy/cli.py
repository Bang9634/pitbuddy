"""pitbuddy 명령줄 진입점."""

import argparse

from pitbuddy import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pitbuddy",
        description="iRacing용 AI 레이스 엔지니어",
    )
    parser.add_argument("--version", action="version", version=f"pitbuddy {__version__}")
    parser.add_subparsers(dest="command", metavar="<command>")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    return 0
