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
    from pitbuddy.engine import SpokenRecord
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

    replay = commands.add_parser("replay", help="녹화 파일을 재생하며 코칭을 실제로 말한다")
    replay.add_argument("file", type=Path, help=".npz 녹화 파일 (.ibt는 아직 미지원)")
    replay.add_argument("--lang", choices=["ko", "en"], default="ko")
    replay.add_argument(
        "--voices",
        type=Path,
        action="append",
        help="음성 팩 폴더(여러 번 지정하면 앞 폴더 우선). 생략하면 voices/<lang>",
    )
    replay.add_argument("--track-dir", type=Path, help="트랙 파일(YAML)을 찾을 폴더")
    replay.add_argument("--max-per-lap", type=int, choices=[1, 2], default=2, help="랩당 코칭 수")
    replay.add_argument(
        "--fast", action="store_true", help="소리 없이 기다리지 않고 돌려 발화 기록 표만 출력"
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


def _lap_line(lap: "Lap", lap_time: float | None = None, note: str = "") -> str:
    state = "유효" if lap.valid else f"무효({lap.invalid_reason})"
    shown = lap_time if lap_time is not None else lap.lap_time
    return f"랩 {lap.number}  {shown:7.3f}s  {state}{note}"


def _signed(value: float | None, digits: int) -> str:
    return "—" if value is None else f"{value:+.{digits}f}"


def _delta_table(deltas: "list[CornerDelta]") -> list[str]:
    lines = ["  코너  브레이크(m)  최저속(km/h)  스로틀(m)   손실(s)"]
    for d in sorted(deltas, key=lambda d: d.corner):
        brake = _signed(d.brake_m, 1) + ("*" if d.brake_clamped else "")
        lines.append(
            f"  {d.corner:>4}  {brake:>11}  {_signed(d.min_speed * 3.6, 1):>12}"
            f"  {_signed(d.throttle_m, 1):>9}  {_signed(d.loss_s, 3):>8}"
        )
    return lines


def _message_line(m: "Message") -> str:
    params = " ".join(
        f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.params.items()
    )
    return f"  → 메시지 {m.template_id} {params}  대상 랩 {m.target_lap}  {m.strength}"


def _corner_lines(corners: "list[CornerSpan]", source: str) -> list[str]:
    lines = [f"코너 {len(corners)}개 ({source})"]
    for c in corners:
        across = "  (출발선을 넘음)" if c.end_pct < c.start_pct else ""
        lines.append(f"  코너 {c.number}  {c.start_pct:.3f} → {c.end_pct:.3f}{across}")
    return lines


def _analyze(args: argparse.Namespace) -> int:
    import zipfile

    from pitbuddy.analysis.coach import Coach, SeedPicker
    from pitbuddy.analysis.compare import clear_cache as clear_compare_cache
    from pitbuddy.analysis.compare import crossing_lap_time
    from pitbuddy.analysis.corners import clear_cache as clear_corners_cache
    from pitbuddy.analysis.corners import segment_corners
    from pitbuddy.telemetry.align import LapAligner
    from pitbuddy.telemetry.npz import NpzSource
    from pitbuddy.track import find_track_file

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
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        print(f"{path}: 읽을 수 없음: {e}", file=sys.stderr)
        return 1

    length = session.track_length_m
    print(
        f"세션: {session.track_name} (track_id {session.track_id}, config {session.track_config!r})"
        f"  길이 {length:.0f}m  차 {session.car_name}"
    )
    print("플레이어가 없으므로 고른 메시지는 모두 말한 것으로 본다(강도·반복 억제에 반영).")
    print("* = 브레이크를 창 시작 전부터 밟고 있어 거리 조언에 쓰지 않음")
    # 랩 카운터와 위치 감싸기의 어긋남을 먼저 고친다(엔진과 같다). 트랙 길이는 견인 판정에 쓴다.
    aligner = LapAligner(track_length_m=length)
    picker = SeedPicker(length)  # 출발선을 정상적으로 지나 끝난 첫 유효 랩을 seed로(엔진과 같다)
    shown = 0
    coach: Coach | None = None
    seed: Lap | None = None
    corner_note = ""
    corners: list[CornerSpan] = []
    last: Frame | None = None
    for raw in source.frames():
        frame = aligner.align(raw)
        last = frame
        if coach is not None:
            for m in coach.feed(frame):
                coach.mark_spoken(m)
            continue
        lap = picker.feed(frame)
        for rejected in picker.rejected[shown:]:
            note = "  (출발선을 정상적으로 지나지 않음)" if rejected.valid else ""
            print(_lap_line(rejected, note=note))
        shown = len(picker.rejected)
        if lap is None:
            continue
        seed = lap
        if track is not None:
            corners, corner_note = list(track.corners), f"트랙 파일 {track.name}"
        else:
            corners, corner_note = segment_corners(lap, length), f"랩 {lap.number}에서 자동 분할"
        # 인계: 여기까지의 프레임은 이미 splitter에 들어갔으므로 다음 프레임부터 Coach에 넣는다.
        coach = Coach(corners, length, args.max_per_lap, seed=lap, splitter=picker.splitter)
    if coach is not None:
        for m in coach.finish():  # 녹화 끝: 보류 중인 후보를 정리해 낸다
            coach.mark_spoken(m)
    clear_compare_cache()  # 세션이 끝났다: 분석 캐시가 랩을 붙잡지 않게
    clear_corners_cache()

    if coach is not None and seed is not None:
        # seed 랩타임도 출발선 통과 보간으로(다음 랩이 이어져 있으면)
        following = next((e.lap for e in coach.evaluations if e.lap.lead_in is seed.frames), None)
        if following is not None:
            seed_time = crossing_lap_time(seed, following.frames, length)
        else:  # 다음 랩이 끝나기 전에 파일이 끝남: Coach가 지금까지의 다음 랩 샘플로 보간한 값
            seed_time = coach.reference_time if coach.reference is seed else None
        print(_lap_line(seed, seed_time, "  → 레퍼런스(첫 유효 랩)"))
        print("\n".join(_corner_lines(corners, corner_note)))
        for e in coach.evaluations:
            note = ""
            if e.lap.valid and e.reference_number is not None:
                note = f"  (레퍼런스 랩 {e.reference_number} 대비)"
            print(_lap_line(e.lap, e.lap_time, note))
            if e.deltas:
                print("\n".join(_delta_table(e.deltas)))
            for m in e.messages:
                print(_message_line(m))
            if e.promoted:
                print("  → 레퍼런스가 됨(더 빠른 유효 랩)")
    if last is not None:
        print(f"랩 {last.lap}  미완성(파일 끝) — 평가하지 않음")
    if coach is None:
        print("유효 랩 없음 — 코칭 메시지 없음")
    return 0


def _record_lines(records: "list[SpokenRecord]") -> list[str]:
    lines = [f"발화 {len(records)}개"]
    if not records:
        return lines
    lines.append("  재생 랩  시작(s)    끝(s)  진행도(시작→끝)    평가 랩  대상 랩  중단  대사")
    for r in records:
        params = " ".join(
            f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.params.items()
        )
        lines.append(
            f"  {r.start_lap:>7}  {r.start_time:7.2f}  {r.end_time:7.2f}"
            f"  {r.start_progress:7.3f}→{r.end_progress:7.3f}"
            f"  {r.evaluated_lap if r.evaluated_lap is not None else '—':>7}"
            f"  {r.target_lap if r.target_lap is not None else '—':>7}"
            f"  {'예' if r.forced_stop else '':>4}  {r.template_id} {params}"
        )
    return lines


def _voice_dirs(explicit: list[Path] | None, lang: str) -> list[Path]:
    """음성 팩 폴더: --voices로 준 폴더(앞이 우선) 다음에 기본 폴더 voices/<lang>(있으면).

    조각 몇 개만 든 사용자 폴더를 줘도 나머지 조각은 기본 팩에서 찾는다.
    """
    default = Path("voices") / lang
    dirs = list(explicit or [])
    if default not in dirs and (not dirs or default.is_dir()):
        dirs.append(default)
    return dirs


def _replay(args: argparse.Namespace) -> int:
    import zipfile

    from pitbuddy.engine import Engine, EngineStartError
    from pitbuddy.speech.player import AudioDeviceError, Player, SilentPlayer, SoundDevicePlayer
    from pitbuddy.telemetry.npz import NpzSource

    path = cast(Path, args.file)
    if path.suffix.lower() == ".ibt":
        print("ibt 미지원(T11): .npz 파일을 쓰세요", file=sys.stderr)
        return 2
    lang = cast(str, args.lang)
    voices = _voice_dirs(cast("list[Path] | None", args.voices), lang)
    track_dir = cast("Path | None", args.track_dir)
    dirs = ([track_dir] if track_dir is not None else []) + [_BUILTIN_TRACK_DIR]
    fast = cast(bool, args.fast)
    try:
        source = NpzSource(path)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        print(f"{path}: 읽을 수 없음: {e}", file=sys.stderr)
        return 1
    player: Player
    if fast:
        player = SilentPlayer()
    else:
        try:
            player = SoundDevicePlayer()
        except AudioDeviceError as e:
            print(f"{e} (--fast로 소리 없이 돌릴 수 있음)", file=sys.stderr)
            return 1
    engine = Engine(
        source,
        lang=lang,
        pack_dirs=voices,
        track_dirs=dirs,
        player=player,
        max_per_lap=cast(int, args.max_per_lap),
        pace=not fast,
    )
    if not fast:
        print("실시간 재생 중 (Ctrl+C로 중단)")
    try:
        engine.run()
    except EngineStartError as e:
        print(f"시작할 수 없음: {e}", file=sys.stderr)
        return 1
    except AudioDeviceError as e:
        print(f"{e} (--fast로 소리 없이 돌릴 수 있음)", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("중단됨")
    print("\n".join(_record_lines(engine.records)))
    if engine.coach is None:
        print("유효 랩 없음 — 코칭하지 않음")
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
    if args.command == "replay":
        return _replay(args)
    return 0
