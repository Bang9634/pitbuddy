"""트랙 파일(YAML): 손으로 다듬은 코너·발화 구간. 있으면 자동 분할보다 우선한다(엔진에서 처리)."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from pitbuddy.geometry import CornerSpan, SpeakZone, pct_in_span
from pitbuddy.telemetry.frame import SessionInfo

TRACK_FILE_SUFFIXES = (".yaml", ".yml")


@dataclass(frozen=True)
class TrackFile:
    track_id: int
    config: str
    name: str
    corners: list[CornerSpan]
    speak_zones: list[SpeakZone]


def _overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """반개구간 두 개가 겹치는지(출발선 감싸기 포함). 길이 0 구간은 없다고 가정."""
    return pct_in_span(a[0], b[0], b[1]) or pct_in_span(b[0], a[0], a[1])


def _field(data: Mapping[str, Any], key: str, kind: type, where: str) -> Any:
    if key not in data:
        raise ValueError(f"{where}: '{key}'가 없습니다")
    value = data[key]
    # bool은 int의 하위 타입이지만 숫자로 받지 않는다.
    ok = isinstance(value, kind) and not isinstance(value, bool)
    if kind is float:
        ok = isinstance(value, int | float) and not isinstance(value, bool)
    if not ok:
        raise ValueError(f"{where}: '{key}'의 형식이 {kind.__name__}가 아닙니다: {value!r}")
    return value


def _pct(data: Mapping[str, Any], key: str, where: str) -> float:
    value = float(_field(data, key, float, where))
    if not 0.0 <= value < 1.0:
        raise ValueError(f"{where}: '{key}'={value}가 범위 [0, 1)를 벗어났습니다")
    return value


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where}: 매핑이어야 합니다")
    return cast(Mapping[str, Any], value)


def _items(data: Mapping[str, Any], key: str, where: str) -> list[Mapping[str, Any]]:
    raw = _field(data, key, list, where)
    return [_mapping(item, f"{where} {key}[{i}]") for i, item in enumerate(cast(list[Any], raw))]


def _parse(data: object, where: str) -> TrackFile:
    top = _mapping(data, where)
    track_id = int(_field(top, "track_id", int, where))
    config = str(_field(top, "config", str, where))
    name = str(_field(top, "name", str, where))

    corners: list[CornerSpan] = []
    for i, item in enumerate(_items(top, "corners", where)):
        w = f"{where} corners[{i}]"
        number = int(_field(item, "number", int, w))
        corners.append(CornerSpan(number, _pct(item, "start_pct", w), _pct(item, "end_pct", w)))
    zones: list[SpeakZone] = []
    for i, item in enumerate(_items(top, "speak_zones", where)):
        w = f"{where} speak_zones[{i}]"
        zones.append(SpeakZone(_pct(item, "start_pct", w), _pct(item, "end_pct", w)))

    _validate(corners, zones, where)
    return TrackFile(track_id, config, name, corners, zones)


def _validate(corners: list[CornerSpan], zones: list[SpeakZone], where: str) -> None:
    numbers = [c.number for c in corners]
    if numbers != list(range(1, len(corners) + 1)):
        raise ValueError(f"{where}: 코너 번호는 1부터 순서대로 1씩 늘어야 합니다: {numbers}")
    for c in corners:
        if c.start_pct == c.end_pct:
            raise ValueError(f"{where}: 코너 {c.number}의 길이가 0입니다")
    for z in zones:
        if z.start_pct == z.end_pct:
            raise ValueError(f"{where}: 발화 구간 {z.start_pct}의 길이가 0입니다")
    for i, a in enumerate(corners):
        for b in corners[i + 1 :]:
            if _overlaps((a.start_pct, a.end_pct), (b.start_pct, b.end_pct)):
                raise ValueError(f"{where}: 코너 {a.number}와 {b.number}가 겹칩니다")
    for z in zones:
        for c in corners:
            if _overlaps((z.start_pct, z.end_pct), (c.start_pct, c.end_pct)):
                raise ValueError(
                    f"{where}: 발화 구간 [{z.start_pct}, {z.end_pct})이 코너 {c.number}와 겹칩니다"
                )


def load_track_file(path: Path) -> TrackFile:
    """트랙 파일을 읽고 검증한다. 형식·값이 잘못되면 ValueError(무엇이 잘못됐는지 포함)."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: YAML을 읽을 수 없습니다: {e}") from e
    return _parse(data, str(path))


def _candidates(dirs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for d in dirs:
        if d.is_dir():
            paths += sorted(p for p in d.iterdir() if p.suffix in TRACK_FILE_SUFFIXES)
    return paths


def find_track_file(session: SessionInfo, dirs: list[Path]) -> TrackFile | None:
    """dirs 순서대로(폴더 안은 파일 이름 순) track_id와 config가 같은 첫 파일.

    다른 트랙의 파일은 읽을 수 없어도 건너뛴다. 일치하는 파일이 잘못되었으면 ValueError.
    """
    for path in _candidates(dirs):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            continue
        if not isinstance(data, Mapping):
            continue
        header = cast(Mapping[str, Any], data)
        if header.get("track_id") == session.track_id and header.get("config") == (
            session.track_config
        ):
            return _parse(header, str(path))
    return None
