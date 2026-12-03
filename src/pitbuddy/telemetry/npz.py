"""fixture·녹화용 .npz 형식. Frame 필드별 배열 + 세션 정보 JSON."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np

from pitbuddy.telemetry.frame import Frame, SessionInfo

_OPTIONAL = ("track_surface", "incidents", "car_left_right")
_FORMAT_VERSION = 1


def write_npz(path: Path, session: SessionInfo, frames: Iterable[Frame]) -> None:
    rows = list(frames)
    columns: dict[str, np.ndarray[Any, Any]] = {}
    for f in fields(Frame):
        values = [getattr(r, f.name) for r in rows]
        if f.name in _OPTIONAL:
            present = [v is not None for v in values]
            if not any(present):
                continue
            if not all(present):
                raise ValueError(f"{f.name}: 일부 프레임만 값이 있음 (전부 있거나 전부 없어야 함)")
        columns[f.name] = np.asarray(values)
    meta = {"version": _FORMAT_VERSION, "session": asdict(session)}
    columns["__meta__"] = np.asarray(json.dumps(meta))
    np.savez_compressed(path, allow_pickle=False, **columns)


class NpzSource:
    def __init__(self, path: Path) -> None:
        with np.load(path) as data:
            meta = json.loads(str(data["__meta__"]))
            if meta["version"] != _FORMAT_VERSION:
                raise ValueError(f"지원하지 않는 npz 형식 버전: {meta['version']}")
            self._session = SessionInfo(**meta["session"])
            self._columns: dict[str, np.ndarray[Any, Any]] = {
                k: data[k] for k in data.files if k != "__meta__"
            }

    @property
    def session(self) -> SessionInfo:
        return self._session

    @property
    def realtime(self) -> bool:
        return False

    def frames(self) -> Iterator[Frame]:
        names = [f.name for f in fields(Frame) if f.name in self._columns]
        for i in range(len(self._columns["session_time"])):
            yield Frame(**{name: self._columns[name][i].item() for name in names})
