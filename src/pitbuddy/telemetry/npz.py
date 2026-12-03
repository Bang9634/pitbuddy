"""fixture·녹화용 .npz 형식.

Frame 필드별 배열 + 세션 정보 JSON. 선택 필드는 값이 전부 없으면 열을 생략하고,
일부만 없으면 값 배열과 `__mask__<필드>`(True = 값 있음)를 함께 저장한다.
읽을 때 파일에 없는 열은 None이 된다(이후 버전에서 추가된 채널 포함).
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np

from pitbuddy.telemetry.frame import Frame, SessionInfo

_OPTIONAL = ("track_surface", "incidents", "car_left_right")
_FORMAT_VERSION = 1
_MASK = "__mask__"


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
                columns[_MASK + f.name] = np.asarray(present)
                values = [0 if v is None else v for v in values]
        columns[f.name] = np.asarray(values)
    meta = {"version": _FORMAT_VERSION, "session": asdict(session)}
    columns["__meta__"] = np.asarray(json.dumps(meta))
    with path.open("wb") as fh:  # 경로를 그대로 쓴다(numpy가 .npz를 덧붙이지 않게)
        np.savez_compressed(fh, allow_pickle=False, **columns)


class NpzSource:
    def __init__(self, path: Path) -> None:
        with np.load(path) as data:
            meta = json.loads(str(data["__meta__"]))
            if meta["version"] != _FORMAT_VERSION:
                raise ValueError(f"지원하지 않는 npz 형식 버전: {meta['version']}")
            self._session = SessionInfo(**meta["session"])
            known = {f.name for f in fields(Frame)}
            wanted = known | {_MASK + name for name in _OPTIONAL}
            # 모르는 배열(이후 버전에서 추가된 채널)은 읽지 않는다.
            self._columns: dict[str, np.ndarray[Any, Any]] = {
                k: data[k] for k in data.files if k in wanted
            }
        missing = sorted(known - set(_OPTIONAL) - self._columns.keys())
        if missing:
            raise ValueError(f"{path}: 필수 열 없음 {missing}")
        self._n = len(self._columns["session_time"])
        for name, column in self._columns.items():
            if column.ndim != 1 or len(column) != self._n:
                raise ValueError(f"{path}: {name} 열의 길이·차원이 session_time과 다름")
        t = self._columns["session_time"]
        if not bool(np.all(np.isfinite(t))) or (self._n > 1 and not bool(np.all(t[1:] > t[:-1]))):
            raise ValueError(
                f"{path}: session_time이 유한하고 순증가해야 함 (세션 하나, 중복 없는 틱)"
            )

    @property
    def session(self) -> SessionInfo:
        return self._session

    @property
    def realtime(self) -> bool:
        return False

    def frames(self) -> Iterator[Frame]:
        names = [f.name for f in fields(Frame) if f.name in self._columns]
        masks = {name: self._columns.get(_MASK + name) for name in names}
        for i in range(self._n):
            kwargs: dict[str, Any] = {}
            for name in names:
                mask = masks[name]
                kwargs[name] = (
                    None if mask is not None and not mask[i] else self._columns[name][i].item()
                )
            yield Frame(**kwargs)
