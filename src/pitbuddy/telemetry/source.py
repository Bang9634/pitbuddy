"""텔레메트리 소스 인터페이스 (계약 1)."""

from collections.abc import Iterator
from typing import Protocol

from pitbuddy.telemetry.frame import Frame, SessionInfo


class TelemetrySource(Protocol):
    @property
    def session(self) -> SessionInfo: ...

    @property
    def realtime(self) -> bool:
        """실시간 소스면 True. 녹화 파일이면 False."""
        ...

    def frames(self) -> Iterator[Frame]:
        """시간순 프레임(약 60Hz). 소스가 끝나면 종료한다."""
        ...
