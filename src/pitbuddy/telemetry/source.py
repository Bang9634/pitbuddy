"""텔레메트리 소스 인터페이스 (계약 1)."""

from collections.abc import Iterator
from typing import Protocol

from pitbuddy.telemetry.frame import Frame, SessionInfo


class TelemetrySource(Protocol):
    """텔레메트리 소스.

    규칙:
    - `frames()` 한 번은 세션 하나다. 실시간 소스는 iRacing 세션이 바뀌거나 연결이 끊기면
      스트림을 끝낸다.
      소비자(엔진)는 스트림이 끝나면 레퍼런스·대기열 같은 세션 상태를 버린다.
    - `session`은 `frames()`가 첫 프레임을 내기 전에 준비된다.
    - `session_time`은 스트림 안에서 순증가한다. 같은 틱을 두 번 내지 않는다.
    """

    @property
    def session(self) -> SessionInfo: ...

    @property
    def realtime(self) -> bool:
        """실시간 소스면 True. 녹화 파일이면 False."""
        ...

    def frames(self) -> Iterator[Frame]:
        """시간순 프레임(약 60Hz). 소스가 끝나면 종료한다."""
        ...
