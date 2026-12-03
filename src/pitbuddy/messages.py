"""분석이 내보내고 발화 쪽이 받는 메시지 (계약 2)."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal


class Priority(IntEnum):
    """값이 작을수록 먼저 말한다."""

    URGENT = 0
    STRATEGY = 1
    COACHING = 2
    INFO = 3


@dataclass(frozen=True, slots=True)
class Message:
    template_id: str  # 예: "coach.brake_early"
    params: Mapping[str, int | float]  # 이름 접미사로 읽는 법 결정: _s(초), _m(미터), _kmh
    priority: Priority
    strength: Literal["light", "strong"]
    created_at: float  # session_time
    expires_at: float  # session_time
    corner_start_pct: float | None = None  # 이 코너에 들어가기 전 구간에서만 말한다
