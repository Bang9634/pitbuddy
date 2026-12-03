"""분석이 내보내고 발화 쪽이 받는 메시지 (계약 2)."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType
from typing import Literal


class Priority(IntEnum):
    """값이 작을수록 먼저 말한다."""

    URGENT = 0
    STRATEGY = 1
    COACHING = 2
    INFO = 3


# 템플릿별 파라미터 (분석과 음성이 함께 따르는 단일 기준).
# 이름 접미사가 읽는 법을 정한다: _s = 초(소수 둘째 자리), _m = 미터(정수), _kmh = km/h(정수).
# 값은 항상 0 이상이며, 방향(일찍/늦게, 낮음)은 템플릿 ID가 나타낸다.
#   corner      코너 번호
#   loss_s      그 코너에서 잃은 시간
#   distance_m  조언 거리(관측 차이가 아니라 말할 값. 브레이크를 늦추라는 조언은 상한이 적용된 값)
#   speed_kmh   최저 속도 차이
TEMPLATE_PARAMS: Mapping[str, frozenset[str]] = {
    "coach.brake_early": frozenset({"corner", "loss_s", "distance_m"}),
    "coach.brake_late": frozenset({"corner", "loss_s", "distance_m"}),
    "coach.min_speed_low": frozenset({"corner", "loss_s", "speed_kmh"}),
    "coach.throttle_late": frozenset({"corner", "loss_s", "distance_m"}),
    "coach.time_loss": frozenset({"corner", "loss_s"}),
}


@dataclass(frozen=True, slots=True)
class Message:
    template_id: str  # 예: "coach.brake_early"
    params: Mapping[str, int | float]
    priority: Priority
    strength: Literal["light", "strong"]
    created_at: float  # session_time
    expires_at: float  # session_time. 이 시각이 지나면 버린다(안전장치)
    corner_start_pct: float | None = None  # 이 코너에 들어가기 전 구간에서만 말한다
    target_lap: int | None = None  # 이 랩의 그 코너 진입 전까지만 유효하다

    def __post_init__(self) -> None:
        # 호출자의 dict가 나중에 바뀌어도 검증된 메시지가 그대로이도록 읽기 전용 사본을 둔다.
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        for name, value in self.params.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"{self.template_id}: {name}={value} (0 이상의 유한한 값이어야 함)"
                )
        expected = TEMPLATE_PARAMS.get(self.template_id)
        if expected is None:
            return
        missing = expected - self.params.keys()
        extra = self.params.keys() - expected
        if missing or extra:
            raise ValueError(
                f"{self.template_id}: 빠진 파라미터 {sorted(missing)}, "
                f"모르는 파라미터 {sorted(extra)}"
            )
