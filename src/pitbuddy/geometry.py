"""트랙 위치(LapDistPct, 0..1) 계산. analysis와 speech가 함께 쓴다."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CornerSpan:
    """코너 구간. end_pct < start_pct이면 출발선(S/F)을 가로지른다."""

    number: int
    start_pct: float
    end_pct: float


@dataclass(frozen=True, slots=True)
class SpeakZone:
    """말해도 되는 구간(직선). end_pct < start_pct이면 출발선을 가로지른다."""

    start_pct: float
    end_pct: float


def pct_in_span(pct: float, start: float, end: float) -> bool:
    if start <= end:
        return start <= pct <= end
    return pct >= start or pct <= end


def pct_distance(from_pct: float, to_pct: float) -> float:
    """진행 방향으로 from에서 to까지의 거리(0..1). 출발선을 넘으면 감싼다."""
    return (to_pct - from_pct) % 1.0
