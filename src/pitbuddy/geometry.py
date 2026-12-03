"""트랙 위치(LapDistPct, 0..1) 계산. analysis와 speech가 함께 쓴다."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CornerSpan:
    """코너 구간 [start_pct, end_pct). end_pct < start_pct이면 출발선(S/F)을 가로지른다."""

    number: int
    start_pct: float
    end_pct: float


@dataclass(frozen=True, slots=True)
class SpeakZone:
    """말해도 되는 구간(직선) [start_pct, end_pct). end_pct < start_pct이면 출발선을 가로지른다."""

    start_pct: float
    end_pct: float


def pct_in_span(pct: float, start: float, end: float) -> bool:
    """pct가 반개구간 [start, end)에 있는지. 1.0과 0.0은 같은 위치로 본다."""
    if end - start >= 1.0:  # 한 바퀴 전체
        return True
    p, s, e = pct % 1.0, start % 1.0, end % 1.0
    if s <= e:
        return s <= p < e
    return p >= s or p < e


def pct_distance(from_pct: float, to_pct: float) -> float:
    """진행 방향으로 from에서 to까지의 거리(0..1). 출발선을 넘으면 감싼다."""
    return (to_pct - from_pct) % 1.0
