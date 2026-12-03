"""텔레메트리 한 프레임과 세션 정보 (계약 1)."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SessionInfo:
    track_id: int
    track_name: str
    track_config: str
    track_length_m: float
    car_name: str


@dataclass(frozen=True, slots=True)
class Frame:
    """내 차의 한 순간. 단위는 SI(m, m/s, s, rad, L)."""

    session_time: float
    lap: int
    lap_dist: float
    lap_dist_pct: float
    speed: float
    throttle: float
    brake: float
    steering: float
    gear: int
    fuel_level: float
    on_pit_road: bool
    track_surface: int | None = None  # irsdk_TrkLoc: 3=OnTrack, 0=OffTrack
    incidents: int | None = None
    car_left_right: int | None = None  # 실시간 전용 (2단계)
