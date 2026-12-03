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
    # None은 "이 소스가 그 값을 주지 않음"을 뜻한다.
    # irsdk_TrkLoc 원값: -1=NotInWorld(차고 등), 0=OffTrack, 1=InPitStall,
    # 2=ApproachingPits, 3=OnTrack
    track_surface: int | None = None
    incidents: int | None = None
    # irsdk_CarLeftRight 원값: 0=Off, 1=Clear, 2=CarLeft, 3=CarRight, 4=CarLeftRight,
    # 5=2CarsLeft, 6=2CarsRight. 1(Clear)이 "옆에 차 없음"이므로 참/거짓으로 읽지 말 것. (2단계)
    car_left_right: int | None = None
