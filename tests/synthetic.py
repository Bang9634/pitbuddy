"""테스트용 합성 트랙과 랩.

길이 3000m, 기본 코너 3개. 직선 250km/h. 코너마다:
  브레이크 시작(start_pct + shift) → 일정 감속 → 정점 속도 도달 후 유지 → 정점(구간의 40% 지점)에서
  5m 유지 → 일정 가속으로 직선 속도 복귀.
브레이크를 일찍 밟으면 같은 감속으로 정점 속도에 일찍 도달해 그 속도로 더 오래 달리므로
실제로 시간이 는다.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pitbuddy.telemetry.frame import Frame, SessionInfo

TRACK_LENGTH_M = 3000.0
V_STRAIGHT = 250 / 3.6
DT = 1 / 60
_DS = 0.25  # 계산 격자 간격(m)
_APEX_FRACTION = 0.4
_APEX_HOLD_M = 5.0
_PARTIAL_EXIT_EXTRA_M = 100.0  # 부분 스로틀 탈출이 코너 끝 뒤로 이어지는 거리


@dataclass(frozen=True)
class SyntheticCorner:
    start_pct: float
    end_pct: float  # start보다 작으면 출발선을 가로지른다
    apex_kmh: float


CORNERS: list[SyntheticCorner] = [
    SyntheticCorner(0.20, 0.30, 90),
    SyntheticCorner(0.50, 0.60, 120),
    SyntheticCorner(0.80, 0.88, 150),
]


def synthetic_session() -> SessionInfo:
    return SessionInfo(
        track_id=999999,
        track_name="Synthetic",
        track_config="",
        track_length_m=TRACK_LENGTH_M,
        car_name="Test Car",
    )


@dataclass(frozen=True)
class _LapSettings:
    brake_shift_m: dict[int, float]
    min_speed_delta_kmh: dict[int, float]
    exit_throttle: dict[int, float]


def _profile(
    corners: Sequence[SyntheticCorner],
    settings: tuple[_LapSettings, _LapSettings, _LapSettings],
    track_length_m: float = TRACK_LENGTH_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """이전·현재·다음 랩을 이어 계산하고 가운데(현재) 랩을 돌려준다.

    코너는 시작한 랩의 설정을 따른다.
    그래서 출발선을 넘는 코너의 뒷부분은 이전 랩 설정으로 계산된다.
    """
    big_l = track_length_m
    d = np.arange(0.0, 3 * big_l, _DS)
    speed = np.full_like(d, V_STRAIGHT)
    brake = np.zeros_like(d)
    throttle = np.ones_like(d)
    steering = np.zeros_like(d)
    vs2 = V_STRAIGHT**2

    for lap_k in range(3):
        brake_shift_m = settings[lap_k].brake_shift_m
        min_speed_delta_kmh = settings[lap_k].min_speed_delta_kmh
        exit_throttle = settings[lap_k].exit_throttle
        for number, c in enumerate(corners, start=1):
            start = c.start_pct * big_l + lap_k * big_l
            span = ((c.end_pct - c.start_pct) % 1.0) * big_l
            apex = start + _APEX_FRACTION * span
            accel_from = apex + _APEX_HOLD_M
            va_nominal = c.apex_kmh / 3.6
            va = (c.apex_kmh + min_speed_delta_kmh.get(number, 0.0)) / 3.6
            bs = start + brake_shift_m.get(number, 0.0)
            a_nominal = (vs2 - va_nominal**2) / (2 * (apex - start))
            a_brake = max(a_nominal, (vs2 - va**2) / (2 * (apex - bs)))
            a_accel = (vs2 - va**2) / (2 * (start + span - accel_from))

            v_brake = np.sqrt(np.clip(vs2 - 2 * a_brake * (d - bs), va**2, vs2))
            v_accel = np.sqrt(np.clip(va**2 + 2 * a_accel * (d - accel_from), va**2, vs2))
            cap = np.where(d < bs, V_STRAIGHT, np.where(d < accel_from, v_brake, v_accel))

            active = cap < speed
            speed = np.where(active, cap, speed)
            braking = active & (d >= bs) & (d < accel_from) & (v_brake > va + 1e-9)
            holding = active & (d < accel_from) & ~braking
            brake = np.where(braking, 1.0, np.where(active, 0.0, brake))
            on_gas = np.where(active, 1.0, throttle)
            throttle = np.where(braking, 0.0, np.where(holding, 0.2, on_gas))
            if number in exit_throttle:
                partial = (d >= accel_from) & (d < start + span + _PARTIAL_EXIT_EXTRA_M)
                throttle = np.where(partial, exit_throttle[number], throttle)
            in_corner = (d >= start) & (d <= start + span)
            steering = np.where(in_corner, 0.3, steering)

    mid = (d >= big_l) & (d < 2 * big_l)
    return speed[mid], brake[mid], throttle[mid], steering[mid]


def synthetic_lap(
    lap: int,
    t0: float,
    *,
    brake_shift_m: dict[int, float] | None = None,
    min_speed_delta_kmh: dict[int, float] | None = None,
    exit_throttle: dict[int, float] | None = None,
    off_track: bool = False,
    pit: bool = False,
    corners: Sequence[SyntheticCorner] | None = None,
    prev: dict[str, Any] | None = None,
    next_: dict[str, Any] | None = None,
) -> list[Frame]:
    """랩 하나를 60Hz 프레임으로.

    brake_shift_m[c] = -12 이면 코너 c(1부터)의 브레이크를 12m 일찍 밟는다.
    exit_throttle[c] = 0.9 이면 코너 c의 정점 뒤 가속을 스로틀 0.9로 하고, 코너 끝 뒤 100m까지
    그 스로틀을 유지한다(속도 곡선은 같음).
    prev/next_는 이웃 랩의 설정(없으면 이 랩과 같음).
    """
    frames, _, _ = _lap_frames(
        lap,
        t0,
        None,
        brake_shift_m=brake_shift_m,
        min_speed_delta_kmh=min_speed_delta_kmh,
        exit_throttle=exit_throttle,
        off_track=off_track,
        pit=pit,
        corners=corners,
        prev=prev,
        next_=next_,
    )
    return frames


def _lap_frames(
    lap: int,
    t0: float,
    first_tick: int | None,
    *,
    brake_shift_m: dict[int, float] | None = None,
    min_speed_delta_kmh: dict[int, float] | None = None,
    exit_throttle: dict[int, float] | None = None,
    off_track: bool = False,
    pit: bool = False,
    corners: Sequence[SyntheticCorner] | None = None,
    prev: dict[str, Any] | None = None,
    next_: dict[str, Any] | None = None,
    track_length_m: float = TRACK_LENGTH_M,
) -> tuple[list[Frame], float, int]:
    """랩 하나의 (프레임, 정확한 랩타임, 다음 틱).

    t0 = 출발선을 지난 시각. first_tick이 None이면 t0부터 DT 간격(단독 랩). 정수면 세션 시간축의
    틱 first_tick부터 t0 + 랩타임 전까지의 틱마다 session_time = 틱 × DT로 샘플링한다.
    """
    me = _LapSettings(brake_shift_m or {}, min_speed_delta_kmh or {}, exit_throttle or {})

    def neighbor(kw: dict[str, Any] | None) -> _LapSettings:
        if kw is None:
            return me
        return _LapSettings(
            kw.get("brake_shift_m") or {},
            kw.get("min_speed_delta_kmh") or {},
            kw.get("exit_throttle") or {},
        )

    speed, brake, throttle, steering = _profile(
        CORNERS if corners is None else corners,
        (neighbor(prev), me, neighbor(next_)),
        track_length_m,
    )
    dist = np.arange(len(speed)) * _DS
    elapsed = np.concatenate([[0.0], np.cumsum(_DS / speed[:-1])])
    lap_time = elapsed[-1] + _DS / speed[-1]
    if first_tick is None:
        times = np.arange(0.0, lap_time, DT)
        stamps = [t0 + float(t) for t in times]
        next_tick = 0
    else:
        ticks: list[int] = []
        k = first_tick
        while k * DT - t0 < lap_time:
            ticks.append(k)
            k += 1
        times = np.maximum(np.array([k * DT for k in ticks]) - t0, 0.0)
        stamps = [k * DT for k in ticks]
        next_tick = k

    frames: list[Frame] = []
    for t, stamp in zip(times, stamps, strict=True):
        d_now = float(np.interp(t, elapsed, dist))
        pct = d_now / track_length_m
        v = float(np.interp(d_now, dist, speed))
        surface = 0 if off_track and 0.40 <= pct <= 0.42 else 3
        frames.append(
            Frame(
                session_time=stamp,
                lap=lap,
                lap_dist=d_now,
                lap_dist_pct=pct,
                speed=v,
                throttle=float(np.interp(d_now, dist, throttle)),
                brake=float(np.interp(d_now, dist, brake)),
                steering=float(np.interp(d_now, dist, steering)),
                gear=int(min(6, max(1, 1 + v // (V_STRAIGHT / 6)))),
                fuel_level=50.0 - 2.5 * (lap - 1) - 2.5 * pct,
                on_pit_road=pit and pct < 0.05,
                track_surface=surface,
                incidents=0,
            )
        )
    return frames, float(lap_time), next_tick


def synthetic_session_frames(
    laps: list[dict[str, Any]], track_length_m: float = TRACK_LENGTH_M
) -> list[Frame]:
    """laps의 각 dict는 synthetic_lap 키워드 인자. 랩 번호는 1부터 이어진다.

    세션 전체를 하나의 60Hz 시간축(session_time = k·DT)으로 샘플링한다. 랩 경계에서 샘플 위상이
    다시 0이 되지 않으므로 출발선을 넘는 창의 시간도 실제 주행처럼 연속이다. 정수 틱 커서 하나를
    이어 쓰므로 각 틱은 정확히 한 번만 나온다.
    """
    frames: list[Frame] = []
    crossing = 0.0  # 출발선을 지난 정확한 시각
    tick = 0
    for number, kwargs in enumerate(laps, start=1):
        prev = laps[number - 2] if number > 1 else None
        next_ = laps[number] if number < len(laps) else None
        lap_frames, lap_time, tick = _lap_frames(
            number, crossing, tick, prev=prev, next_=next_, track_length_m=track_length_m, **kwargs
        )
        frames += lap_frames
        crossing += lap_time
    return frames


LONG_TRACK_M = 29_000.0
LONG_CORNERS = 70


def long_track_session(laps: int = 4) -> tuple[SessionInfo, list[Frame]]:
    """성능 측정용 긴 트랙: 29km, 코너 70개(랩 약 8분). 3랩부터 몇 코너를 일찍 밟는다."""
    corners = [
        SyntheticCorner(i / LONG_CORNERS + 0.002, i / LONG_CORNERS + 0.008, 90 + 10 * (i % 7))
        for i in range(LONG_CORNERS)
    ]
    plan: list[dict[str, Any]] = [{"corners": corners} for _ in range(laps)]
    for k in range(2, laps):
        plan[k] = {"corners": corners, "brake_shift_m": {3: -12, 20: -8, 41: -15}}
    session = SessionInfo(
        track_id=999998,
        track_name="Synthetic Long",
        track_config="",
        track_length_m=LONG_TRACK_M,
        car_name="Test Car",
    )
    return session, synthetic_session_frames(plan, LONG_TRACK_M)


def realistic_session(
    track_length_m: float, n_corners: int, laps: int = 5
) -> tuple[SessionInfo, list[Frame]]:
    """성능 측정용 실제 크기 트랙: 코너를 고르게 둔다. 3·4랩에서 몇 코너를 일찍 밟는다."""
    corners = [
        SyntheticCorner(i / n_corners + 0.005, i / n_corners + 0.02, 90 + 10 * (i % 7))
        for i in range(n_corners)
    ]
    plan: list[dict[str, Any]] = [{"corners": corners} for _ in range(laps)]
    for k in (2, 3):
        plan[k] = {"corners": corners, "brake_shift_m": {2: -12, 7: -8}}
    session = SessionInfo(
        track_id=999997,
        track_name="Synthetic Realistic",
        track_config="",
        track_length_m=track_length_m,
        car_name="Test Car",
    )
    return session, synthetic_session_frames(plan, track_length_m)
