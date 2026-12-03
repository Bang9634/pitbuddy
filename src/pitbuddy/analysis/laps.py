"""랩 분할과 유효 랩 판정."""

from collections.abc import Sequence
from dataclasses import dataclass

from pitbuddy.telemetry.frame import Frame

# irsdk_TrkLoc: -1=NotInWorld, 1=InPitStall, 2=ApproachingPits → 피트로 본다.
PIT_SURFACES = frozenset({-1, 1, 2})
OFF_TRACK_SURFACE = 0
# 랩 커버리지(lap_dist_pct 최댓값 - 최솟값)가 이보다 작으면 완주하지 않은 랩.
MIN_LAP_COVERAGE = 0.97
# 피트에서 이 속도(m/s) 미만이면 정차로 본다.
PARKED_SPEED = 0.5


@dataclass(frozen=True)
class Lap:
    number: int
    frames: tuple[Frame, ...]
    lap_time: float  # 마지막 프레임 - 첫 프레임 session_time
    valid: bool
    # "first", "pit", "off_track", "incident", "incomplete", "lap_jump" 중 첫 사유
    invalid_reason: str | None
    # 직전 랩의 프레임(피트 정차는 정차마다 첫·마지막 프레임만). 랩 번호가 끊기거나 첫 랩이면 ()
    lead_in: tuple[Frame, ...]


def _is_pit(frame: Frame) -> bool:
    return frame.on_pit_road or frame.track_surface in PIT_SURFACES


def _is_parked(frame: Frame) -> bool:
    return _is_pit(frame) and frame.speed < PARKED_SPEED


def window_is_clean(frames: Sequence[Frame]) -> bool:
    """비교 창 안의 프레임이 모두 정상 주행인지.

    피트·트랙 이탈 프레임이 없고, 사고 카운트가 늘지 않고, 랩 번호가 0 또는 1씩만 바뀌어야 한다.
    track_surface·incidents가 None인 프레임은 그 규칙만 건너뛴다(사고 카운트는 마지막으로
    알려진 값과 비교). 빈 창은 깨끗하다고 본다.
    """
    last_incidents: int | None = None
    prev_lap: int | None = None
    for f in frames:
        if _is_pit(f) or f.track_surface == OFF_TRACK_SURFACE:
            return False
        if f.incidents is not None:
            if last_incidents is not None and f.incidents > last_incidents:
                return False
            last_incidents = f.incidents
        if prev_lap is not None and f.lap - prev_lap not in (0, 1):
            return False
        prev_lap = f.lap
    return True


class LapSplitter:
    """프레임을 받아 랩이 끝날 때 완성된 Lap을 낸다.

    랩은 Frame.lap이 바뀌는 첫 프레임에서 끝난다. 스트림의 마지막 랩은 끝나는 프레임이 없으므로
    나오지 않는다. 피트 정차 중 프레임은 정차마다 첫 프레임과 가장 최근 프레임만 남긴다
    (긴 정차가 메모리에 쌓이지 않도록. 그 랩은 어차피 "pit"으로 무효).
    """

    def __init__(self) -> None:
        self._frames: list[Frame] = []
        self._lap_incident: bool = False
        # 랩 판정에 쓰는 사실을 프레임이 들어올 때 모은다(랩 끝에서 프레임 전체를 다시 훑지 않게).
        self._lap_pit = False
        self._lap_off_track = False
        self._pct_min: float | None = None  # min()/max()와 같은 접기(NaN 비교 포함)
        self._pct_max: float | None = None
        # 프레임 사이에서 이어지는 상태
        self._last_incidents: int | None = None
        self._prev_lap: Lap | None = None

    @property
    def current(self) -> tuple[Frame, ...]:
        """아직 끝나지 않은 지금 랩의 프레임(피트 정차는 줄인 것)."""
        return tuple(self._frames)

    def feed(self, frame: Frame) -> Lap | None:
        done: Lap | None = None
        if self._frames and frame.lap != self._frames[0].lap:
            done = self._finish()
        if frame.incidents is not None:
            if self._last_incidents is not None and frame.incidents > self._last_incidents:
                self._lap_incident = True
            self._last_incidents = frame.incidents
        fs = self._frames
        if _is_parked(frame) and len(fs) >= 2 and _is_parked(fs[-1]) and _is_parked(fs[-2]):
            fs[-1] = frame  # 정차 중: 이 랩은 어차피 "pit"이므로 위치 범위는 세지 않아도 된다
        else:
            fs.append(frame)
            pct = frame.lap_dist_pct
            if self._pct_min is None or self._pct_max is None:
                self._pct_min = self._pct_max = pct
            else:
                if pct < self._pct_min:
                    self._pct_min = pct
                if pct > self._pct_max:
                    self._pct_max = pct
        self._lap_pit = self._lap_pit or _is_pit(frame)
        self._lap_off_track = self._lap_off_track or frame.track_surface == OFF_TRACK_SURFACE
        return done

    def _finish(self) -> Lap:
        frames = tuple(self._frames)
        number = frames[0].lap
        prev = self._prev_lap
        continuous = prev is not None and number == prev.number + 1
        reason = self._invalid_reason(frames, first=prev is None, continuous=continuous)
        lap = Lap(
            number=number,
            frames=frames,
            lap_time=frames[-1].session_time - frames[0].session_time,
            valid=reason is None,
            invalid_reason=reason,
            lead_in=prev.frames if continuous and prev is not None else (),
        )
        self._prev_lap = lap
        self._frames = []
        self._lap_incident = False
        self._lap_pit = self._lap_off_track = False
        self._pct_min = self._pct_max = None
        return lap

    def _invalid_reason(
        self, frames: tuple[Frame, ...], *, first: bool, continuous: bool
    ) -> str | None:
        if first:
            return "first"
        if self._lap_pit:
            return "pit"
        if self._lap_off_track:
            return "off_track"
        if self._lap_incident:
            return "incident"
        assert self._pct_min is not None and self._pct_max is not None
        if self._pct_max - self._pct_min < MIN_LAP_COVERAGE:
            return "incomplete"
        if not continuous:
            return "lap_jump"
        return None
