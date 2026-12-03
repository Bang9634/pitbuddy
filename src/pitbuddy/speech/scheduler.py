"""발화 스케줄러: 직선 구간(zone)에서, 다음 코너 전에 끝낼 수 있는 대사만 고른다.

위치는 "랩 + LapDistPct"로 이어 본다(2랩 0.95 = 2.95). 코너 메시지(corner_start_pct + target_lap)는
`target_lap`의 그 코너 진입(= target_lap + corner_start_pct)을 대상으로 한다. 시작이 0.0 근처인
코너라면 접근 직선은 직전 랩 끝에 있다.

규칙
- busy면 None. 어떤 zone 안도 아니면 None.
- 허용 시간 = 0.8 × 남은 거리(m) / max(속도, 10 m/s) − 0.3초.
  남은 거리는 zone 끝과 다음 코너 시작 중 가까운 곳까지.
- 버림: session_time > expires_at, 대상 진입이 지남, 대상 진입 앞에 말할 zone이 더 없음
  (준비가 늦음), 조립할 수 없음(문장 렌더 실패 또는 음성 조각 없음).
- 코너 메시지는 대상 진입이 1랩 미만 앞이고, 현재 zone이 그 진입 앞의 마지막 또는
  그 직전 zone일 때만. target_lap만 있으면 그 랩에서만, 둘 다 없으면 어느 zone에서나.
- 후보는 우선순위 → 생성 시각 → 넣은 순. full이 들어가면 full, 아니면 short,
  둘 다 안 되면 다음 후보를 본다(대기열 유지).
"""

import logging
from dataclasses import dataclass, field
from typing import Literal

from pitbuddy.geometry import CornerSpan, SpeakZone, pct_distance, pct_in_span
from pitbuddy.messages import Message
from pitbuddy.speech.templates import Piece, Templates
from pitbuddy.speech.voicepack import VoicePack
from pitbuddy.telemetry.frame import Frame

MIN_SPEED_MPS = 10.0  # 허용 시간 계산의 속도 하한(정지·저속에서 시간이 무한히 늘지 않게)
TIME_FACTOR = 0.8  # 가속 여유
LATENCY_S = 0.3  # 출력 지연 여유

log = logging.getLogger(__name__)

Variant = Literal["full", "short"]


@dataclass(frozen=True)
class Utterance:
    message: Message
    pieces: list[Piece]
    variant: Variant
    duration: float


@dataclass
class _Entry:
    message: Message
    seq: int
    # 처음 볼 때 한 번 렌더·측정한다. None = 그 변형은 조립할 수 없음.
    options: dict[Variant, tuple[list[Piece], float] | None] = field(
        default_factory=lambda: dict[Variant, tuple[list[Piece], float] | None]()
    )


class Scheduler:
    def __init__(
        self,
        zones: list[SpeakZone],
        corners: list[CornerSpan],
        templates: Templates,
        pack: VoicePack,
        track_length_m: float,
    ) -> None:
        self.zones = list(zones)
        self.corners = list(corners)
        self.templates = templates
        self.pack = pack
        self.track_length_m = track_length_m
        self._queue: list[_Entry] = []
        self._seq = 0

    @property
    def queued(self) -> list[Message]:
        """아직 말하지 않은 메시지(말할 순서대로)."""
        return [e.message for e in self._queue]

    def submit(self, msgs: list[Message]) -> None:
        for m in msgs:
            self._queue.append(_Entry(m, self._seq))
            self._seq += 1
        self._queue.sort(key=lambda e: (e.message.priority, e.message.created_at, e.seq))

    def tick(self, frame: Frame, busy: bool) -> Utterance | None:
        """지금 말할 것 하나 또는 None."""
        pct = frame.lap_dist_pct % 1.0
        self._queue = [e for e in self._queue if self._keep(e.message, frame, pct)]
        if busy:
            return None
        zone = self._zone_at(pct)
        if zone is None:
            return None
        allowed = self._allowed_time(frame, pct, zone)
        for entry in list(self._queue):
            if not self._eligible(entry.message, frame, pct, zone):
                continue
            options = self._options(entry)
            if options is None:
                self._queue.remove(entry)
                continue
            for variant in ("full", "short"):
                option = options.get(variant)
                if option is not None and option[1] <= allowed:
                    self._queue.remove(entry)
                    return Utterance(entry.message, option[0], variant, option[1])
        return None

    # 위치 계산

    def _zone_at(self, pct: float) -> SpeakZone | None:
        return next((z for z in self.zones if pct_in_span(pct, z.start_pct, z.end_pct)), None)

    def _allowed_time(self, frame: Frame, pct: float, zone: SpeakZone) -> float:
        room = pct_distance(pct, zone.end_pct)
        for corner in self.corners:
            if pct_in_span(pct, corner.start_pct, corner.end_pct):
                room = 0.0  # zone이 코너와 겹치고 지금 코너 안에 있다
            else:
                room = min(room, pct_distance(pct, corner.start_pct))
        meters = room * self.track_length_m
        return TIME_FACTOR * meters / max(frame.speed, MIN_SPEED_MPS) - LATENCY_S

    def _zones_starting_before(
        self, pct: float, target_pct: float, exclude: SpeakZone | None
    ) -> int:
        """지금 위치와 target 사이(진행 방향)에서 시작하는 zone 수."""
        ahead = pct_distance(pct, target_pct)
        return sum(
            1 for z in self.zones if z is not exclude and 0 < pct_distance(pct, z.start_pct) < ahead
        )

    @staticmethod
    def _laps_to_entry(msg: Message, frame: Frame, pct: float) -> float | None:
        """대상 진입까지 남은 거리(랩). 0 이하면 지났다. 코너 메시지가 아니면 None."""
        if msg.corner_start_pct is None:
            return None
        if msg.target_lap is None:  # 대상 랩이 없으면 다음에 지나는 그 코너 시작
            return pct_distance(pct, msg.corner_start_pct) or 1.0
        return (msg.target_lap - frame.lap) + (msg.corner_start_pct % 1.0 - pct)

    # 버림과 자격

    def _keep(self, msg: Message, frame: Frame, pct: float) -> bool:
        if frame.session_time > msg.expires_at:
            log.debug("만료되어 버림: %s", msg.template_id)
            return False
        if msg.corner_start_pct is None:
            if msg.target_lap is not None and frame.lap > msg.target_lap:
                log.debug("대상 랩이 지나 버림: %s", msg.template_id)
                return False
            return True
        laps = self._laps_to_entry(msg, frame, pct)
        assert laps is not None
        if laps <= 0:
            log.debug("대상 코너 진입이 지나 버림: %s", msg.template_id)
            return False
        if laps < 1 and msg.target_lap is not None:
            here = self._zone_at(pct)
            if here is None and self._zones_starting_before(pct, msg.corner_start_pct, None) == 0:
                log.debug("대상 코너 진입 앞에 말할 zone이 없어 버림: %s", msg.template_id)
                return False
        return True

    def _eligible(self, msg: Message, frame: Frame, pct: float, zone: SpeakZone) -> bool:
        if msg.corner_start_pct is None:
            return msg.target_lap is None or frame.lap == msg.target_lap
        laps = self._laps_to_entry(msg, frame, pct)
        if laps is None or not 0 < laps < 1:
            return False
        # 현재 zone 다음에 진입 전까지 시작하는 zone이 하나 이하 = 마지막 또는 그 직전 zone
        return self._zones_starting_before(pct, msg.corner_start_pct, zone) <= 1

    def _options(self, entry: _Entry) -> dict[Variant, tuple[list[Piece], float] | None] | None:
        """full·short 렌더와 길이. 둘 다 조립할 수 없으면 None(경고 로그)."""
        if not entry.options:
            msg = entry.message
            for variant in ("full", "short"):
                try:
                    pieces = self.templates.render(msg, variant)
                except (KeyError, ValueError) as e:
                    log.warning("대사를 만들 수 없음: %s %s (%s)", msg.template_id, variant, e)
                    entry.options[variant] = None
                    continue
                duration = self.pack.duration(pieces)
                entry.options[variant] = None if duration is None else (pieces, duration)
        if all(v is None for v in entry.options.values()):
            log.warning("조립할 수 없어 버림: %s", entry.message.template_id)
            return None
        return entry.options
