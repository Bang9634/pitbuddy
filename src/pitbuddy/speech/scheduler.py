"""발화 스케줄러: 직선 구간에서, 다음 코너 전에 끝낼 수 있는 대사만 고른다.

위치는 진행도 = 랩 + LapDistPct로 이어 본다(2랩 0.95 = 2.95, 2랩 pct 1.0 = 2랩 끝 = 3.0).
원형 위치(구간 안인지 등)를 볼 때만 pct를 0..1로 접는다.

말할 구간(window) = zone에서 코너 구간을 뺀 나머지 중 길이가 0보다 긴 조각. 코너 안에 든
zone이나 zone의 코너 부분은 말할 구간이 아니다. 구간은 매 랩 다시 나오므로, 진입 앞의 구간을
셀 때는 구간 객체가 아니라 앞으로 나올 발생(occurrence)을 센다.

코너 메시지(corner_start_pct + target_lap)는 target_lap에서 그 코너에 들어가는 순간
(진행도 target_lap + corner_start_pct)을 대상으로 한다. 시작이 0.0 근처인 코너라면 접근
직선은 직전 랩 끝에 있다.

규칙
- busy면 None. 말할 구간 안이 아니면 None.
- 허용 시간 = 0.8 × 남은 거리(m) / max(속도, 10 m/s) − 0.3초. 남은 거리는 지금 구간의 끝
  (zone 끝 또는 코너 시작)까지. 코너 메시지는 대상 진입까지로도 제한한다.
- 버림: session_time > expires_at, 대상 진입이 지남, 조립할 수 없음(경고 로그).
- 대상 진입이 1랩 미만 앞인데 그 전에 말할 구간이 더 없으면(준비가 늦음) 다음 랩의 같은
  코너 진입으로 한 번 옮긴다. 옮긴 뒤 또 늦으면 버린다(debug 로그).
- 코너 메시지는 대상 진입이 1랩 미만 앞이고, 지금 위치와 진입 사이에서 시작하는 구간 발생이
  1개 이하(= 지금 구간이 진입 앞의 마지막 또는 그 직전)일 때만. target_lap만 있으면 그
  랩에서만, 둘 다 없으면 어느 구간에서나.
- 후보는 우선순위 → 생성 시각 → 넣은 순. full이 들어가면 full, 아니면 short. 둘 다 안 되면
  그 메시지는 남겨 두고 다음 후보를 본다. 단, 말할 자격이 있는 URGENT가 기다리는 동안에는
  그보다 낮은 우선순위는 말하지 않는다.
- COACHING은 재생하는 랩(tick 시점의 frame.lap)마다 max_coaching_per_lap개까지만 말한다.
  상한에 닿으면 기다리고(지남·만료 규칙대로 나중에 버려질 수 있음), 다른 우선순위는 세지 않는다.
"""

import logging
from dataclasses import dataclass, field
from typing import Literal

from pitbuddy.geometry import CornerSpan, SpeakZone
from pitbuddy.messages import Message, Priority
from pitbuddy.speech.templates import Piece, Templates
from pitbuddy.speech.voicepack import VoicePack
from pitbuddy.telemetry.frame import Frame

MIN_SPEED_MPS = 10.0  # 허용 시간 계산의 속도 하한(정지·저속에서 시간이 무한히 늘지 않게)
TIME_FACTOR = 0.8  # 가속 여유
LATENCY_S = 0.3  # 출력 지연 여유
_EPS = 1e-9

log = logging.getLogger(__name__)

Variant = Literal["full", "short"]
type _Option = tuple[list[Piece], float]


@dataclass(frozen=True)
class Utterance:
    message: Message
    pieces: list[Piece]
    variant: Variant
    duration: float


@dataclass(frozen=True, slots=True)
class _Window:
    """말할 구간: start(0..1)에서 진행 방향으로 length(랩, 0 < length ≤ 1)만큼."""

    start: float
    length: float


@dataclass
class _Entry:
    message: Message
    seq: int
    target_lap: int | None  # 한 번 옮기면 message.target_lap + 1
    retargeted: bool = False
    missing_known: bool = True  # 조립 실패가 모두 이미 경고한 빠진 조각 때문인지
    # 처음 볼 때 한 번 렌더·측정한다. None = 그 변형은 조립할 수 없음.
    options: dict[Variant, _Option | None] = field(
        default_factory=lambda: dict[Variant, _Option | None]()
    )


def _span_length(start: float, end: float) -> float:
    """[start, end) 원형 구간의 길이(랩). end − start ≥ 1이면 한 바퀴 전체."""
    if end - start >= 1.0:
        return 1.0
    return (end - start) % 1.0


def _windows(zones: list[SpeakZone], corners: list[CornerSpan]) -> list[_Window]:
    """zone에서 코너 구간을 뺀, 길이가 있는 조각들."""
    out: list[_Window] = []
    for zone in zones:
        start = zone.start_pct % 1.0
        segments = [(start, start + _span_length(zone.start_pct, zone.end_pct))]
        for corner in corners:
            c_len = _span_length(corner.start_pct, corner.end_pct)
            if c_len <= 0:
                continue
            c_start = corner.start_pct % 1.0
            for k in (-1, 0, 1, 2):  # 펼친 좌표 [start, start + 1]에 걸칠 수 있는 코너 발생
                lo, hi = c_start + k, c_start + k + c_len
                cut: list[tuple[float, float]] = []
                for a, b in segments:
                    if hi <= a or b <= lo:
                        cut.append((a, b))
                        continue
                    if a < lo:
                        cut.append((a, lo))
                    if hi < b:
                        cut.append((hi, b))
                segments = cut
        out += [_Window(a % 1.0, b - a) for a, b in segments if b - a > _EPS]
    return _union(out)


def _union(windows: list[_Window]) -> list[_Window]:
    """겹치거나 맞닿은 구간을 합친다(출발선을 넘어 이어지는 것 포함).

    같은 직선을 여러 zone으로 적어도 접근 구간 하나로 센다. 출발선을 넘는 구간은 [a, 1)과
    [0, b−1)로 나눠 직선 위에서 합친 뒤, 0과 1에 닿은 조각을 다시 잇는다.
    """
    linear: list[tuple[float, float]] = []
    for w in windows:
        if w.length >= 1.0 - _EPS:
            return [_Window(0.0, 1.0)]
        a, b = w.start, w.start + w.length
        if b > 1.0:
            linear += [(a, 1.0), (0.0, b - 1.0)]
        else:
            linear.append((a, b))
    if not linear:
        return []
    linear.sort()
    merged: list[list[float]] = [list(linear[0])]
    for a, b in linear[1:]:
        if a <= merged[-1][1] + _EPS:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if len(merged) == 1 and merged[0][0] <= _EPS and merged[0][1] >= 1.0 - _EPS:
        return [_Window(0.0, 1.0)]
    if len(merged) > 1 and merged[0][0] <= _EPS and merged[-1][1] >= 1.0 - _EPS:
        first = merged.pop(0)
        merged[-1][1] = 1.0 + first[1]
    return [_Window(a % 1.0, b - a) for a, b in merged]


class Scheduler:
    def __init__(
        self,
        zones: list[SpeakZone],
        corners: list[CornerSpan],
        templates: Templates,
        pack: VoicePack,
        track_length_m: float,
        max_coaching_per_lap: int = 2,
    ) -> None:
        self.zones = list(zones)
        self.corners = list(corners)
        self.templates = templates
        self.pack = pack
        self.track_length_m = track_length_m
        self._windows = _windows(self.zones, self.corners)
        self.max_coaching_per_lap = max_coaching_per_lap
        self._queue: list[_Entry] = []
        self._seq = 0
        self._coaching_lap: int | None = None  # 코칭을 센 재생 랩
        self._coaching_count = 0

    @property
    def queued(self) -> list[Message]:
        """아직 말하지 않은 메시지(말할 순서대로)."""
        return [e.message for e in self._queue]

    def submit(self, msgs: list[Message]) -> None:
        for m in msgs:
            self._queue.append(_Entry(m, self._seq, m.target_lap))
            self._seq += 1
        self._queue.sort(key=lambda e: (e.message.priority, e.message.created_at, e.seq))

    def tick(self, frame: Frame, busy: bool) -> Utterance | None:
        """지금 말할 것 하나 또는 None."""
        progress = frame.lap + frame.lap_dist_pct
        pct = frame.lap_dist_pct % 1.0  # 원형 위치. pct 1.0은 다음 랩 0.0과 같은 자리
        self._queue = [e for e in self._queue if self._keep(e, frame, progress, pct)]
        if busy:
            return None
        room = self._room(pct)
        if room is None:
            return None
        if self._coaching_lap != frame.lap:
            self._coaching_lap, self._coaching_count = frame.lap, 0
        coaching_full = self._coaching_count >= self.max_coaching_per_lap
        urgent_waiting = False
        for entry in list(self._queue):
            msg = entry.message
            if urgent_waiting and msg.priority > Priority.URGENT:
                break  # 정렬되어 있으므로 뒤는 모두 더 낮은 우선순위
            if coaching_full and msg.priority == Priority.COACHING:
                continue
            to_entry = self._laps_to_entry(entry, progress)
            if not self._eligible(entry, frame, pct, to_entry):
                continue
            options = self._options(entry)
            if options is None:
                self._queue.remove(entry)
                continue
            laps = room if to_entry is None else min(room, to_entry)
            allowed = (
                TIME_FACTOR * laps * self.track_length_m / max(frame.speed, MIN_SPEED_MPS)
                - LATENCY_S
            )
            for variant in ("full", "short"):
                option = options.get(variant)
                if option is not None and option[1] <= allowed:
                    self._queue.remove(entry)
                    if msg.priority == Priority.COACHING:
                        self._coaching_count += 1
                    return Utterance(msg, option[0], variant, option[1])
            if msg.priority == Priority.URGENT:
                urgent_waiting = True
        return None

    # 위치 계산

    def _room(self, pct: float) -> float | None:
        """지금 있는 말할 구간의 끝까지 남은 거리(랩). 구간 밖이면 None.

        pct는 0..1로 접은 위치. 반개구간 [start, start + length)로 판정한다.
        """
        best: float | None = None
        for w in self._windows:
            if w.length >= 1.0 - _EPS:
                return 1.0  # 코너 없이 한 바퀴 전체가 구간이면 어디서나 한 바퀴가 남는다
            offset = pct - w.start if pct >= w.start else pct - w.start + 1.0
            if offset < w.length:
                left = w.length - offset
                best = left if best is None else max(best, left)
        return best

    def _windows_starting_within(self, pct: float, ahead: float) -> int:
        """위치 pct 뒤 ahead(랩, < 1) 안에서 시작하는 구간 발생 수."""
        return sum(1 for w in self._windows if _EPS < (w.start - pct) % 1.0 < ahead)

    @staticmethod
    def _laps_to_entry(entry: _Entry, progress: float) -> float | None:
        """대상 진입까지 남은 진행도(랩). 0 이하면 지났다. 코너 메시지가 아니면 None."""
        corner = entry.message.corner_start_pct
        if corner is None:
            return None
        if entry.target_lap is None:  # 대상 랩이 없으면 다음에 지나는 그 코너 시작
            return (corner - progress) % 1.0 or 1.0
        return entry.target_lap + corner % 1.0 - progress

    # 버림과 자격

    def _keep(self, entry: _Entry, frame: Frame, progress: float, pct: float) -> bool:
        msg = entry.message
        if frame.session_time > msg.expires_at:
            log.debug("만료되어 버림: %s", msg.template_id)
            return False
        to_entry = self._laps_to_entry(entry, progress)
        if to_entry is None:
            if entry.target_lap is not None and frame.lap > entry.target_lap:
                log.debug("대상 랩이 지나 버림: %s", msg.template_id)
                return False
            return True
        if to_entry <= 0:
            log.debug("대상 코너 진입이 지나 버림: %s", msg.template_id)
            return False
        if entry.target_lap is not None and to_entry < 1 and self._too_close(pct, to_entry):
            if entry.retargeted:
                log.debug("대상 코너 진입 앞에 말할 구간이 없어 버림: %s", msg.template_id)
                return False
            entry.target_lap += 1
            entry.retargeted = True
            log.debug("말할 구간이 없어 다음 랩 진입으로 옮김: %s", msg.template_id)
        return True

    def _too_close(self, pct: float, to_entry: float) -> bool:
        """지금 말할 구간 밖이고, 진입 전까지 시작하는 구간도 없다."""
        return self._room(pct) is None and self._windows_starting_within(pct, to_entry) == 0

    def _eligible(self, entry: _Entry, frame: Frame, pct: float, to_entry: float | None) -> bool:
        if to_entry is None:
            return entry.target_lap is None or frame.lap == entry.target_lap
        if not 0 < to_entry < 1:
            return False
        # 지금 위치와 진입 사이에서 시작하는 구간 발생이 1개 이하 = 마지막 또는 그 직전 구간
        return self._windows_starting_within(pct, to_entry) <= 1

    def _options(self, entry: _Entry) -> dict[Variant, _Option | None] | None:
        """full·short 렌더와 길이. 둘 다 조립할 수 없으면 None(경고 로그)."""
        if not entry.options:
            msg = entry.message
            for variant in ("full", "short"):
                try:
                    pieces = self.templates.render(msg, variant)
                except (KeyError, ValueError) as e:
                    log.warning("대사를 만들 수 없음: %s %s (%s)", msg.template_id, variant, e)
                    entry.options[variant] = None
                    entry.missing_known = False
                    continue
                known = self.pack.reported_missing(pieces)  # duration 전에: 이번에 처음 알리는지
                duration = self.pack.duration(pieces)
                entry.options[variant] = None if duration is None else (pieces, duration)
                if duration is not None or not known:
                    entry.missing_known = False
        if all(v is None for v in entry.options.values()):
            if entry.missing_known:  # 빠진 조각은 이미 경고했다(팩을 불러올 때 등)
                log.debug("조립할 수 없어 버림: %s", entry.message.template_id)
            else:
                log.warning("조립할 수 없어 버림: %s", entry.message.template_id)
            return None
        return entry.options
