"""엔진: 텔레메트리 소스 → 분석(Coach) → 발화 스케줄러 → 플레이어.

같은 엔진이 녹화 재생(replay)과 실시간(run)을 처리한다. 흐름(순서 고정, docs/plans Task 10):
1. session을 읽고 트랙 파일을 찾는다. 음성 팩의 모든 조각을 미리 읽는다. 조각이 하나도 없으면
   시작 오류(EngineStartError) — 정상적인 무음 세션과 구분한다.
2. 모든 프레임은 LapAligner(track_length_m=session.track_length_m)를 먼저 거친다.
3. 트랙 파일이 없으면 SeedPicker(자기 LapSplitter)로 출발선을 정상적으로 지나 끝난 첫 유효 랩을
   찾고, 그 랩에서 코너·말할 구간을 정한다. 그 splitter와 첫 유효 랩을 그대로 Coach에 넘기고(seed),
   이미 splitter에 넣은 프레임은 다시 넣지 않는다.
4. 프레임마다: 재생 중에 코너에 들어갔으면 분석보다 먼저 멈춘다(forced_stop). 그다음
   Coach.feed → Scheduler.submit → Scheduler.tick(busy = 재생 중 또는 코너 안 또는 위치 모름).
   Utterance가 나오면 조립 → Player.play → Coach.mark_spoken.
5. 소스가 끝나면 Coach.finish, Player.close. 재생 기록(records)과 Coach는 결과로 남기고 나머지
   세션 상태(스케줄러 대기열 등)는 버린다.
"""

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pitbuddy.analysis import compare
from pitbuddy.analysis import corners as corners_module
from pitbuddy.analysis.coach import Coach, SeedPicker
from pitbuddy.analysis.corners import derive_speak_zones, segment_corners
from pitbuddy.analysis.laps import Lap, LapSplitter
from pitbuddy.geometry import CornerSpan, SpeakZone, pct_in_span
from pitbuddy.messages import Message, Priority
from pitbuddy.speech.player import Player
from pitbuddy.speech.scheduler import Scheduler, Utterance
from pitbuddy.speech.templates import Templates
from pitbuddy.speech.voicepack import VoicePack
from pitbuddy.telemetry.align import LapAligner
from pitbuddy.telemetry.frame import Frame
from pitbuddy.telemetry.source import TelemetrySource
from pitbuddy.track import find_track_file

log = logging.getLogger(__name__)


class EngineStartError(Exception):
    """세션을 시작할 수 없음(음성 팩 없음, 이 세션의 트랙 파일이 잘못됨 등)."""


@dataclass(frozen=True)
class SpokenRecord:
    """실제로 재생한 발화 하나. 엔진이 정렬된 프레임으로 만든다(플레이어는 위치를 모른다)."""

    template_id: str
    params: Mapping[str, int | float]
    priority: Priority
    evaluated_lap: int | None  # 이 조언을 고른 평가 랩(Coach.evaluations에서 찾음)
    target_lap: int | None  # Message.target_lap(스케줄러의 재지정 반영 전)
    start_time: float  # session_time
    end_time: float  # session_time. 강제 중단이면 중단 시각
    start_progress: float  # 펼친 진행도(lap + pct)
    end_progress: float  # 자연 종료는 인접 프레임 사이 보간, 강제 중단은 중단한 프레임의 위치
    start_lap: int  # 재생이 시작된 랩
    forced_stop: bool


@dataclass
class _Open:
    """재생 중인 발화."""

    utt: Utterance
    evaluated_lap: int | None
    start_time: float
    start_progress: float
    start_lap: int


class Engine:
    def __init__(
        self,
        source: TelemetrySource,
        *,
        lang: str,
        pack_dirs: list[Path],
        track_dirs: list[Path],
        player: Player,
        max_per_lap: int = 2,
        pace: bool = False,
    ) -> None:
        """pace=True면 프레임을 session_time에 맞춰 처리한다(time.monotonic 절대 마감)."""
        self._source = source
        self._lang = lang
        self._pack_dirs = list(pack_dirs)
        self._track_dirs = list(track_dirs)
        self._player = player
        self._max_per_lap = max_per_lap
        self._pace = pace
        self._coach: Coach | None = None
        self._records: list[SpokenRecord] = []
        # 세션 상태(run 안에서만 쓴다)
        self._templates: Templates | None = None
        self._pack: VoicePack | None = None
        self._scheduler: Scheduler | None = None
        self._corners: list[CornerSpan] = []
        self._picker: SeedPicker | None = None
        self._open: _Open | None = None
        self._last: tuple[float, float] | None = None  # 위치가 유효한 직전 프레임 (시각, 진행도)
        self._length = 0.0

    @property
    def coach(self) -> Coach | None:
        return self._coach

    @property
    def records(self) -> list[SpokenRecord]:
        """재생 시작 때 열고, 끝·중단 프레임에서 닫은 발화 기록."""
        return list(self._records)

    # 실행

    def run(self) -> None:
        """소스 하나(세션 하나)를 끝까지 처리한다. 다시 부르면 이전 결과를 버리고 새로 시작한다."""
        self._reset()
        self._prepare()
        aligner = LapAligner(track_length_m=self._length)
        deadline: tuple[float, float] | None = None  # (monotonic 기준, session_time 기준)
        last_time: float | None = None
        try:
            for raw in self._source.frames():
                if self._pace:
                    if deadline is None:
                        deadline = (time.monotonic(), raw.session_time)
                    due = deadline[0] + (raw.session_time - deadline[1])
                    wait = due - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                frame = aligner.align(raw)
                last_time = frame.session_time
                self._step(frame)
        finally:
            self._finish(last_time)

    def _reset(self) -> None:
        self._coach = None
        self._records = []
        self._templates = None
        self._pack = None
        self._scheduler = None
        self._corners = []
        self._picker = None
        self._open = None
        self._last = None
        self._length = 0.0

    def _prepare(self) -> None:
        session = self._source.session
        self._length = session.track_length_m
        if self._lang not in ("ko", "en"):
            raise EngineStartError(f"{self._lang}: 지원하는 언어는 ko, en")
        lang: Literal["ko", "en"] = "ko" if self._lang == "ko" else "en"
        try:
            track = find_track_file(session, self._track_dirs)
        except ValueError as e:
            raise EngineStartError(f"트랙 파일 오류: {e}") from e
        self._templates = Templates.load(lang)
        self._pack = self._load_pack(self._templates, lang)
        if track is not None:
            self._start_coaching(track.corners, track.speak_zones, seed=None, splitter=None)
        else:
            self._picker = SeedPicker(self._length)

    def _load_pack(self, templates: Templates, lang: str) -> VoicePack:
        pack = VoicePack(self._pack_dirs)
        pieces = templates.all_pieces()
        missing = pack.preload(pieces)
        if len(missing) == len(pieces):
            shown = ", ".join(str(d) for d in self._pack_dirs) or "(없음)"
            raise EngineStartError(
                f"음성 팩이 없음: {shown} 에 {lang} 음성 조각(WAV)이 하나도 없습니다. "
                f"`pitbuddy voices build --lang {lang} --out <폴더>`로 만든 뒤 지정하세요."
            )
        return pack

    def _start_coaching(
        self,
        corners: list[CornerSpan],
        zones: list[SpeakZone],
        *,
        seed: Lap | None,
        splitter: LapSplitter | None,
    ) -> None:
        assert self._pack is not None and self._templates is not None
        self._corners = list(corners)
        self._coach = Coach(
            self._corners, self._length, self._max_per_lap, seed=seed, splitter=splitter
        )
        self._scheduler = Scheduler(
            list(zones),
            self._corners,
            self._templates,
            self._pack,
            self._length,
            self._max_per_lap,
        )
        self._picker = None

    def _seed(self, frame: Frame) -> None:
        """트랙 파일이 없을 때: 첫 유효 랩을 찾으면 그 랩으로 코너·구간을 정하고 Coach에 넘긴다."""
        picker = self._picker
        assert picker is not None
        lap = picker.feed(frame)  # 출발선을 정상적으로 지나 끝난 유효 랩만(리셋·견인 제외)
        if lap is None:
            return
        corners = segment_corners(lap, self._length)
        if not corners:
            log.warning("랩 %d에서 코너를 찾지 못함: 코칭하지 않음", lap.number)
        zones = derive_speak_zones(lap, corners, self._length)
        # 인계: 여기까지의 프레임은 이미 splitter에 들어갔으므로 다음 프레임부터 Coach에 넣는다.
        self._start_coaching(corners, zones, seed=lap, splitter=picker.splitter)

    def _step(self, frame: Frame) -> None:
        t = frame.session_time
        pct = frame.lap_dist_pct
        known = math.isfinite(pct)
        progress = frame.lap + pct if known else None
        in_corner = known and any(pct_in_span(pct, c.start_pct, c.end_pct) for c in self._corners)

        # 재생 상태는 틱마다 한 번만 읽고 이 틱 안에서는 그 값을 쓴다(읽는 사이에 장치가 끝나도
        # 기록을 닫지 않은 채 새 재생을 시작하지 않게).
        playing = self._player.busy(t)
        # 1. 재생 상태: 끝났으면 닫고, 코너에 들어갔으면 분석보다 먼저 멈춘다(마지막 안전장치).
        if self._open is not None:
            if not playing:
                self._close_natural(t, progress)
            elif in_corner and progress is not None:
                self._player.stop(t)
                self._close(t, progress, forced=True)
                playing = False
        if progress is not None:
            self._last = (t, progress)

        if self._picker is not None:
            self._seed(frame)
            return
        coach, scheduler = self._coach, self._scheduler
        if coach is None or scheduler is None:
            return

        # 2. 분석 → 대기열
        scheduler.submit(coach.feed(frame))

        # 3. 모든 프레임에서 tick(큐 갱신·폐기·재지정). 재생 시작만 막는다.
        utt = scheduler.tick(frame, playing or in_corner or not known)
        if utt is None or progress is None:
            return
        assert self._pack is not None
        audio = self._pack.assemble(utt.pieces)
        if audio is None:
            return  # 조각을 미리 검사했으므로 일어나지 않아야 한다(경고 로그는 VoicePack이 남김)
        if self._open is not None:  # 위에서 닫혔어야 한다: 기록을 잃지 않게 닫고 시작한다
            self._close_natural(t, progress)
        self._player.play(audio, utt, t)
        coach.mark_spoken(utt.message)
        self._open = _Open(utt, self._evaluated_lap(coach, utt.message), t, progress, frame.lap)

    @staticmethod
    def _evaluated_lap(coach: Coach, message: Message) -> int | None:
        for evaluation in reversed(coach.evaluations):
            if any(m is message for m in evaluation.messages):
                return evaluation.lap.number
        return None

    def _close_natural(self, t: float, progress: float | None) -> None:
        """재생이 저절로 끝났다. 끝 시각의 진행도를 직전 프레임과 이 프레임 사이에서 보간한다."""
        current = self._open
        assert current is not None
        end = min(current.start_time + current.utt.duration, t)
        last = self._last
        if progress is None or last is None:
            end_progress = last[1] if last is not None else current.start_progress
        elif t <= last[0] or end <= last[0]:
            end_progress = progress if end >= t else last[1]
        else:
            end_progress = last[1] + (progress - last[1]) * (end - last[0]) / (t - last[0])
        self._close(end, end_progress, forced=False)

    def _close(self, end_time: float, end_progress: float, *, forced: bool) -> None:
        current = self._open
        assert current is not None
        msg = current.utt.message
        self._records.append(
            SpokenRecord(
                template_id=msg.template_id,
                params=dict(msg.params),
                priority=msg.priority,
                evaluated_lap=current.evaluated_lap,
                target_lap=msg.target_lap,
                start_time=current.start_time,
                end_time=end_time,
                start_progress=current.start_progress,
                end_progress=end_progress,
                start_lap=current.start_lap,
                forced_stop=forced,
            )
        )
        self._open = None

    def _finish(self, last_time: float | None) -> None:
        """소스가 끝났다: 남은 평가를 정리하고 재생을 멈춘다. 세션 상태를 버린다."""
        if self._coach is not None:
            self._coach.finish()  # 평가 기록을 마무리한다(낼 곳이 없으므로 메시지는 버림)
        if last_time is not None and self._open is not None:
            if self._player.busy(last_time):
                # 소스가 재생 도중 끝남: 마지막 프레임에서 끊긴 것으로 기록(코너 중단이 아님)
                last = self._last
                end_progress = last[1] if last is not None else self._open.start_progress
                self._close(last_time, end_progress, forced=False)
            else:
                self._close_natural(last_time, None)
        self._player.close(last_time if last_time is not None else 0.0)
        compare.clear_cache()
        corners_module.clear_cache()
        self._open = None
        self._scheduler = None
        self._picker = None
        self._pack = None
        self._templates = None
        self._last = None
