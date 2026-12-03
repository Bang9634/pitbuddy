"""랩 카운터와 트랙 위치의 어긋남 보정.

iRacing의 Lap 카운터는 LapDistPct가 1→0으로 감싸는 프레임과 몇 프레임 어긋나 바뀔 수 있다.
분석과 발화는 "lap + lap_dist_pct"를 진행도로 쓰므로, 그 순간 진행도가 한 바퀴 튄다.
LapAligner는 카운터가 감싸기 근처에서만 앞서거나 늦게 바뀐 경우 frame.lap을 고쳐,
랩 번호가 정확히 감싸기 프레임에서 바뀌게 한다. 리셋·견인 같은 진짜 점프는 그대로 둔다.
"""

from dataclasses import replace

from pitbuddy.telemetry.frame import Frame

_NEAR_LINE = 0.1  # 출발선에서 이 거리(랩) 안에서만 어긋남으로 본다
_WRAP = 0.5  # 연속 프레임의 위치가 이만큼 줄면 출발선을 지난 것으로 본다


class LapAligner:
    """프레임을 차례로 받아 frame.lap을 위치 감싸기에 맞춘다(스트림 하나 = 세션 하나)."""

    def __init__(self, max_skew_frames: int = 30) -> None:
        self._max_skew = max_skew_frames
        self._lap: int | None = None  # 마지막으로 내보낸 랩 번호
        self._pct: float | None = None
        self._skew = 0  # 카운터와 다르게 고쳐 낸 연속 프레임 수

    def align(self, frame: Frame) -> Frame:
        raw, pct = frame.lap, frame.lap_dist_pct
        if self._lap is None or self._pct is None or pct != pct:  # 첫 프레임, NaN 위치
            return self._emit(frame, raw)
        wrapped = self._pct - pct > _WRAP
        expected = self._lap + 1 if wrapped else self._lap
        out = raw
        if self._skew < self._max_skew:
            early = raw == expected + 1 and not wrapped and pct > 1.0 - _NEAR_LINE
            behind = raw == expected - 1
            late = behind and (wrapped or (pct < _NEAR_LINE and self._skew > 0))
            if early or late:
                out = expected
        return self._emit(frame, out)

    def _emit(self, frame: Frame, lap: int) -> Frame:
        self._skew = self._skew + 1 if lap != frame.lap else 0
        self._lap = lap
        if frame.lap_dist_pct == frame.lap_dist_pct:
            self._pct = frame.lap_dist_pct
        return frame if lap == frame.lap else replace(frame, lap=lap)
