"""랩 카운터와 트랙 위치의 어긋남 보정.

iRacing의 Lap 카운터는 LapDistPct가 1→0으로 감싸는 프레임과 몇 프레임 어긋나 바뀔 수 있다.
분석과 발화는 "lap + lap_dist_pct"를 진행도로 쓰므로, 그 순간 진행도가 한 바퀴 튄다.
LapAligner는 카운터가 감싸기 근처에서만 앞서거나 늦게 바뀐 경우 frame.lap을 고쳐,
랩 번호가 정확히 감싸기 프레임에서 바뀌게 한다. 리셋·견인 같은 진짜 점프는 그대로 둔다.
"""

from dataclasses import replace

from pitbuddy.telemetry.frame import Frame

_NEAR_LINE = 0.1  # 출발선 양쪽 이 거리(랩) 안에서만 통과·어긋남으로 본다
_MAX_SPEED_MPS = 150.0  # 한 틱 이동이 이보다 빠르면 순간이동(견인·리셋)으로 본다
_MIN_STEP_M = 5.0


class LapAligner:
    """프레임을 차례로 받아 frame.lap을 위치 감싸기에 맞춘다(스트림 하나 = 세션 하나).

    출발선 통과 = 직전 위치가 1 − 0.1 이상이고 지금 위치가 0.1 미만. 견인처럼 멀리서 뛴 것은
    통과가 아니다. 트랙 길이를 주면 한 틱 이동 거리가 물리적으로 가능한지도 본다.
    위치가 NaN인 프레임은 카운터를 그대로 내고 기준 위치를 비운다. 기준을 새로 잡는 프레임이
    출발선 직전이면 카운터가 이미 다음 랩으로 바뀌었는지 알 수 없으므로, 그 뒤 max_skew_frames 안에
    오는 통과는 새로 세지 않고 카운터를 따른다(그보다 늦게 오는 통과는 평소대로 센다).
    """

    def __init__(self, max_skew_frames: int = 30, track_length_m: float | None = None) -> None:
        self._max_skew = max_skew_frames
        self._length = track_length_m if track_length_m and track_length_m > 0 else None
        self._t: float | None = None
        self._lap: int | None = None  # 마지막으로 내보낸 랩 번호
        self._pct: float | None = None  # 직전 유효 위치(None = 기준 없음)
        self._skew = 0  # 카운터와 다르게 고쳐 낸 연속 프레임 수
        self._early_accepted = False  # 출발선 전에 받아들인 증가(다음 통과에서 다시 세지 않음)
        self._ambiguous_left = 0  # 시작 모호함이 남은 프레임 수(0이면 없음)

    def align(self, frame: Frame) -> Frame:
        raw, pct = frame.lap, frame.lap_dist_pct
        if pct != pct or self._lap is None or self._pct is None:  # NaN, 첫 프레임, 기준 없음
            return self._emit(frame, raw, valid_pct=pct == pct)
        crossing = (
            self._pct >= 1.0 - _NEAR_LINE and pct < _NEAR_LINE and self._plausible(pct, frame)
        )
        if crossing and (self._early_accepted or self._ambiguous_left > 0):
            expected = self._lap
            self._early_accepted = False
            self._ambiguous_left = 0
        else:
            expected = self._lap + 1 if crossing else self._lap
            self._ambiguous_left = max(0, self._ambiguous_left - 1)
        if raw == expected:
            return self._emit(frame, raw)
        can_skew = self._skew < self._max_skew
        near_line = pct >= 1.0 - _NEAR_LINE and self._plausible(pct, frame)
        if raw == expected + 1 and not crossing and near_line:
            if can_skew:
                return self._emit(frame, expected)  # 카운터가 일찍 바뀜
            self._early_accepted = True  # 오래 이어지면 카운터를 믿되, 이번 통과는 이미 셌다
            return self._emit(frame, raw)
        if raw == expected - 1 and can_skew and (crossing or (pct < _NEAR_LINE and self._skew)):
            return self._emit(frame, expected)  # 카운터가 늦게 바뀜
        self._early_accepted = False
        return self._emit(frame, raw)  # 리셋·점프·견인: 그대로

    def _plausible(self, pct: float, frame: Frame) -> bool:
        """직전 위치에서 지금 위치까지 앞으로 간 거리가 한 틱에 가능한가(트랙 길이를 알 때만)."""
        if self._length is None or self._pct is None or self._t is None:
            return True
        dt = frame.session_time - self._t
        travel = ((pct - self._pct) % 1.0) * self._length
        return travel <= max(_MAX_SPEED_MPS * max(dt, 0.0), _MIN_STEP_M)

    def _emit(self, frame: Frame, lap: int, *, valid_pct: bool = True) -> Frame:
        self._skew = self._skew + 1 if lap != frame.lap else 0
        rebaseline = self._pct is None and valid_pct
        self._lap = lap
        self._pct = frame.lap_dist_pct if valid_pct else None
        self._t = frame.session_time if valid_pct else None
        if not valid_pct:
            self._early_accepted = False
            self._ambiguous_left = 0
        elif rebaseline:
            # 출발선 직전에서 기준을 잡으면 카운터가 이미 바뀌었는지 모른다.
            # 그래서 곧 오는 통과는 새로 세지 않고 카운터를 따른다.
            near = frame.lap_dist_pct >= 1.0 - _NEAR_LINE
            self._ambiguous_left = self._max_skew if near else 0
        return frame if lap == frame.lap else replace(frame, lap=lap)
