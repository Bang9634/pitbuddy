"""분석 계층: 랩·코너 분할, 레퍼런스 비교, 코칭 선택. 오디오·파일·시간 대기를 모른다."""

from pitbuddy.analysis.laps import Lap, LapSplitter, window_is_clean

__all__ = ["Lap", "LapSplitter", "window_is_clean"]
