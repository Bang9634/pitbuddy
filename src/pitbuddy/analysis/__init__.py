"""분석 계층: 랩·코너 분할, 레퍼런스 비교, 코칭 선택. 오디오·파일·시간 대기를 모른다."""

from pitbuddy.analysis.coach import MAX_BRAKE_ADVICE_M, Coach
from pitbuddy.analysis.compare import (
    CornerDelta,
    CornerMetrics,
    compare_laps,
    compare_occurrence,
    measure_corner,
    occurrence_samples,
)
from pitbuddy.analysis.corners import derive_speak_zones, segment_corners
from pitbuddy.analysis.laps import Lap, LapSplitter, window_is_clean

__all__ = [
    "MAX_BRAKE_ADVICE_M",
    "Coach",
    "CornerDelta",
    "CornerMetrics",
    "compare_laps",
    "compare_occurrence",
    "measure_corner",
    "occurrence_samples",
    "Lap",
    "LapSplitter",
    "derive_speak_zones",
    "segment_corners",
    "window_is_clean",
]
