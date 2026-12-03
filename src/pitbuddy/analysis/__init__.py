"""분석 계층: 랩·코너 분할, 레퍼런스 비교, 코칭 선택. 오디오·파일·시간 대기를 모른다."""

from pitbuddy.analysis.corners import derive_speak_zones, segment_corners
from pitbuddy.analysis.laps import Lap, LapSplitter, window_is_clean
from pitbuddy.analysis.track import TrackFile, find_track_file, load_track_file

__all__ = [
    "Lap",
    "LapSplitter",
    "TrackFile",
    "derive_speak_zones",
    "find_track_file",
    "load_track_file",
    "segment_corners",
    "window_is_clean",
]
