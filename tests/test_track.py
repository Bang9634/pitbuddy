from pathlib import Path

import pytest

from pitbuddy.geometry import CornerSpan, SpeakZone
from pitbuddy.track import TrackFile, find_track_file, load_track_file
from tests.synthetic import synthetic_session

TRACK_YAML = """\
track_id: 999999
config: ""
name: Synthetic
corners:
  - {number: 1, start_pct: 0.20, end_pct: 0.30}
speak_zones:
  - {start_pct: 0.92, end_pct: 0.15}
"""

EXPECTED = TrackFile(
    track_id=999999,
    config="",
    name="Synthetic",
    corners=[CornerSpan(1, 0.20, 0.30)],
    speak_zones=[SpeakZone(0.92, 0.15)],
)


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_load_track_file(tmp_path: Path) -> None:
    assert load_track_file(write(tmp_path / "t.yaml", TRACK_YAML)) == EXPECTED


def test_find_track_file_by_id(tmp_path: Path) -> None:
    write(tmp_path / "synthetic.yaml", TRACK_YAML)
    assert find_track_file(synthetic_session(), [tmp_path]) == EXPECTED
    other = synthetic_session()
    from dataclasses import replace

    assert find_track_file(replace(other, track_id=1), [tmp_path]) is None
    assert find_track_file(replace(other, track_config="Oval"), [tmp_path]) is None


def test_find_track_file_missing_dir(tmp_path: Path) -> None:
    assert find_track_file(synthetic_session(), [tmp_path / "nope"]) is None


def test_find_track_file_first_dir_wins(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    write(a / "t.yaml", TRACK_YAML.replace("name: Synthetic", "name: First"))
    write(b / "t.yaml", TRACK_YAML)
    found = find_track_file(synthetic_session(), [a, b])
    assert found is not None and found.name == "First"


def test_find_track_file_ignores_other_tracks_broken_files(tmp_path: Path) -> None:
    write(tmp_path / "a_no_id.yaml", "name: notes\ncorners: [unclosed\n")
    write(tmp_path / "b_other.yaml", TRACK_YAML.replace("999999", "5").replace("0.30", "0.10"))
    write(tmp_path / "c_list.yaml", "- 1\n- 2\n")
    write(tmp_path / "d.yaml", TRACK_YAML)
    assert find_track_file(synthetic_session(), [tmp_path]) == EXPECTED


def test_find_track_file_raises_for_invalid_matching_file(tmp_path: Path) -> None:
    write(tmp_path / "t.yaml", TRACK_YAML.replace("number: 1", "number: 2"))
    with pytest.raises(ValueError, match="번호"):
        find_track_file(synthetic_session(), [tmp_path])


def test_yml_extension_found(tmp_path: Path) -> None:
    write(tmp_path / "t.yml", TRACK_YAML)
    assert find_track_file(synthetic_session(), [tmp_path]) == EXPECTED


def corners_yaml(*lines: str, zones: str = "  - {start_pct: 0.92, end_pct: 0.15}") -> str:
    return (
        'track_id: 1\nconfig: ""\nname: X\ncorners:\n'
        + "".join(f"  - {line}\n" for line in lines)
        + f"speak_zones:\n{zones}\n"
    )


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("- 1\n", "매핑"),
        ('config: ""\nname: X\ncorners: []\nspeak_zones: []\n', "track_id"),
        (corners_yaml("{number: 1, start_pct: 0.2}"), "end_pct"),
        (corners_yaml("{number: 1, start_pct: '0.2', end_pct: 0.3}"), "start_pct"),
        (corners_yaml("{number: true, start_pct: 0.2, end_pct: 0.3}"), "number"),
        (
            corners_yaml(
                "{number: 1, start_pct: 0.2, end_pct: 0.3}",
                "{number: 1, start_pct: 0.5, end_pct: 0.6}",
            ),
            "번호",
        ),
        (
            corners_yaml(
                "{number: 2, start_pct: 0.2, end_pct: 0.3}",
                "{number: 1, start_pct: 0.5, end_pct: 0.6}",
            ),
            "번호",
        ),
        (corners_yaml("{number: 1, start_pct: 0.2, end_pct: 1.0}"), "범위"),
        (corners_yaml("{number: 1, start_pct: -0.1, end_pct: 0.3}"), "범위"),
        (corners_yaml("{number: 1, start_pct: 0.2, end_pct: 0.2}"), "길이"),
        (
            corners_yaml(
                "{number: 1, start_pct: 0.2, end_pct: 0.3}",
                "{number: 2, start_pct: 0.25, end_pct: 0.4}",
            ),
            "겹",
        ),
        (
            corners_yaml(
                "{number: 1, start_pct: 0.95, end_pct: 0.05}",
                "{number: 2, start_pct: 0.02, end_pct: 0.1}",
                zones="  - {start_pct: 0.3, end_pct: 0.5}",
            ),
            "겹",
        ),
        (
            corners_yaml(
                "{number: 1, start_pct: 0.2, end_pct: 0.3}",
                zones="  - {start_pct: 0.1, end_pct: 0.25}",
            ),
            "겹",
        ),
        (
            corners_yaml(
                "{number: 1, start_pct: 0.2, end_pct: 0.3}",
                zones="  - {start_pct: 0.95, end_pct: 0.0}\n  - {start_pct: 0.9, end_pct: 0.92}",
            ),
            None,
        ),
    ],
)
def test_invalid_track_file(tmp_path: Path, text: str, match: str | None) -> None:
    path = write(tmp_path / "t.yaml", text)
    if match is None:
        load_track_file(path)  # 겹치지 않는 경계값은 통과
        return
    with pytest.raises(ValueError, match=match):
        load_track_file(path)


def test_matching_file_with_broken_body_raises(tmp_path: Path) -> None:
    broken = TRACK_YAML.replace("{number: 1, start_pct: 0.20, end_pct: 0.30}", "{number: 1, [")
    write(tmp_path / "mine.yaml", broken)
    with pytest.raises(ValueError, match="mine.yaml"):
        find_track_file(synthetic_session(), [tmp_path])


def test_matching_file_without_config_raises(tmp_path: Path) -> None:
    write(tmp_path / "mine.yaml", TRACK_YAML.replace('config: ""\n', ""))
    with pytest.raises(ValueError, match="mine.yaml.*config"):
        find_track_file(synthetic_session(), [tmp_path])


def test_matching_file_with_quoted_id_raises(tmp_path: Path) -> None:
    write(tmp_path / "mine.yaml", TRACK_YAML.replace("999999", '"999999"'))
    with pytest.raises(ValueError, match="mine.yaml.*track_id"):
        find_track_file(synthetic_session(), [tmp_path])


def test_other_track_with_broken_body_skipped(tmp_path: Path) -> None:
    other = TRACK_YAML.replace("999999", "5").replace("speak_zones:", "speak_zones: [\n")
    write(tmp_path / "a_other.yaml", other)
    other_config = TRACK_YAML.replace('config: ""', "config: Oval").replace(
        "corners:", "corners: {"
    )
    write(tmp_path / "b_oval.yaml", other_config)
    write(tmp_path / "c.yaml", TRACK_YAML)
    assert find_track_file(synthetic_session(), [tmp_path]) == EXPECTED


def test_quoted_config_key_of_other_layout_not_returned(tmp_path: Path) -> None:
    # 따옴표로 감싼 키는 머리 정규식에 안 잡히지만, 전체를 읽은 뒤 config를 확인해 건너뛴다.
    oval = TRACK_YAML.replace('config: ""', '"config": Oval')
    write(tmp_path / "a_oval.yaml", oval)
    assert find_track_file(synthetic_session(), [tmp_path]) is None
    write(tmp_path / "b_road.yaml", TRACK_YAML)
    assert find_track_file(synthetic_session(), [tmp_path]) == EXPECTED


def test_quoted_track_id_key_of_other_track_not_returned(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", TRACK_YAML.replace("track_id: 999999", '"track_id": 5'))
    assert find_track_file(synthetic_session(), [tmp_path]) is None


def test_bad_header_scalar_of_other_track_skipped(tmp_path: Path) -> None:
    # 2026-02-30은 PyYAML이 날짜로 바꾸다 ValueError를 낸다(YAMLError 아님).
    write(tmp_path / "a.yaml", TRACK_YAML.replace("999999", "5").replace('""', "2026-02-30"))
    write(tmp_path / "b.yaml", TRACK_YAML)
    assert find_track_file(synthetic_session(), [tmp_path]) == EXPECTED


def test_bad_header_scalar_of_this_track_raises(tmp_path: Path) -> None:
    write(tmp_path / "mine.yaml", TRACK_YAML.replace('""', "2026-02-30"))
    with pytest.raises(ValueError, match="mine.yaml"):
        find_track_file(synthetic_session(), [tmp_path])


def test_unparseable_track_id_raises(tmp_path: Path) -> None:
    write(tmp_path / "mine.yaml", "track_id: [unclosed\n")
    with pytest.raises(ValueError, match="mine.yaml"):
        find_track_file(synthetic_session(), [tmp_path])


def test_load_track_file_bad_scalar_names_file(tmp_path: Path) -> None:
    path = write(tmp_path / "mine.yaml", TRACK_YAML.replace('""', "2026-02-30"))
    with pytest.raises(ValueError, match="mine.yaml"):
        load_track_file(path)
