import re
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from pitbuddy.messages import TEMPLATE_PARAMS, Message, Priority
from pitbuddy.speech.templates import Piece, Templates, placeholders

UNSAFE = re.compile(r'[/\\:*?"<>|\s]')

SAMPLE_PARAMS: dict[str, dict[str, int | float]] = {
    "coach.brake_early": {"corner": 3, "loss_s": 0.31, "distance_m": 10},
    "coach.brake_late": {"corner": 12, "loss_s": 1.24, "distance_m": 7},
    "coach.min_speed_low": {"corner": 5, "loss_s": 0.2, "speed_kmh": 4},
    "coach.throttle_late": {"corner": 21, "loss_s": 0.05, "distance_m": 115},
    "coach.time_loss": {"corner": 9, "loss_s": 0.47},
}


def _msg(
    template_id: str,
    params: dict[str, int | float],
    strength: Literal["light", "strong"] = "strong",
) -> Message:
    return Message(template_id, params, Priority.COACHING, strength, 0, 100)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "custom.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _valid_yaml(**overrides: str) -> str:
    lines = {
        "coach.brake_early": '"{corner} {loss_s} {distance_m}"',
        "coach.brake_late": '"{corner} {loss_s} {distance_m}"',
        "coach.min_speed_low": '"{corner} {loss_s} {speed_kmh}"',
        "coach.throttle_late": '"{corner} {loss_s} {distance_m}"',
        "coach.time_loss": '"{corner} {loss_s}"',
    }
    lines.update(overrides)
    out: list[str] = []
    for tid, strong in lines.items():
        out += [f"{tid}:", f"  strong: {strong}", '  light: "{corner}"', '  short: "{corner}"']
    return "\n".join(out) + "\n"


def test_render_ko_brake_early() -> None:
    m = _msg("coach.brake_early", {"corner": 3, "loss_s": 0.31, "distance_m": 10})
    assert [p.text for p in Templates.load("ko").render(m)] == [
        "삼",
        "번 코너, 브레이크 너무 일러.",
        "영",
        "점",
        "삼",
        "일",
        "초 잃었어.",
        "십",
        "미터 더 들어가 봐.",
    ]
    assert (
        Templates.load("ko").render(m)[1].key
        == "tpl.coach.brake_early.strong.corner-loss_s-distance_m.1"
    )


def test_render_keys() -> None:
    m = _msg("coach.brake_early", {"corner": 3, "loss_s": 0.31, "distance_m": 10})
    keys = [p.key for p in Templates.load("ko").render(m)]
    order = "corner-loss_s-distance_m"
    assert keys == [
        "num.삼",
        f"tpl.coach.brake_early.strong.{order}.1",
        "num.영",
        "num.점",
        "num.삼",
        "num.일",
        f"tpl.coach.brake_early.strong.{order}.2",
        "num.십",
        f"tpl.coach.brake_early.strong.{order}.3",
    ]


def test_full_uses_message_strength_and_short_variant() -> None:
    t = Templates.load("ko")
    light = _msg("coach.brake_early", {"corner": 3, "loss_s": 0.31, "distance_m": 10}, "light")
    assert [p.text for p in t.render(light)] == [
        "삼",
        "번 코너, 브레이크 조금 일렀어.",
        "십",
        "미터 늦춰 봐.",
    ]
    assert t.render(light)[1].key == "tpl.coach.brake_early.light.corner-distance_m.1"
    assert [p.text for p in t.render(light, "short")] == ["삼", "번, 브레이크", "십", "미터 늦게."]
    assert t.render(light, "short")[1].key == "tpl.coach.brake_early.short.corner-distance_m.1"


def test_render_en() -> None:
    m = _msg("coach.brake_early", {"corner": 3, "loss_s": 0.31, "distance_m": 10})
    pieces = Templates.load("en").render(m)
    assert [p.text for p in pieces] == [
        "Turn",
        "three",
        "braking too early.",
        "zero",
        "point",
        "three",
        "one",
        "seconds lost. Brake",
        "ten",
        "meters later.",
    ]
    assert pieces[0].key == "tpl.coach.brake_early.strong.corner-loss_s-distance_m.0"
    assert pieces[1] == Piece("num.three", "three")


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_all_templates_have_all_variants(lang: Literal["ko", "en"]) -> None:
    t = Templates.load(lang)
    assert set(t.lines) == set(TEMPLATE_PARAMS)
    for tid, params in TEMPLATE_PARAMS.items():
        variants = t.lines[tid]
        assert set(variants) == {"strong", "light", "short"}
        assert {name for name, _ in placeholders(variants["strong"])} == params
        assert {name for name, _ in placeholders(variants["light"])} <= params
        assert {name for name, _ in placeholders(variants["short"])} <= params


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_all_pieces_cover_every_render(lang: Literal["ko", "en"]) -> None:
    t = Templates.load(lang)
    available = {p.key: p for p in t.all_pieces()}
    assert len(available) == len(t.all_pieces())  # key 중복 없음
    for tid, params in SAMPLE_PARAMS.items():
        for strength in ("strong", "light"):
            m = _msg(tid, params, strength)
            for variant in ("full", "short"):
                for piece in t.render(m, variant):
                    assert available[piece.key] == piece
    # 숫자 단어는 0~9999 어떤 값이 와도 모두 준비되어 있다.
    for value in [*range(0, 120), 999, 1000, 2305, 9999, 0.01, 9.99]:
        m = _msg("coach.time_loss", {"corner": int(value), "loss_s": value})
        for piece in t.render(m):
            assert piece.key in available


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_all_keys_are_safe_filenames(lang: Literal["ko", "en"]) -> None:
    for piece in Templates.load(lang).all_pieces():
        assert not UNSAFE.search(piece.key), piece.key
        assert piece.text.strip() == piece.text != ""


def test_native_style_placeholder(tmp_path: Path) -> None:
    path = _write(tmp_path, _valid_yaml(**{"coach.time_loss": '"{corner:native}바퀴 {loss_s}초"'}))
    t = Templates.load("ko", path)
    m = _msg("coach.time_loss", {"corner": 3, "loss_s": 0.5})
    assert [p.text for p in t.render(m)] == ["세", "바퀴", "영", "점", "오", "초"]
    assert t.render(m)[1].key == "tpl.coach.time_loss.strong.corner-loss_s.1"


def test_reordered_placeholders_change_keys(tmp_path: Path) -> None:
    path = _write(tmp_path, _valid_yaml(**{"coach.time_loss": '"{loss_s}초, {corner}번"'}))
    m = _msg("coach.time_loss", {"corner": 3, "loss_s": 0.5})
    pieces = Templates.load("ko", path).render(m)
    assert [p.text for p in pieces] == ["영", "점", "오", "초,", "삼", "번"]
    assert pieces[3].key == "tpl.coach.time_loss.strong.loss_s-corner.1"


def test_custom_path_needs_all_ids(tmp_path: Path) -> None:
    path = _write(tmp_path, 'coach.time_loss:\n  strong: "{corner} {loss_s}"\n')
    with pytest.raises(ValueError, match="coach.brake_early"):
        Templates.load("ko", path)


def test_strong_must_use_all_params(tmp_path: Path) -> None:
    path = _write(tmp_path, _valid_yaml(**{"coach.time_loss": '"{corner}"'}))
    with pytest.raises(ValueError, match="loss_s"):
        Templates.load("ko", path)


def test_light_rejects_unknown_param(tmp_path: Path) -> None:
    text = _valid_yaml().replace('light: "{corner}"', 'light: "{lap}"', 1)
    with pytest.raises(ValueError, match="lap"):
        Templates.load("ko", _write(tmp_path, text))


def test_missing_variant_rejected(tmp_path: Path) -> None:
    text = _valid_yaml().replace('  short: "{corner}"\n', "", 1)
    with pytest.raises(ValueError, match="short"):
        Templates.load("ko", _write(tmp_path, text))


def test_unknown_template_id_rejected(tmp_path: Path) -> None:
    text = _valid_yaml() + 'coach.typo:\n  strong: "x"\n  light: "x"\n  short: "x"\n'
    with pytest.raises(ValueError, match="coach.typo"):
        Templates.load("ko", _write(tmp_path, text))


@pytest.mark.parametrize(
    "line", ['"{corner:roman} {loss_s}"', '"{corner} {loss_s} }"', '"{corner} {loss_s} {"']
)
def test_bad_placeholder_rejected(tmp_path: Path, line: str) -> None:
    with pytest.raises(ValueError):
        Templates.load("ko", _write(tmp_path, _valid_yaml(**{"coach.time_loss": line})))


def test_render_unknown_template_raises() -> None:
    with pytest.raises(KeyError):
        Templates.load("ko").render(_msg("coach.unknown", {"corner": 1}))


def test_render_numpy_params() -> None:
    params: dict[str, int | float] = {
        "corner": np.int64(3),  # pyright: ignore[reportAssignmentType]
        "loss_s": np.float64(0.47),
        "distance_m": np.int64(10),  # pyright: ignore[reportAssignmentType]
    }
    texts = [p.text for p in Templates.load("ko").render(_msg("coach.brake_early", params))]
    assert texts[:7] == ["삼", "번 코너, 브레이크 너무 일러.", "영", "점", "사", "칠", "초 잃었어."]
    assert texts[7] == "십"


@pytest.mark.parametrize("line", ['""', '"   "'])
def test_blank_variant_rejected(tmp_path: Path, line: str) -> None:
    text = _valid_yaml().replace('light: "{corner}"', f"light: {line}", 1)
    with pytest.raises(ValueError, match="light"):
        Templates.load("ko", _write(tmp_path, text))


def test_line_without_placeholders_allowed(tmp_path: Path) -> None:
    text = _valid_yaml().replace('short: "{corner}"', 'short: "브레이크 늦춰."', 1)
    t = Templates.load("ko", _write(tmp_path, text))
    m = _msg("coach.brake_early", {"corner": 3, "loss_s": 0.31, "distance_m": 10})
    assert t.render(m, "short") == [Piece("tpl.coach.brake_early.short.none.0", "브레이크 늦춰.")]


def test_duplicate_template_id_rejected(tmp_path: Path) -> None:
    dup = 'coach.time_loss:\n  strong: "{corner} {loss_s}"\n  light: "x"\n  short: "x"\n'
    text = _valid_yaml() + dup
    with pytest.raises(ValueError, match="coach.time_loss"):
        Templates.load("ko", _write(tmp_path, text))


def test_duplicate_variant_rejected(tmp_path: Path) -> None:
    text = _valid_yaml().replace('  light: "{corner}"\n', '  light: "{corner}"\n  light: "x"\n', 1)
    with pytest.raises(ValueError, match="light"):
        Templates.load("ko", _write(tmp_path, text))


def test_fragments_trim_leading_punctuation(tmp_path: Path) -> None:
    line = '"Turn {corner}, lost {loss_s}."'
    t = Templates.load("en", _write(tmp_path, _valid_yaml(**{"coach.time_loss": line})))
    m = _msg("coach.time_loss", {"corner": 3, "loss_s": 0.5})
    # ", lost" → "lost", 끝의 "." 구간은 글자가 없으니 조각을 만들지 않는다.
    assert t.render(m) == [
        Piece("tpl.coach.time_loss.strong.corner-loss_s.0", "Turn"),
        Piece("num.three", "three"),
        Piece("tpl.coach.time_loss.strong.corner-loss_s.1", "lost"),
        Piece("num.zero", "zero"),
        Piece("num.point", "point"),
        Piece("num.five", "five"),
    ]


def test_fragment_without_letters_rejected(tmp_path: Path) -> None:
    line = '"{corner}번 {loss_s} 3"'
    with pytest.raises(ValueError, match="글자"):
        Templates.load("ko", _write(tmp_path, _valid_yaml(**{"coach.time_loss": line})))


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_shipped_fragments_have_letters(lang: Literal["ko", "en"]) -> None:
    for piece in Templates.load(lang).all_pieces():
        assert piece.text[0].isalnum(), piece
        assert any(ch.isalpha() for ch in piece.text), piece
