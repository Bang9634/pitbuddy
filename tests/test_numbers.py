import math
from decimal import ROUND_FLOOR, localcontext

import numpy as np
import pytest

from pitbuddy.speech.numbers import read_number_en, read_number_ko


@pytest.mark.parametrize(
    "v,exp",
    [
        (0.31, ["영", "점", "삼", "일"]),
        (10, ["십"]),
        (115, ["백", "십", "오"]),
        (1.24, ["일", "점", "이", "사"]),
        (0.30, ["영", "점", "삼"]),
    ],
)
def test_ko_sino(v: float, exp: list[str]) -> None:
    assert read_number_ko(v, decimals=2) == exp


@pytest.mark.parametrize(
    "v,exp",
    [
        (0, ["영"]),
        (7, ["칠"]),
        (21, ["이", "십", "일"]),
        (100, ["백"]),
        (1000, ["천"]),
        (1010, ["천", "십"]),
        (2305, ["이", "천", "삼", "백", "오"]),
        (9999, ["구", "천", "구", "백", "구", "십", "구"]),
    ],
)
def test_ko_sino_integers(v: float, exp: list[str]) -> None:
    assert read_number_ko(v) == exp


def test_ko_decimals() -> None:
    assert read_number_ko(0.05, decimals=2) == ["영", "점", "영", "오"]
    assert read_number_ko(1.0, decimals=2) == ["일"]
    assert read_number_ko(0.0, decimals=2) == ["영"]
    # 반올림은 사사오입(0.305 → 0.31), 정수 읽기는 소수점을 버리지 않고 반올림한다.
    assert read_number_ko(0.305, decimals=2) == ["영", "점", "삼", "일"]
    assert read_number_ko(9.6) == ["십"]
    assert read_number_ko(2.5) == ["삼"]


def test_ko_native() -> None:
    assert read_number_ko(3, style="native") == ["세"]
    assert read_number_ko(20, style="native") == ["스무"]


@pytest.mark.parametrize(
    "v,exp",
    [
        (1, ["한"]),
        (10, ["열"]),
        (11, ["열", "한"]),
        (24, ["스물", "네"]),
        (45, ["마흔", "다섯"]),
        (99, ["아흔", "아홉"]),
    ],
)
def test_ko_native_values(v: float, exp: list[str]) -> None:
    assert read_number_ko(v, style="native") == exp


def test_ko_native_falls_back_to_sino() -> None:
    assert read_number_ko(0, style="native") == ["영"]
    assert read_number_ko(100, style="native") == ["백"]
    assert read_number_ko(2.5, style="native", decimals=1) == ["이", "점", "오"]
    # 소수 자릿수가 있어도 반올림 결과가 정수면 고유어로 읽는다.
    assert read_number_ko(3.0, style="native", decimals=2) == ["세"]


def test_en() -> None:
    assert read_number_en(0.31, decimals=2) == ["zero", "point", "three", "one"]


@pytest.mark.parametrize(
    "v,exp",
    [
        (0, ["zero"]),
        (10, ["ten"]),
        (15, ["fifteen"]),
        (40, ["forty"]),
        (42, ["forty", "two"]),
        (115, ["one", "hundred", "fifteen"]),
        (300, ["three", "hundred"]),
        (1000, ["one", "thousand"]),
        (2024, ["two", "thousand", "twenty", "four"]),
        (9999, ["nine", "thousand", "nine", "hundred", "ninety", "nine"]),
    ],
)
def test_en_integers(v: float, exp: list[str]) -> None:
    assert read_number_en(v) == exp


def test_en_decimals() -> None:
    assert read_number_en(1.24, decimals=2) == ["one", "point", "two", "four"]
    assert read_number_en(0.30, decimals=2) == ["zero", "point", "three"]
    assert read_number_en(0.05, decimals=2) == ["zero", "point", "zero", "five"]
    assert read_number_en(4.0, decimals=2) == ["four"]


@pytest.mark.parametrize("v", [-1, 10000, 9999.996, math.nan, math.inf])
def test_out_of_range(v: float) -> None:
    with pytest.raises(ValueError):
        read_number_ko(v, decimals=2)
    with pytest.raises(ValueError):
        read_number_en(v, decimals=2)


def test_negative_decimals_rejected() -> None:
    with pytest.raises(ValueError):
        read_number_ko(1, decimals=-1)


def test_numpy_scalars() -> None:
    # 메시지 파라미터에 numpy 스칼라가 들어와도 읽는다(타입 힌트는 float이지만 런타임에서 허용).
    i64: float = np.int64(115)  # pyright: ignore[reportAssignmentType]
    f32: float = np.float32(0.5)  # pyright: ignore[reportAssignmentType]
    assert read_number_ko(np.float64(0.47), decimals=2) == ["영", "점", "사", "칠"]
    assert read_number_ko(i64) == ["백", "십", "오"]
    assert read_number_en(f32, decimals=2) == ["zero", "point", "five"]


def test_independent_of_caller_decimal_context() -> None:
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_FLOOR
        assert read_number_ko(12.31, decimals=2) == ["십", "이", "점", "삼", "일"]
        assert read_number_en(0.305, decimals=2) == ["zero", "point", "three", "one"]


@pytest.mark.parametrize("v", [1e30, 1e300])
def test_huge_values_raise_value_error(v: float) -> None:
    with pytest.raises(ValueError):
        read_number_ko(v)
    with localcontext() as ctx:
        ctx.prec = 3
        with pytest.raises(ValueError):
            read_number_en(v, decimals=2)
