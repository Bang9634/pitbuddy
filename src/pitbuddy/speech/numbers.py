"""숫자를 음성 조각 단어로 읽는다 (docs/design.md 5절).

반올림은 사사오입(0.305 → 0.31)이고, 소수 끝의 0은 읽지 않는다(0.30 → 영 점 삼).
지원 범위는 반올림한 값 기준 0~9999이며, 그 밖이면 ValueError.
"""

import math
from decimal import ROUND_HALF_UP, Context, Decimal, localcontext
from typing import Literal

MAX_VALUE = 9999

KO_DIGITS = ("영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
KO_UNITS = ((1000, "천"), (100, "백"), (10, "십"))
KO_POINT = "점"
KO_NATIVE_ONES = ("", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉")
KO_NATIVE_TENS = ("", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")
KO_NATIVE_TWENTY = "스무"  # 20 하나만 올 때 (스무 바퀴)

EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen",
)  # fmt: skip
EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
EN_HUNDRED = "hundred"
EN_THOUSAND = "thousand"
EN_POINT = "point"


def _split(value: float, decimals: int) -> tuple[int, str]:
    """반올림한 값의 정수부와 (끝의 0을 뺀) 소수 자릿수 문자열."""
    if decimals < 0:
        raise ValueError(f"decimals={decimals} (0 이상이어야 함)")
    value = float(value)  # numpy 스칼라 등도 같은 방식으로 다룬다
    # 반올림해도 MAX_VALUE를 넘는 값은 Decimal로 바꾸기 전에 거른다(아주 큰 값도 ValueError).
    if not math.isfinite(value) or value < 0 or value >= MAX_VALUE + 1:
        raise ValueError(f"{value}: 0~{MAX_VALUE}의 유한한 값만 읽을 수 있음")
    # str(float)은 가장 짧은 10진 표현이라 0.305가 이진 표현 때문에 0.30으로 내려가지 않는다.
    # 호출한 쪽의 decimal 문맥(정밀도·반올림)에 영향받지 않도록 문맥을 따로 둔다.
    with localcontext(Context(prec=8 + decimals, rounding=ROUND_HALF_UP)):
        rounded = Decimal(str(value)).quantize(Decimal(1).scaleb(-decimals))
    if rounded > MAX_VALUE:
        raise ValueError(f"{value}: 0~{MAX_VALUE}만 지원")
    integer, _, fraction = f"{rounded:f}".partition(".")
    return int(integer), fraction.rstrip("0")


def _ko_sino_int(n: int) -> list[str]:
    if n == 0:
        return [KO_DIGITS[0]]
    words: list[str] = []
    for unit, name in KO_UNITS:
        digit, n = divmod(n, unit)
        if digit:
            # 십·백·천 앞의 "일"은 읽지 않는다 (10 → 십).
            words += [name] if digit == 1 else [KO_DIGITS[digit], name]
    if n:
        words.append(KO_DIGITS[n])
    return words


def _ko_native_int(n: int) -> list[str]:
    if n == 20:
        return [KO_NATIVE_TWENTY]
    tens, ones = divmod(n, 10)
    return [w for w in (KO_NATIVE_TENS[tens], KO_NATIVE_ONES[ones]) if w]


def read_number_ko(
    value: float, *, style: Literal["sino", "native"] = "sino", decimals: int = 0
) -> list[str]:
    """한국어로 읽는다. native(고유어)는 1~99 정수만, 그 밖의 값은 한자어로 읽는다."""
    integer, fraction = _split(value, decimals)
    if style == "native" and not fraction and 1 <= integer <= 99:
        return _ko_native_int(integer)
    words = _ko_sino_int(integer)
    if fraction:
        words += [KO_POINT, *(KO_DIGITS[int(d)] for d in fraction)]
    return words


def _en_int(n: int) -> list[str]:
    if n < 20:
        return [EN_ONES[n]]
    words: list[str] = []
    thousands, n = divmod(n, 1000)
    if thousands:
        words += [EN_ONES[thousands], EN_THOUSAND]
    hundreds, n = divmod(n, 100)
    if hundreds:
        words += [EN_ONES[hundreds], EN_HUNDRED]
    if n >= 20:
        tens, ones = divmod(n, 10)
        words.append(EN_TENS[tens])
        if ones:
            words.append(EN_ONES[ones])
    elif n:
        words.append(EN_ONES[n])
    return words


def read_number_en(value: float, *, decimals: int = 0) -> list[str]:
    """영어로 읽는다 (115 → one hundred fifteen, 0.31 → zero point three one)."""
    integer, fraction = _split(value, decimals)
    words = _en_int(integer)
    if fraction:
        words += [EN_POINT, *(EN_ONES[int(d)] for d in fraction)]
    return words


def ko_vocabulary() -> list[str]:
    """read_number_ko가 낼 수 있는 모든 단어."""
    words = [*KO_DIGITS, *(name for _, name in KO_UNITS), KO_POINT]
    words += [w for w in (*KO_NATIVE_ONES, *KO_NATIVE_TENS) if w]
    words.append(KO_NATIVE_TWENTY)
    return words


def en_vocabulary() -> list[str]:
    """read_number_en이 낼 수 있는 모든 단어."""
    return [*EN_ONES, *(w for w in EN_TENS if w), EN_HUNDRED, EN_THOUSAND, EN_POINT]
