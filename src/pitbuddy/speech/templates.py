"""대사 템플릿을 음성 조각 목록으로 만든다 (docs/design.md 6.1절).

템플릿은 `{name}` 또는 `{name:native}` 자리표시자가 들어간 문장이다. 렌더링하면
자리표시자 사이의 문장 조각과 숫자 단어 조각이 번갈아 나온다.

문장 조각 key: tpl.<template_id>.<변형>.<자리표시자 순서>.<순번>
  순번은 자리표시자로 나뉜 구간 번호다(첫 자리표시자 앞 = 0). 비어 있는 구간은 조각을
  만들지 않지만 번호는 차지하므로, 앞쪽에 문구를 더해도 뒤 조각의 key는 그대로다.
  자리표시자가 하나도 없으면 순서 자리에 "none"을 쓴다.
  조각 글자는 앞뒤 공백과 앞쪽 구두점을 지운다("Turn {corner}, braking" → "braking").
  글자(한글·알파벳)가 하나도 없는 구간은 조각을 만들지 않고("{corner}." 끝의 "."),
  숫자만 있는 구간처럼 글자 없이 다른 문자가 남으면 불러오기를 거부한다.
숫자 조각 key: num.<단어>
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal, cast

import yaml

from pitbuddy.messages import TEMPLATE_PARAMS, Message
from pitbuddy.speech.numbers import en_vocabulary, ko_vocabulary, read_number_en, read_number_ko

Variant = Literal["strong", "light", "short"]
VARIANTS: tuple[Variant, ...] = ("strong", "light", "short")
STYLES = ("sino", "native")

_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::([A-Za-z]+))?\}")
_UNSAFE_KEY = re.compile(r'[/\\:*?"<>|\s]')
_LEADING_PUNCT = re.compile(r"^[\W_]+")  # 앞쪽의 공백·구두점(글자·숫자가 아닌 것)


class _UniqueKeyLoader(yaml.SafeLoader):
    """같은 매핑 안의 중복 키를 ValueError로 거부한다(기본 로더는 뒤의 값으로 덮어씀)."""


def _construct_unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode) -> object:
    seen: set[object] = set()
    for key_node, _ in node.value:
        key = cast(object, loader.construct_object(key_node))  # pyright: ignore[reportUnknownMemberType]
        if key in seen:
            raise ValueError(f"중복된 키 {key!r} (줄 {key_node.start_mark.line + 1})")
        seen.add(key)
    return loader.construct_mapping(node)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


@dataclass(frozen=True, slots=True)
class Piece:
    key: str  # 음성 파일 이름(확장자 제외)
    text: str  # TTS에 넣을 글자


def placeholders(line: str) -> list[tuple[str, str]]:
    """문장의 자리표시자를 순서대로 (이름, 읽는 법) 목록으로 돌려준다. 읽는 법 기본값은 sino."""
    return [(m.group(1), m.group(2) or "sino") for m in _PLACEHOLDER.finditer(line)]


def _decimals(name: str) -> int:
    return 2 if name.endswith("_s") else 0


@dataclass(frozen=True, slots=True)
class _Compiled:
    segments: tuple[Piece | None, ...]  # 자리표시자 수 + 1개. 빈 구간은 None
    slots: tuple[tuple[str, str], ...]  # (이름, 읽는 법)


def _compile(template_id: str, variant: str, line: str) -> _Compiled:
    slots = placeholders(line)
    for name, style in slots:
        if style not in STYLES:
            raise ValueError(
                f"{template_id}.{variant}: {{{name}:{style}}} 읽는 법은 {STYLES} 중 하나"
            )
    texts = _PLACEHOLDER.split(line)[::3]  # split은 (텍스트, 이름, 읽는 법) 순으로 돌려준다
    order = "-".join(name for name, _ in slots) or "none"
    segments: list[Piece | None] = []
    for index, text in enumerate(texts):
        if "{" in text or "}" in text:
            raise ValueError(f"{template_id}.{variant}: 잘못된 중괄호 {line!r}")
        text = _LEADING_PUNCT.sub("", text.strip())
        if text and not any(ch.isalpha() for ch in text):
            raise ValueError(f"{template_id}.{variant}: 글자가 없는 조각 {text!r} ({line!r})")
        key = f"tpl.{template_id}.{variant}.{order}.{index}"
        if _UNSAFE_KEY.search(key):
            raise ValueError(f"{key!r}: 파일 이름으로 쓸 수 없는 글자가 있음")
        segments.append(Piece(key, text) if text else None)
    if not slots and not any(segments):
        raise ValueError(f"{template_id}.{variant}: 빈 문장")
    return _Compiled(tuple(segments), tuple(slots))


def _validate(data: object, source: str) -> dict[str, dict[Variant, str]]:
    if not isinstance(data, dict):
        raise ValueError(f"{source}: 최상위는 template_id → 변형 매핑이어야 함")
    table = cast(dict[object, object], data)
    unknown = sorted(str(k) for k in table if k not in TEMPLATE_PARAMS)
    missing = sorted(k for k in TEMPLATE_PARAMS if k not in table)
    if unknown or missing:
        raise ValueError(f"{source}: 빠진 템플릿 {missing}, 모르는 템플릿 {unknown}")
    lines: dict[str, dict[Variant, str]] = {}
    for template_id, params in TEMPLATE_PARAMS.items():
        entry = table[template_id]
        if not isinstance(entry, dict):
            raise ValueError(f"{source}: {template_id}는 strong/light/short 매핑이어야 함")
        variants = cast(dict[object, object], entry)
        if set(variants) != set(VARIANTS):
            raise ValueError(
                f"{source}: {template_id}의 변형은 {list(VARIANTS)}이어야 함 "
                f"(있는 것 {sorted(map(str, variants))})"
            )
        lines[template_id] = {}
        for variant in VARIANTS:
            line = variants[variant]
            if not isinstance(line, str):
                raise ValueError(f"{source}: {template_id}.{variant}는 문자열이어야 함")
            if not line.strip():
                raise ValueError(f"{source}: {template_id}.{variant}가 비어 있음")
            names = {name for name, _ in placeholders(line)}
            if variant == "strong" and names != set(params):
                raise ValueError(
                    f"{source}: {template_id}.strong 자리표시자 {sorted(names)}는 "
                    f"{sorted(params)}와 같아야 함"
                )
            if not names <= params:
                raise ValueError(
                    f"{source}: {template_id}.{variant}의 "
                    f"모르는 자리표시자 {sorted(names - params)}"
                )
            lines[template_id][variant] = line
    return lines


class Templates:
    def __init__(self, lang: Literal["ko", "en"], lines: Mapping[str, Mapping[Variant, str]]):
        self.lang: Literal["ko", "en"] = lang
        self.lines = lines
        self._compiled = {
            (tid, variant): _compile(tid, variant, line)
            for tid, variants in lines.items()
            for variant, line in variants.items()
        }
        self._vocabulary = ko_vocabulary() if lang == "ko" else en_vocabulary()

    @classmethod
    def load(cls, lang: Literal["ko", "en"], path: Path | None = None) -> "Templates":
        """path가 없으면 패키지에 든 기본 템플릿(pitbuddy/data/templates/<lang>.yaml)을 읽는다."""
        if path is None:
            resource = resources.files("pitbuddy").joinpath("data", "templates", f"{lang}.yaml")
            source, text = f"{lang}.yaml", resource.read_text(encoding="utf-8")
        else:
            source, text = str(path), path.read_text(encoding="utf-8")
        try:
            data = yaml.load(text, Loader=_UniqueKeyLoader)
        except ValueError as e:
            raise ValueError(f"{source}: {e}") from e
        return cls(lang, _validate(data, source))

    def render(self, msg: Message, variant: Literal["full", "short"] = "full") -> list[Piece]:
        """메시지를 조각 목록으로. full은 메시지의 strength(strong/light) 변형을 쓴다.

        모르는 template_id나 빠진 파라미터는 KeyError.
        """
        chosen: Variant = msg.strength if variant == "full" else "short"
        compiled = self._compiled[(msg.template_id, chosen)]
        pieces: list[Piece] = []
        for index, segment in enumerate(compiled.segments):
            if index:
                name, style = compiled.slots[index - 1]
                words = self._read(msg.params[name], style, _decimals(name))
                pieces += [Piece(f"num.{w}", w) for w in words]
            if segment is not None:
                pieces.append(segment)
        return pieces

    def _read(self, value: float, style: str, decimals: int) -> list[str]:
        if self.lang == "en":
            return read_number_en(value, decimals=decimals)
        native = style == "native"
        return read_number_ko(value, style="native" if native else "sino", decimals=decimals)

    def all_pieces(self) -> list[Piece]:
        """음성 팩을 만들 때 필요한 모든 조각(문장 + 숫자 단어). key는 중복 없음."""
        pieces = [s for c in self._compiled.values() for s in c.segments if s is not None]
        pieces += [Piece(f"num.{w}", w) for w in self._vocabulary]
        return list({p.key: p for p in pieces}.values())
