import ast
from pathlib import Path

TELEMETRY = Path(__file__).parent.parent / "src" / "pitbuddy" / "telemetry"


def _imported_modules(source: str, package: str = "pitbuddy.telemetry") -> list[str]:
    """import한 모듈의 절대 이름. 상대 import와 `from pitbuddy import x`도 펼친다."""
    names: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                parent = parts[: len(parts) - node.level + 1]
                base = ".".join([*parent, base] if base else parent)
            names += [f"{base}.{a.name}" for a in node.names]
    return names


def test_import_scanner_catches_indirect_forms() -> None:
    src = "from .. import geometry\nfrom pitbuddy import messages\nfrom .frame import Frame\n"
    assert _imported_modules(src) == [
        "pitbuddy.geometry",
        "pitbuddy.messages",
        "pitbuddy.telemetry.frame.Frame",
    ]


def _package_of(path: Path) -> str:
    """파일이 속한 패키지 이름(상대 import 해석용). __init__.py는 자기 디렉터리가 패키지다."""
    rel = path.relative_to(TELEMETRY.parent.parent).with_suffix("")
    parts = list(rel.parts)
    parts.pop()  # 모듈 이름(또는 __init__) 제거
    return ".".join(parts)


def test_package_of_nested() -> None:
    assert _package_of(TELEMETRY / "frame.py") == "pitbuddy.telemetry"
    assert _package_of(TELEMETRY / "adapters" / "x.py") == "pitbuddy.telemetry.adapters"


def _inside_telemetry(module: str) -> bool:
    return module == "pitbuddy.telemetry" or module.startswith("pitbuddy.telemetry.")


def test_sibling_prefix_is_not_inside() -> None:
    assert not _inside_telemetry("pitbuddy.telemetry_helpers")
    assert _inside_telemetry("pitbuddy.telemetry.frame")


def test_telemetry_imports_nothing_else() -> None:
    offenders = [
        f"{p.name}: {m}"
        for p in TELEMETRY.rglob("*.py")
        for m in _imported_modules(p.read_text(encoding="utf-8"), _package_of(p))
        if m.split(".")[0] == "pitbuddy" and not _inside_telemetry(m)
    ]
    assert offenders == []
