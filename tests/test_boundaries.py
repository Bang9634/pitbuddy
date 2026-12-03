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


def _inside_telemetry(module: str) -> bool:
    return module == "pitbuddy.telemetry" or module.startswith("pitbuddy.telemetry.")


def test_sibling_prefix_is_not_inside() -> None:
    assert not _inside_telemetry("pitbuddy.telemetry_helpers")
    assert _inside_telemetry("pitbuddy.telemetry.frame")


def test_telemetry_imports_nothing_else() -> None:
    offenders = [
        f"{p.name}: {m}"
        for p in TELEMETRY.glob("*.py")
        for m in _imported_modules(p.read_text(encoding="utf-8"))
        if m.split(".")[0] == "pitbuddy" and not _inside_telemetry(m)
    ]
    assert offenders == []
