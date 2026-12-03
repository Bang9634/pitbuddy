import ast
from pathlib import Path

TELEMETRY = Path(__file__).parent.parent / "src" / "pitbuddy" / "telemetry"


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
    return names


def test_telemetry_imports_nothing_else() -> None:
    offenders = [
        f"{p.name}: {m}"
        for p in TELEMETRY.glob("*.py")
        for m in _imported_modules(p)
        if m.startswith("pitbuddy") and not m.startswith("pitbuddy.telemetry")
    ]
    assert offenders == []
