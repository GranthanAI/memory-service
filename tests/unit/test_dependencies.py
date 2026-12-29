"""Every third-party module app/ imports must be installed: the image and CI install only requirements.txt."""

import ast
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def imported_modules() -> set[str]:
    """Top-level names of every absolute import under app/, including imports inside functions."""
    names: set[str] = set()
    for path in (ROOT / "app").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


def test_every_third_party_import_is_installed():
    third_party = imported_modules() - set(sys.stdlib_module_names) - {"app"}
    assert "groq" in third_party  # the scan sees the real imports
    missing = sorted(n for n in third_party if importlib.util.find_spec(n) is None)
    assert not missing, f"imported under app/ but not installed: {missing}"
