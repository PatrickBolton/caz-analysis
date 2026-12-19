"""The slim app requirements (app/requirements*.txt) stay complete and match uv.lock.

The hosted dashboard installs only app/requirements.txt (Streamlit Community Cloud), and the
Docker image adds app/requirements-api.txt. If a dashboard or API module starts importing a
new package, or uv.lock moves a version, these tests fail instead of the deployed app.
"""

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DASHBOARD = [ROOT / "app" / "streamlit_app.py"]
API = [SRC / "caz" / "api.py"]
# Needed but never imported by name: pandas reads Parquet through pyarrow; uvicorn runs the API
NOT_IMPORTED = {"requirements.txt": {"pyarrow"}, "requirements-api.txt": {"uvicorn"}}


def pins(name: str) -> dict[str, str]:
    text = (ROOT / "app" / name).read_text()
    found = re.findall(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", text, flags=re.M)
    return {pkg.lower(): version for pkg, version in found}


def third_party_imports(entries: list[Path]) -> set[str]:
    """Top-level packages imported by the entry files, following imports of caz modules."""
    seen, todo, found = set(), list(entries), set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top == "caz":
                    module = SRC / Path(*name.split(".")).with_suffix(".py")
                    if module.exists():
                        todo.append(module)
                elif top not in sys.stdlib_module_names:
                    found.add(top)
    return found


def test_dashboard_needs_only_the_slim_requirements() -> None:
    imported = third_party_imports(DASHBOARD)
    assert imported <= set(pins("requirements.txt")), imported - set(pins("requirements.txt"))
    assert set(pins("requirements.txt")) == imported | NOT_IMPORTED["requirements.txt"]


def test_api_needs_only_the_two_files() -> None:
    available = set(pins("requirements.txt")) | set(pins("requirements-api.txt"))
    imported = third_party_imports(API)
    assert imported <= available, imported - available
    assert NOT_IMPORTED["requirements-api.txt"] <= available


def test_pins_match_uv_lock() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = {p["name"].lower(): p["version"] for p in lock["package"]}
    for name in ("requirements.txt", "requirements-api.txt"):
        for pkg, version in pins(name).items():
            assert locked.get(pkg) == version, (
                f"{name}: {pkg}=={version}, uv.lock {locked.get(pkg)}"
            )
