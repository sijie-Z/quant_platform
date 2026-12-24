"""The package manifest must match the tree.

The wheel used to contain only the root package's top-level modules: every
subpackage was missing, so `pip install .` produced a CLI that failed on
import. Enumerating packages is exact but easy to forget; this test makes the
omission fail CI instead of a user's install.
"""

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Directories that live in the repo but are not part of the installed
# `quant_platform` package: test suite, build output, the standalone
# `quant_core` package, frontend assets, plus docs and tooling/scripts.
SKIP_DIRS = {
    "tests", "build", "packages", "frontend", "node_modules",
    "docs", "tools", "monitoring",
}


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _package_name(rel: Path) -> str:
    parts = rel.parts
    return "quant_platform" if not parts else (
        "quant_platform." + ".".join(parts)
    )


def _expected_packages(root: Path = ROOT) -> set[str]:
    """Every directory holding a .py file is a package that must ship.

    Driving this from .py files rather than only ``__init__.py`` catches a
    subpackage like ``strategy/`` or ``daemon/`` that forgot its
    ``__init__.py``: without both the marker and the manifest entry,
    setuptools silently leaves it out of the wheel.
    """
    packages = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in SKIP_DIRS
            and not d.startswith(".")
            and d != "__pycache__"
        ]
        if not any(name.endswith(".py") for name in filenames):
            continue
        packages.add(_package_name(Path(dirpath).relative_to(root)))
    return packages


def test_every_subpackage_is_declared():
    declared = set(_pyproject()["tool"]["setuptools"]["packages"])

    missing = _expected_packages() - declared
    assert not missing, (
        f"subpackages missing from pyproject.toml packages: {sorted(missing)}"
    )


def test_dir_with_py_files_but_no_init_is_still_required(tmp_path):
    (tmp_path / "newpkg").mkdir()
    (tmp_path / "newpkg" / "mod.py").write_text("", encoding="utf-8")

    assert _expected_packages(tmp_path) == {"quant_platform.newpkg"}


def test_default_config_ships_as_package_data():
    package_data = _pyproject()["tool"]["setuptools"]["package-data"]

    assert "*.yaml" in package_data["quant_platform.config"]
    assert (ROOT / "config" / "default.yaml").exists()
