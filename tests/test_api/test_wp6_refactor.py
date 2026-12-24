"""Regression tests for WP-6 API refactoring and import-time isolation."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

WT_ROOT = Path(__file__).resolve().parents[2]


def test_importing_routes_creates_no_sqlite_db_in_cwd(tmp_path):
    """Importing quant_platform.api.routes must have zero disk side-effects."""
    env = dict(os.environ)
    # Ensure subprocess imports from this worktree first.
    py_paths = [str(WT_ROOT.parent), str(WT_ROOT / "packages" / "quant_core" / "src")]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    code = (
        "import importlib.util, sys; "
        f"sys.path.insert(0, {str(WT_ROOT / 'packages' / 'quant_core' / 'src')!r}); "
        "import quant_platform.api.routes as r; "
        "assert '_core_store' not in vars(r)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert not (tmp_path / "data").exists(), "import created data/ directory in cwd"


def test_ws_quotes_get_never_starts_provider_implicitly(monkeypatch):
    """GET /ws-quotes and /ws-quotes/{code} must return 503 when stopped, not start()."""
    from fastapi import HTTPException
    from quant_platform.api.routers import ws_quotes

    started = {"calls": 0}

    class FakeProvider:
        is_connected = False
        stats = {"connected": False}

        def start(self):
            started["calls"] += 1

        def get_all_quotes(self):
            return {}

        def get_quote(self, _code):
            return None

    monkeypatch.setattr(ws_quotes, "_provider", lambda: FakeProvider())

    with pytest.raises(HTTPException) as exc1:
        asyncio.run(ws_quotes.ws_all_quotes())
    assert exc1.value.status_code == 503

    with pytest.raises(HTTPException) as exc2:
        asyncio.run(ws_quotes.ws_quote_by_code("600519"))
    assert exc2.value.status_code == 503

    assert started["calls"] == 0, "GET endpoint must never implicitly call provider.start()"


def test_kill_switch_helper_toggles_monitor_off_event_loop():
    from quant_platform.api.routers.kill_switch import toggle_kill_switch
    from quant_platform.risk.circuit_breaker import RiskMonitor

    monitor = RiskMonitor()
    s1 = asyncio.run(toggle_kill_switch(monitor, True, reason="wp6 test", actor="test"))
    assert monitor.kill_switch_active is True
    assert s1["kill_switch_active"] is True

    s2 = asyncio.run(toggle_kill_switch(monitor, False, reason="wp6 reset", actor="test"))
    assert monitor.kill_switch_active is False
    assert s2["kill_switch_active"] is False
