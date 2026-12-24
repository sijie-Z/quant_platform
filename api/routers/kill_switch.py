"""Shared Kill Switch control helper.

Unifies the underlying activation/deactivation and persistence logic across
``/api/risk/kill-switch``, ``/api/core/risk/kill-switch``, and
``/api/monitor/kill-switch`` while executing SQLite persistence in a worker
thread so async endpoints never block the event loop.
"""
from __future__ import annotations

from starlette.concurrency import run_in_threadpool


def _apply_kill_switch(monitor, activate: bool, reason: str, actor: str) -> dict:
    if activate:
        monitor.activate_kill_switch(reason=reason, actor=actor)
    else:
        monitor.deactivate_kill_switch(reason=reason, actor=actor)
    return monitor.get_status()


async def toggle_kill_switch(
    monitor,
    activate: bool,
    reason: str,
    actor: str = "api",
) -> dict:
    """Toggle kill switch off the event loop and return the updated status."""
    return await run_in_threadpool(_apply_kill_switch, monitor, activate, reason, actor)
