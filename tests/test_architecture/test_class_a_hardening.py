"""Regression tests for Class-A architectural hardening fixes (A3, A4, A5)."""
from __future__ import annotations

import asyncio
import importlib.util
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WT_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    path = WT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_a3_circuit_breaker_blocks_flatten_and_preserves_kill_level():
    cb = _load_module("_test_cb_a3", "risk/circuit_breaker.py")
    limits = cb.RiskLimits(
        max_drawdown_pct=0.05,
        kill_drawdown_pct=0.10,
        max_daily_loss_pct=0.50,
    )
    monitor = cb.RiskMonitor(limits=limits)
    monitor.peak_value = 1_000_000.0
    monitor.portfolio_value = 850_000.0  # 15% drawdown > 10% kill threshold
    monitor.positions = {"600519": {"value": 100_000.0}}

    # Triggering buy order MUST be blocked (auto_action='flatten' must not slip through)
    approved, breaches = monitor.check_pre_trade(
        {"ticker": "000001", "side": "buy", "quantity": 100, "price": 10.0}
    )
    assert approved is False
    assert monitor.kill_switch_active is True
    assert monitor.risk_level == cb.RiskLevel.KILL

    # Risk-reducing sell during kill switch is allowed, but risk_level MUST stay KILL
    approved_sell, _ = monitor.check_pre_trade(
        {"ticker": "600519", "side": "sell", "quantity": 100, "price": 100.0}
    )
    assert approved_sell is True
    assert monitor.risk_level == cb.RiskLevel.KILL

    # Subsequent portfolio state update must NOT downgrade KILL back to GREEN
    monitor.update_portfolio_state(
        portfolio_value=860_000.0,
        daily_pnl=0.0,
        positions=monitor.positions,
        sector_weights={},
    )
    assert monitor.risk_level == cb.RiskLevel.KILL

    # Tenant-scoped registry returns isolated monitors
    m_a = cb.get_risk_monitor("tenant_a_isolated")
    m_b = cb.get_risk_monitor("tenant_b_isolated")
    assert m_a is not m_b
    m_a.activate_kill_switch("test")
    assert m_a.kill_switch_active is True
    assert m_b.kill_switch_active is False


def test_a3_state_machine_thread_safe_can_trade_gate():
    sm_mod = _load_module("_test_sm_a3", "core/state_machine.py")
    sm = sm_mod.PortfolioStateMachine()
    ok, reason = sm.can_trade(is_reducing=False)
    assert ok is False and "init" in reason

    assert sm.transition(sm_mod.PortfolioState.READY, "boot")
    assert sm.can_trade(is_reducing=False)[0] is False

    assert sm.transition(sm_mod.PortfolioState.TRADING, "open")
    assert sm.can_trade(is_reducing=False)[0] is True

    assert sm.transition(sm_mod.PortfolioState.HALTED, "kill")
    assert sm.can_trade(is_reducing=False)[0] is False
    assert sm.can_trade(is_reducing=True)[0] is True


def test_a3_simulated_broker_positive_qty_and_odd_lot_full_exit():
    broker_mod = _load_module("_test_broker_a3", "trading/broker.py")
    broker = broker_mod.SimulatedBroker(initial_cash=1_000_000.0)
    broker.connect()

    # Zero and negative quantities must be rejected
    for bad_qty in (0, -100):
        res = broker.place_order(
            broker_mod.Order(code="600519", side=broker_mod.OrderSide.BUY, quantity=bad_qty, price=10.0)
        )
        assert res.status == broker_mod.OrderStatus.REJECTED

    # Odd-lot full liquidation (e.g. after 10-for-3 stock dividend -> 130 shares) must succeed
    broker._positions["600519"] = broker_mod.Position(
        code="600519", quantity=130, available=130, avg_cost=10.0,
    )
    res_sell = broker.place_order(
        broker_mod.Order(code="600519", side=broker_mod.OrderSide.SELL, quantity=130, price=10.0)
    )
    assert res_sell.status == broker_mod.OrderStatus.FILLED
    assert "600519" not in broker._positions


def test_a4_store_foreign_keys_transaction_and_close(tmp_path):
    store_mod = _load_module(
        "_test_store_a4", "packages/quant_core/src/quant_core/store.py"
    )
    db_path = tmp_path / "test_a4.db"
    store = store_mod.Store(db_path=str(db_path), enforce_foreign_keys=True)
    try:
        conn = store._get_connection()
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk == 1

        # Explicit BEGIN IMMEDIATE transaction rolls back atomically on error
        with pytest.raises(RuntimeError):
            with store.transaction() as tx:
                tx.execute(
                    "INSERT INTO events (event_id, topic, data, source, timestamp, created_at, tenant_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("evt_atomic_1", "test.atomic", "{}", "unit", "2026-12-24T17:00:00", "2026-12-24T17:00:00", "default"),
                )
                raise RuntimeError("abort")
        row = store._get_connection().execute(
            "SELECT * FROM events WHERE topic = 'test.atomic'"
        ).fetchone()
        assert row is None
    finally:
        store.close()
    assert len(store._all_conns) == 0


def test_a4_event_bus_no_head_of_line_blocking_and_isolated_retry():
    eb = _load_module("_test_eb_a4", "core/event_bus_v2.py")

    async def _run():
        bus = eb.AsyncEventBus(default_queue_size=1)
        fast_received = []
        slow_gate = asyncio.Event()

        async def slow_handler(event):
            await slow_gate.wait()

        async def fast_handler(event):
            fast_received.append(event.data["seq"])

        bus.subscribe("risk.*", slow_handler, name="slow")
        bus.subscribe("risk.*", fast_handler, name="fast")
        await bus.start()
        try:
            # Fill slow_handler's queue (size=1) + 1 in flight
            await bus.publish_async("risk.alert", {"seq": 1})
            await asyncio.sleep(0.02)
            await bus.publish_async("risk.alert", {"seq": 2})
            # Third publish: slow queue is full, but fast_handler MUST receive seq=3
            # immediately without waiting for slow_handler!
            pub_task = asyncio.create_task(bus.publish_async("risk.alert", {"seq": 3}))
            await asyncio.sleep(0.05)
            assert 3 in fast_received
            slow_gate.set()
            await pub_task
        finally:
            await bus.stop()

    asyncio.run(_run())


def test_a5_alpha_combination_preserves_all_nan_assets():
    comb = _load_module("_test_comb_a5", "alpha/combination.py")
    dates = pd.bdate_range("2026-01-02", periods=3)
    f1 = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0], "B": [np.nan, np.nan, np.nan], "C": [np.nan, 1.0, 2.0]},
        index=dates,
    )
    f2 = pd.DataFrame(
        {"A": [2.0, 1.0, 0.0], "B": [np.nan, np.nan, np.nan], "C": [1.0, np.nan, 1.0]},
        index=dates,
    )
    combined = comb._weighted_sum({"f1": f1, "f2": f2}, {"f1": 0.5, "f2": 0.5})
    # Asset B has NaN across ALL factors -> MUST stay NaN (never 0.0!)
    assert combined["B"].isna().all()
    # Asset C has partial coverage -> missing factor treated as 0 (neutral), not NaN
    assert combined["C"].notna().all()
    assert combined.loc[dates[0], "C"] == pytest.approx(0.5)
