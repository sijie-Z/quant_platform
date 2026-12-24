"""WP-4 guards: config align, walkforward/sweep wiring, baostock session and
monitor industry classification.

Covers the behaviour changes that are easy to regress silently:

* ``/api/walkforward`` must forward the configured impact model and the R8
  cost-aware optimizer knobs to the ``CostModel`` / ``PortfolioConstraints``
  it builds for the validator (previously it dropped them, so OOS folds ran
  with engine defaults).
* ``/api/sweep`` must pass the loaded config into ``_compute_factors`` (the
  call used to omit it, silently computing every registered factor instead of
  the configured set).
* The baostock endpoints share one module-global login session: every query
  must hold ``_baostock_lock`` and log out in a ``finally``.
* ``/api/monitor/risk-overview`` must use the real industry classification
  from the local baostock cache when available, and label the code-prefix
  board fallback explicitly instead of presenting boards as industries.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException

import quant_platform.api.monitor as monitor
import quant_platform.api.routes as routes
from quant_platform.utils.config import load_config
from tests.test_api.research_helpers import make_context


# ---------------------------------------------------------------------------
# Walk-forward: impact model + R8 constraints reach the validator
# ---------------------------------------------------------------------------


class TestWalkforwardForwardsCostAndConstraints:
    def _context(self):
        index = pd.bdate_range("2024-01-01", periods=60)
        assets = [f"{i:06d}.SZ" for i in range(8)]
        prices = pd.DataFrame(100.0, index=index, columns=assets)
        returns = prices.pct_change(fill_method=None).fillna(0.0)
        factors = {"momentum": prices.pct_change(fill_method=None).fillna(0.0)}
        config = load_config(raw={
            "costs": {"impact_model": "square_root"},
            "portfolio": {"constraints": {
                "transaction_cost_bps": 12.5,
                "turnover_penalty": 0.25,
                "max_participation": 0.20,
            }},
        })
        return make_context(prices, returns, factors, config=config)

    def test_walkforward_forwards_impact_model_and_r8_constraints(
        self, monkeypatch,
    ):
        import quant_platform.backtest.walkforward as wf_module

        captured: dict = {}

        class _FakeValidator:
            def __init__(self, **kwargs):
                captured["init"] = kwargs

            def run(self, **kwargs):
                captured["run"] = kwargs
                return {
                    "oos_returns": pd.Series(
                        [0.0, 0.0], index=kwargs["prices"].index[:2],
                    ),
                    "fold_metrics": [],
                    "stability": {},
                    "aggregate_metrics": {},
                }

        monkeypatch.setattr(wf_module, "WalkForwardValidator", _FakeValidator)
        context = self._context()

        out = routes._run_walkforward(
            context,
            {"train_period": 21, "test_period": 5, "mode": "rolling", "folds": None},
        )

        assert out["available"] is not False
        run_kwargs = captured["run"]
        # CostModel stores the selected scalar impact model name.
        assert run_kwargs["cost_model"]._impact_model_name == "square_root"
        constraints = run_kwargs["constraints"]
        assert constraints.transaction_cost_bps == pytest.approx(12.5)
        assert constraints.turnover_penalty == pytest.approx(0.25)
        assert constraints.max_participation == pytest.approx(0.20)


# ---------------------------------------------------------------------------
# Sweep: config reaches _compute_factors
# ---------------------------------------------------------------------------


class TestSweepPassesConfigToFactorComputation:
    def test_sweep_forwards_config(self, monkeypatch):
        from quant_platform.api.schemas import SweepRequest

        seen: dict = {}

        def fake_load_data(config, **kwargs):
            return (None, None, None, None, None, None)

        def fake_compute_factors(prices, returns, financials, metadata, turnover=None,
                                 config=None, return_raw=False):
            seen["config"] = config
            return ({}, {}, {}, None)

        def fake_backtest(config, signal, prices, returns, benchmark,
                          sector_map, financials, **kwargs):
            return {"summary": {"sharpe_ratio": 0.5, "annual_return": 0.1,
                                "max_drawdown": -0.05, "sortino_ratio": 0.7,
                                "win_rate": 0.5},
                    "daily_returns": None}

        monkeypatch.setattr(routes, "_load_data", fake_load_data)
        monkeypatch.setattr(routes, "_compute_factors", fake_compute_factors)
        monkeypatch.setattr(routes, "_generate_signal", lambda *a, **k: None)
        monkeypatch.setattr(routes, "_run_backtest", fake_backtest)

        req = SweepRequest(
            optimizers=["equal_weight"],
            frequencies=["monthly"],
            n_stocks_list=[60],
        )
        result = routes._run_sweep(req)

        assert seen["config"] is not None
        assert seen["config"].universe.n_stocks == 60
        assert result.table and result.table[0]["Sharpe"] == 0.5


# ---------------------------------------------------------------------------
# Baostock: shared lock + logout in finally
# ---------------------------------------------------------------------------


def _install_fake_baostock(monkeypatch, *, query=None, login_error="0"):
    events: list[str] = []
    fake_bs = types.ModuleType("baostock")

    def fake_login():
        events.append("login")
        assert routes._baostock_lock.locked(), "login must run under the lock"
        return SimpleNamespace(error_code=login_error, error_msg="")

    def fake_logout():
        events.append("logout")
        assert routes._baostock_lock.locked(), "logout must run under the lock"

    fake_bs.login = fake_login
    fake_bs.logout = fake_logout
    if query is not None:
        def guarded_query(*args, **kwargs):
            events.append("query")
            assert routes._baostock_lock.locked(), "query must run under the lock"
            return query(*args, **kwargs)
        fake_bs.query_history_k_data_plus = guarded_query
    monkeypatch.setitem(sys.modules, "baostock", fake_bs)
    return events


class TestBaostockSessionHygiene:
    def test_health_logs_out_even_when_login_reports_error(self, monkeypatch):
        events = _install_fake_baostock(monkeypatch, login_error="1")

        data = routes.baostock_health()

        assert data["status"] == "error"
        assert events == ["login", "logout"]

    def test_health_logs_out_and_keeps_short_reason_when_login_raises(
        self, monkeypatch,
    ):
        events: list[str] = []
        fake_bs = types.ModuleType("baostock")

        def bad_login():
            raise RuntimeError("SECRETPATH /usr/lib/secret")

        def fake_logout():
            events.append("logout")

        fake_bs.login = bad_login
        fake_bs.logout = fake_logout
        monkeypatch.setitem(sys.modules, "baostock", fake_bs)

        data = routes.baostock_health()

        assert data["status"] == "error"
        assert data["code"] == "baostock_unavailable"
        assert "SECRETPATH" not in str(data)
        assert events == ["logout"]

    def test_stock_quote_logs_out_when_the_query_raises(self, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("socket closed")

        events = _install_fake_baostock(monkeypatch, query=boom)

        with pytest.raises(HTTPException) as exc_info:
            routes.get_stock_realtime("600519")

        assert exc_info.value.status_code == 500
        assert events == ["login", "query", "logout"]

    def test_stock_quote_logs_out_and_parses_rows(self, monkeypatch):
        class _RS:
            error_code = "0"

            def __init__(self, rows):
                self._rows = rows
                self._idx = -1

            def next(self):
                self._idx += 1
                return self._idx < len(self._rows)

            def get_row_data(self):
                return self._rows[self._idx]

        events = _install_fake_baostock(
            monkeypatch,
            query=lambda *a, **k: _RS([["2026-12-24", "1", "2", "0.5", "10.5",
                                        "10.0", "1000", "10500", "5.0"]]),
        )

        out = routes.get_stock_realtime("600519")

        assert out["close"] == 10.5
        assert out["price_basis"] == "raw"
        assert events == ["login", "query", "logout"]


# ---------------------------------------------------------------------------
# Monitor: real industry classification with labelled board fallback
# ---------------------------------------------------------------------------


class TestMonitorIndustryClassification:
    def test_normalize_stock_code(self):
        assert monitor._normalize_stock_code("600519") == "600519"
        assert monitor._normalize_stock_code("600519.SH") == "600519"
        assert monitor._normalize_stock_code("sh.600519") == "600519"
        assert monitor._normalize_stock_code("000001") == "000001"
        assert monitor._normalize_stock_code(1) == "000001"
        assert monitor._normalize_stock_code("") == ""

    def test_load_industry_map_reads_newest_cache_and_skips_unknown(
        self, monkeypatch, tmp_path,
    ):
        old = pd.DataFrame({"industry": ["C15"]}, index=pd.Index(["600519"], name="code"))
        old.to_parquet(tmp_path / "industry_map.parquet")
        new = pd.DataFrame(
            {"industry": ["C15", "Unknown", "J66"]},
            index=pd.Index(["600519", "600001", "000001"], name="code"),
        )
        new.to_parquet(tmp_path / "industry_map_v6-s5.parquet")
        monkeypatch.setattr(monitor, "_INDUSTRY_CACHE_DIR", tmp_path)

        mapping = monitor._load_industry_map()

        assert mapping == {"600519": "C15", "000001": "J66"}

    def test_load_industry_map_returns_empty_without_cache(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setattr(monitor, "_INDUSTRY_CACHE_DIR", tmp_path / "missing")
        assert monitor._load_industry_map() == {}

    @staticmethod
    def _store(positions):
        class _Store:
            def get_positions(self):
                return positions

            def get_pnl_history(self, days=60):
                return []

        return _Store()

    def test_risk_overview_uses_real_industry_when_available(self, monkeypatch):
        monkeypatch.setattr(monitor, "_core_risk", None)
        monkeypatch.setattr(monitor, "_core_bus", None)
        monkeypatch.setattr(monitor, "_core_store", self._store([
            {"code": "600519.SH", "market_value": 75.0},
            {"code": "000001", "market_value": 25.0},
        ]))
        monkeypatch.setattr(
            monitor, "_load_industry_map",
            lambda: {"600519": "C15", "000001": "J66"},
        )

        result = monitor._compute_risk_overview()

        assert result.sector_concentration_basis == "industry"
        assert result.sector_concentration == {"C15": 0.75, "J66": 0.25}

    def test_risk_overview_labels_board_fallback_when_cache_missing(
        self, monkeypatch,
    ):
        monkeypatch.setattr(monitor, "_core_risk", None)
        monkeypatch.setattr(monitor, "_core_bus", None)
        monkeypatch.setattr(monitor, "_core_store", self._store([
            {"code": "600519", "market_value": 75.0},
            {"code": "000001", "market_value": 25.0},
        ]))
        monkeypatch.setattr(monitor, "_load_industry_map", lambda: {})

        result = monitor._compute_risk_overview()

        assert result.sector_concentration_basis == "board"
        assert result.sector_concentration == {"沪市主板": 0.75, "深市主板": 0.25}

    def test_risk_overview_reports_unclassified_industry_code(self, monkeypatch):
        monkeypatch.setattr(monitor, "_core_risk", None)
        monkeypatch.setattr(monitor, "_core_bus", None)
        monkeypatch.setattr(monitor, "_core_store", self._store([
            {"code": "999999", "market_value": 100.0},
        ]))
        monkeypatch.setattr(monitor, "_load_industry_map", lambda: {"600519": "C15"})

        result = monitor._compute_risk_overview()

        assert result.sector_concentration_basis == "industry"
        assert result.sector_concentration == {monitor._UNCLASSIFIED_SECTOR: 1.0}
