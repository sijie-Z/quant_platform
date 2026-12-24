from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "forward_evaluation.py"


@pytest.fixture()
def evaluation():
    spec = importlib.util.spec_from_file_location("forward_evaluation_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_b1_alignment_excludes_pre_inception_return(evaluation):
    dates = pd.to_datetime(["2026-10-26", "2026-10-27", "2026-10-28"])
    raw_b1 = pd.Series([0.025, -0.01, 0.02], index=dates)
    aligned = evaluation.align_b1_returns(raw_b1, dates)
    assert aligned.tolist() == [0.0, -0.01, 0.02]
    assert (1.0 + aligned).prod() - 1.0 == pytest.approx(0.0098)


def test_b1_alignment_fails_when_a_ledger_date_is_missing(evaluation):
    dates = pd.to_datetime(["2026-10-26", "2026-10-27", "2026-10-28"])
    b1 = pd.Series([0.025, 0.02], index=dates[[0, 2]])
    with pytest.raises(RuntimeError, match="does not cover every"):
        evaluation.align_b1_returns(b1, dates)


def test_metrics_cumulative_matches_daily_compounding(evaluation):
    nav = pd.Series(
        [1_998_000.0, 2_003_000.0, 2_001_000.0],
        index=pd.to_datetime(["2026-10-26", "2026-10-27", "2026-10-28"]),
    )
    result = evaluation.metrics(nav)
    returns = result["daily_returns"]
    assert (1.0 + returns).prod() - 1.0 == pytest.approx(
        result["cum_return"], abs=1e-12,
    )
    # Initial capital is the first drawdown peak, so a first-day loss counts.
    first_day_only_loss = evaluation.metrics(pd.Series(
        [1_990_000.0, 1_990_000.0],
        index=pd.to_datetime(["2026-10-26", "2026-10-27"]),
    ))
    assert first_day_only_loss["max_drawdown"] == pytest.approx(-0.005)


def test_metrics_rejects_non_finite_nav(evaluation):
    with pytest.raises(RuntimeError, match="non-finite"):
        evaluation.metrics(pd.Series(
            [2_000_000.0, float("nan")],
            index=pd.to_datetime(["2026-10-26", "2026-10-27"]),
        ))


def test_metrics_reports_hac_interval_and_autocorrelation(evaluation):
    returns = np.array([0.001, -0.002, 0.003, -0.001, 0.002, -0.003] * 4)
    nav = pd.Series(
        2_000_000.0 * np.cumprod(1.0 + returns),
        index=pd.bdate_range("2026-10-26", periods=len(returns)),
    )
    result = evaluation.metrics(nav)
    assert result["hac_lags"] >= 1
    assert np.isfinite(result["sharpe_95ci_hac"]).all()
    assert result["sharpe_95ci_hac"][0] < result["sharpe_rf0"] < result["sharpe_95ci_hac"][1]
    assert result["ac1"] is not None


def test_sharpe_ci_uses_lo_formula_with_years(evaluation):
    # Positive Sharpe series so the 0.5*SR_daily^2 term is non-zero and distinguishes
    # the corrected daily-annualized Lo (2002) formula from the old double-252 bug.
    returns = np.array([0.008, -0.002, 0.006, -0.001, 0.005, -0.003] * 8)
    nav = pd.Series(
        2_000_000.0 * np.cumprod(1.0 + returns),
        index=pd.bdate_range("2026-10-26", periods=len(returns)),
    )
    result = evaluation.metrics(nav)
    sr = result["sharpe_rf0"]
    n = result["n_days"]
    sr_daily = sr / np.sqrt(252.0)
    expected = np.sqrt(252.0 * (1.0 + 0.5 * sr_daily ** 2) / n)
    half_width = (result["sharpe_95ci"][1] - result["sharpe_95ci"][0]) / 2
    assert half_width == pytest.approx(1.96 * expected, rel=1e-9)
    # Must NOT suffer from the old bug that squared annualized SR directly.
    buggy = np.sqrt(252.0 * (1.0 + 0.5 * sr ** 2) / n)
    assert abs(half_width - 1.96 * buggy) > 0.5


def test_robustness_diagnostic_excludes_top3_excess_days(evaluation):
    dates = pd.bdate_range("2026-10-26", periods=10)
    bench = pd.Series([0.0] * 10, index=dates)
    # 3 big positive days (+3% each) and 7 small negative days (-0.2% each):
    # total excess is positive, but excluding top-3 turns negative -> FAIL.
    strat = pd.Series([0.03, 0.03, 0.03] + [-0.002] * 7, index=dates)
    rob = evaluation.robustness_diagnostic(strat, bench, top_k=3)
    assert rob["top_k_excluded"] == 3
    assert len(rob["excluded_dates"]) == 3
    assert rob["remaining_cum_excess_arithmetic"] == pytest.approx(-0.014, abs=1e-9)
    assert rob["pass"] is False

    # If remaining days are positive (+0.2% each) -> PASS.
    strat_pass = pd.Series([0.03, 0.03, 0.03] + [0.002] * 7, index=dates)
    rob_pass = evaluation.robustness_diagnostic(strat_pass, bench, top_k=3)
    assert rob_pass["remaining_cum_excess_arithmetic"] == pytest.approx(0.014, abs=1e-9)
    assert rob_pass["pass"] is True


def test_metrics_rejects_zero_volatility(evaluation):
    flat = pd.Series(
        [2_000_000.0] * 5,
        index=pd.bdate_range("2026-10-26", periods=5),
    )
    with pytest.raises(RuntimeError, match="zero or non-finite volatility"):
        evaluation.metrics(flat)


def test_st_cache_requires_coverage_through_evaluation_end(
    evaluation, tmp_path, monkeypatch,
):
    cache = tmp_path / "st.parquet"
    pd.DataFrame({
        "date": pd.to_datetime(["2026-10-26", "2026-11-01"]),
        "asset": ["000001", "000001"],
        "is_st": [False, False],
    }).to_parquet(cache)
    monkeypatch.setattr(evaluation, "ST_CACHE", cache)
    import baostock as bs

    monkeypatch.setattr(bs, "login", lambda: type("R", (), {"error_code": "1", "error_msg": "offline"})())
    with pytest.raises(RuntimeError, match="login failed"):
        evaluation.st_panel(pd.Timestamp("2026-10-26"), pd.Timestamp("2026-11-12"))


def test_b1_rejects_missing_pit_st_observation(evaluation, tmp_path, monkeypatch):
    merged = tmp_path / "merged.parquet"
    pd.DataFrame({
        "date": pd.to_datetime([
            "2026-10-23", "2026-10-26", "2026-10-27",
            "2026-10-23", "2026-10-26", "2026-10-27",
        ]),
        "asset": ["000001", "000001", "000001", "000002", "000002", "000002"],
        "close": [100.0, 101.0, 102.0, 50.0, 51.0, 52.0],
        "pct_chg": [None, 1.0, 0.99, None, 2.0, 1.96],
        "volume": [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
    }).to_parquet(merged)
    st_cache = tmp_path / "st.parquet"
    pd.DataFrame({
        "date": pd.to_datetime(["2026-10-26", "2026-10-27"]),
        "asset": ["000001", "000001"],
        "is_st": [False, False],
    }).to_parquet(st_cache)
    monkeypatch.setattr(evaluation, "MERGED", merged)
    monkeypatch.setattr(evaluation, "ST_CACHE", st_cache)

    monkeypatch.setattr(
        evaluation, "st_panel",
        lambda start, end: pd.read_parquet(st_cache),
    )
    with pytest.raises(RuntimeError, match="PIT ST mask missing"):
        evaluation.b1_returns(pd.Timestamp("2026-10-26"), pd.Timestamp("2026-10-26"))



def test_attribution_diagnostic_flags_defensive_tilt(evaluation):
    # Strategy with beta 0.5 plus tiny noise: moves half as much as the
    # benchmark, no alpha. (Pure 0.5*bench leaves a zero residual, and a
    # zero-variance residual has no t-statistic by construction.)
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 5e-4, 30)
    noise = noise - noise.mean()  # zero-mean noise: alpha is exactly 0 up to beta estimation
    bench = pd.Series([0.01, -0.02, 0.015, -0.01, 0.005, -0.015] * 5,
                      index=pd.bdate_range("2026-10-26", periods=30))
    strategy = bench * 0.5 + pd.Series(noise, index=bench.index)
    result = evaluation.attribution_diagnostic(strategy, bench)
    assert result["beta_vs_b1"] == pytest.approx(0.5, abs=0.02)
    assert result["alpha_t_stat_hac"] is not None and abs(result["alpha_t_stat_hac"]) < 1.5
    assert result["alpha_claim_allowed"] is False
    assert "defensive tilt" in result["interpretation"]
    assert result["down_capture_vs_b1"] == pytest.approx(0.5, abs=0.05)


def test_attribution_diagnostic_permits_clear_alpha(evaluation):
    bench = pd.Series([0.01, -0.02, 0.015, -0.01, 0.005, -0.015] * 8,
                      index=pd.bdate_range("2026-10-26", periods=48))
    strategy = bench * 0.5 + 0.004  # strong positive active return, low beta
    result = evaluation.attribution_diagnostic(strategy, bench)
    assert result["beta_vs_b1"] == pytest.approx(0.5, abs=1e-6)
    assert result["alpha_t_stat_hac"] >= 1.5
    assert result["beta_adjusted_cum_excess"] > 0
    assert result["alpha_claim_allowed"] is True


def test_b1_excludes_suspended_names_from_cross_section(evaluation, tmp_path, monkeypatch):
    # 000002 has no bar on the second session (suspended). It must be excluded
    # from that day's cross-section, not counted as a padded 0% return.
    merged = tmp_path / "merged.parquet"
    pd.DataFrame({
        "date": pd.to_datetime(["2026-10-26", "2026-10-26", "2026-10-27"]),
        "asset": ["000001", "000002", "000001"],
        "close": [100.0, 50.0, 101.0],
        "pct_chg": [float("nan"), float("nan"), 1.0],
        "volume": [1000.0, 1000.0, 1000.0],
    }).to_parquet(merged)
    st_cache = tmp_path / "st.parquet"
    pd.DataFrame({
        "date": pd.to_datetime(["2026-10-26", "2026-10-27"]),
        "asset": ["000001", "000001"],
        "is_st": [False, False],
    }).to_parquet(st_cache)
    monkeypatch.setattr(evaluation, "MERGED", merged)
    monkeypatch.setattr(evaluation, "ST_CACHE", st_cache)
    monkeypatch.setattr(evaluation, "st_panel", lambda start, end: pd.read_parquet(st_cache))
    series = evaluation.b1_returns(pd.Timestamp("2026-10-26"), pd.Timestamp("2026-10-27"))
    assert series.loc[pd.Timestamp("2026-10-27")] == pytest.approx(0.01)


def test_decision_window_never_extends_past_the_pre_registered_date(evaluation):
    assert evaluation.decision_window_end(pd.Timestamp("2027-05-06")) == pd.Timestamp("2027-04-30")
    assert evaluation.decision_window_end(pd.Timestamp("2026-12-14")) == pd.Timestamp("2026-12-14")
