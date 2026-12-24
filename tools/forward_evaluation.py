"""Pre-registered evaluation report for the forward paper experiment.

Implements docs/research/EVALUATION_SPEC_2026-11.md exactly:

- reads only the append-only nav.csv ledgers (never summary.json);
- recomputes every metric from daily returns with the frozen formulas
  (Sharpe with rf = 0 as the primary, rf = 3% secondary);
- rebuilds the ST-excluded investable equal-weight benchmark B1 from the
  merged panel closes and Baostock PIT ``isST`` (cached under .scratch),
  and reports the ledger's own ST-including column as B2.

Usage:
    python tools/forward_evaluation.py

Outputs .scratch/evaluation/report_<date>.json and prints the fixed table.
Interim (3-month) runs are diagnostic only; the script makes no decision.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs" / "research" / "paper_track"
MERGED = ROOT / ".scratch" / "orchestrate" / "merged_wide.parquet"
ST_CACHE = ROOT / ".scratch" / "baostock" / "is_st_panel.parquet"
OUT = ROOT / ".scratch" / "evaluation"
START = pd.Timestamp("2026-10-26")
CAPITAL = 2_000_000.0
DECISION_DATE = pd.Timestamp("2027-04-30")
MIN_DECISION_DAYS = 120

STRATEGIES = {
    "turnover": BASE / "forward_2026_turnover" / "nav.csv",
    "ep_turnover": BASE / "forward_2026" / "nav.csv",
}


def load_nav(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    if frame["date"].duplicated().any():
        duplicated = frame.loc[frame["date"].duplicated(), "date"].dt.strftime("%Y-%m-%d").tolist()
        raise RuntimeError(f"duplicate ledger dates in {path.name}: {duplicated[:10]}")
    frame = frame.set_index("date").sort_index()
    frame = frame[frame.index >= START]
    return frame


def newey_west_se(returns: pd.Series) -> tuple[float, int]:
    """Newey-West HAC standard error of the mean daily return.

    Uses the standard ``1/n`` autocovariance denominator required for the
    Bartlett kernel to guarantee a positive semi-definite long-run variance.
    """
    r = returns.to_numpy(dtype=float)
    n = len(r)
    if n == 0:
        return 0.0, 0
    lags = max(0, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    mu = float(r.mean())
    centered = r - mu
    variance = float(np.dot(centered, centered) / n)
    for k in range(1, lags + 1):
        weight = 1.0 - k / (lags + 1.0)
        gamma = float(np.dot(centered[k:], centered[:-k]) / n)
        variance += 2.0 * weight * gamma
    return float(np.sqrt(max(variance, 0.0) / n)), lags


def metrics(nav: pd.Series) -> dict:
    if nav.empty or not np.isfinite(nav.astype(float)).all() or (nav <= 0).any():
        raise RuntimeError("NAV contains empty, non-finite, or non-positive values")
    returns = nav.pct_change()
    returns.iloc[0] = nav.iloc[0] / CAPITAL - 1.0
    n = len(returns)
    cum = nav.iloc[-1] / CAPITAL - 1.0
    compounded = float((1.0 + returns).prod() - 1.0)
    if abs(compounded - cum) > 1e-9:
        raise RuntimeError(
            f"daily returns compound to {compounded}, not cumulative NAV {cum}"
        )
    ann = (1.0 + cum) ** (252.0 / n) - 1.0
    sd = float(returns.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        raise RuntimeError("daily returns have zero or non-finite volatility")
    vol = sd * np.sqrt(252.0)
    sharpe = float(np.sqrt(252.0) * returns.mean() / sd)
    sharpe_rf3 = float(np.sqrt(252.0) * (returns.mean() - 0.03 / 252.0) / sd)
    nav_path = pd.concat([
        pd.Series([CAPITAL], index=[nav.index[0] - pd.Timedelta(days=1)]), nav,
    ])
    drawdown = (nav_path / nav_path.cummax() - 1.0).min()
    # Lo (2002) for daily IID returns annualized by sqrt(252):
    #   SE(SR_daily) = sqrt((1 + 0.5 * SR_daily^2) / n)
    #   SE(SR_annual) = sqrt(252) * SE(SR_daily)
    #                 = sqrt(252 * (1 + 0.5 * SR_annual^2 / 252) / n)
    #                 = sqrt((1 + SR_annual^2 / 504) / T),  T = n / 252.
    sr_daily = sharpe / np.sqrt(252.0)
    se = float(np.sqrt(252.0 * (1.0 + 0.5 * sr_daily ** 2) / n))
    se_hac_mu, hac_lags = newey_west_se(returns)
    se_hac = float(np.sqrt((np.sqrt(252.0) * se_hac_mu / sd) ** 2 + 0.5 * (sharpe ** 2) / n))
    return {
        "n_days": int(n),
        "cum_return": float(cum),
        "annualized_return": float(ann),
        "annualized_vol": float(vol),
        "sharpe_rf0": sharpe,
        "sharpe_rf3": sharpe_rf3,
        "sharpe_95ci": [float(sharpe - 1.96 * se), float(sharpe + 1.96 * se)],
        "sharpe_95ci_hac": [float(sharpe - 1.96 * se_hac), float(sharpe + 1.96 * se_hac)],
        "hac_lags": int(hac_lags),
        "ac1": float(returns.autocorr(1)) if n > 2 else None,
        "max_drawdown": float(drawdown),
        "daily_returns": returns,
    }


def st_panel(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """PIT isST per asset/date from Baostock, cached once."""
    if ST_CACHE.is_file():
        cached = pd.read_parquet(ST_CACHE)
        cached["date"] = pd.to_datetime(cached["date"]).dt.normalize()
        cached_start = cached["date"].min()
        cached_end = cached["date"].max()
        # PIT ST data must cover the actual evaluation end. A recent but
        # incomplete cache is not acceptable for the formal benchmark.
        if cached_start <= start and cached_end >= end:
            return cached
    import baostock as bs

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"baostock login failed: {login.error_msg}")
    if MERGED.is_file():
        merged_assets = pd.read_parquet(MERGED, columns=["close"]).index.get_level_values("asset").unique()
        assets = sorted(str(code).zfill(6) for code in merged_assets)
    else:
        assets = sorted(p.stem for p in (ROOT / ".scratch" / "wide_sina_2026" / "stocks").glob("*.parquet"))
    rows = []
    try:
        for index, code in enumerate(assets, 1):
            market = "sh" if code.startswith("6") else "sz"
            rs = bs.query_history_k_data_plus(
                f"{market}.{code}", "date,isST",
                start_date=start.strftime("%Y-%m-%d"),
                end_date=end.strftime("%Y-%m-%d"), frequency="d",
            )
            if rs.error_code != "0":
                raise RuntimeError(
                    f"baostock query failed for {market}.{code}: {rs.error_code} {rs.error_msg}"
                )
            while rs.next():
                date, is_st = rs.get_row_data()
                rows.append((pd.Timestamp(date), code, is_st == "1"))
            if index % 50 == 0:
                print(f"st panel [{index}/{len(assets)}]", flush=True)
    finally:
        bs.logout()
    panel = pd.DataFrame(rows, columns=["date", "asset", "is_st"])
    ST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = ST_CACHE.with_name(ST_CACHE.name + ".tmp")
    panel.to_parquet(tmp)
    tmp.replace(ST_CACHE)
    return panel


def b1_returns(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """ST-excluded equal-weight daily returns of the pooled universe.

    Returns use the same usable-observation rule as the ledger benchmark
    (B2): a name counts only on sessions where it actually traded (positive
    close, finite pct_chg, positive volume). A suspended name has no
    observation that day and is excluded from the cross-section. Before the
    2026-12-15 fix this used ``closes.pct_change()`` whose default pad fill
    turned a suspension into a 0% constituent and required a PIT ST row for
    a day Baostock does not report.
    """
    panel = pd.read_parquet(MERGED).reset_index()
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.loc[
        (panel["date"] >= start - pd.Timedelta(days=10))
        & (panel["date"] <= end)
    ]
    observed = (
        panel["close"].notna() & np.isfinite(panel["close"]) & (panel["close"] > 0)
        & panel["pct_chg"].notna() & np.isfinite(panel["pct_chg"])
        & panel["volume"].notna() & np.isfinite(panel["volume"]) & (panel["volume"] > 0)
    )
    frame = pd.DataFrame({
        "date": panel["date"],
        "asset": panel["asset"],
        "ret": (panel["pct_chg"] / 100.0).where(observed),
    })
    returns = frame.pivot_table(
        index="date", columns="asset", values="ret", aggfunc="first",
    ).sort_index()
    returns = returns.loc[returns.index >= start]
    st = st_panel(start, end).pivot_table(index="date", columns="asset", values="is_st")
    st = st.reindex(index=returns.index, columns=returns.columns)
    missing = returns.notna() & st.isna()
    if missing.to_numpy().any():
        rows, cols = np.where(missing.to_numpy())
        examples = [
            f"{returns.index[row].date()}:{returns.columns[col]}"
            for row, col in zip(rows[:10], cols[:10])
        ]
        raise RuntimeError(
            f"PIT ST mask missing for {int(missing.to_numpy().sum())} "
            f"tradable asset-days; examples={examples}"
        )
    investable = returns.where(~st.fillna(False).astype(bool))
    return investable.mean(axis=1).dropna()


def align_b1_returns(b1: pd.Series, ledger_dates: pd.DatetimeIndex) -> pd.Series:
    """Align B1 to the ledger window; inception-day return is zero.

    The strategy starts at the 2026-10-26 execution close. The raw B1
    pct_change on that date measures 10-23-close to 10-26-close, a period
    before the paper book existed, so it must not enter the comparison.
    """
    aligned = b1.reindex(ledger_dates)
    if aligned.isna().any() or len(aligned) != len(ledger_dates):
        missing = ledger_dates[aligned.isna()]
        raise RuntimeError(
            "B1 does not cover every strategy ledger date; "
            f"missing={list(missing.strftime('%Y-%m-%d'))[:10]}"
        )
    if len(aligned):
        aligned.iloc[0] = 0.0
    return aligned


def decision_window_end(end: pd.Timestamp) -> pd.Timestamp:
    """The adjudication window is frozen at the pre-registered date."""
    return DECISION_DATE if end > DECISION_DATE else end


def expected_sessions(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    from quant_platform.utils.exchange_calendar import is_trading_day

    days = pd.date_range(start, end, freq="D")
    return pd.DatetimeIndex([day.normalize() for day in days
                             if is_trading_day(day.date())])


def file_digest(path: Path) -> str:
    if not path.is_file():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _ols_intercept_nw_se(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float, int]:
    """OLS alpha, beta and Newey-West HAC SE(alpha) via (X'X)^{-1} S (X'X)^{-1}."""
    n = len(y)
    lags = max(0, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    X = np.column_stack([np.ones(n, dtype=float), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    resid = y - (alpha + beta * x)
    scores = X * resid[:, None]
    meat = scores.T @ scores
    for k in range(1, lags + 1):
        weight = 1.0 - k / (lags + 1.0)
        gamma_k = scores[k:].T @ scores[:-k]
        meat += weight * (gamma_k + gamma_k.T)
    xtx_inv = np.linalg.pinv(X.T @ X)
    cov = xtx_inv @ meat @ xtx_inv
    df_scale = float(n / (n - 2)) if n > 2 else 1.0
    var_alpha = max(float(cov[0, 0]) * df_scale, 0.0)
    return alpha, beta, float(np.sqrt(var_alpha)), lags


def attribution_diagnostic(strategy_returns: pd.Series,
                           bench_returns: pd.Series) -> dict:
    """Pre-registered defensive-tilt vs alpha attribution (spec §10, 2026-11-16).

    Regresses the strategy itself on the benchmark using OLS with Newey-West
    HAC standard errors for the intercept (accounting for beta estimation
    uncertainty). Any alpha claim requires beta < 0.8 AND NW t(alpha) >= 1.5
    AND positive beta-adjusted excess; otherwise the record reads
    "consistent with defensive tilt; alpha unproven".
    """
    frame = pd.DataFrame({"strategy": strategy_returns, "bench": bench_returns}).dropna()
    bench = frame["bench"]
    strategy = frame["strategy"]
    alpha_daily, beta, se_alpha, hac_lags = _ols_intercept_nw_se(
        strategy.to_numpy(dtype=float), bench.to_numpy(dtype=float),
    )
    if se_alpha > 0:
        t_alpha: float | None = float(alpha_daily / se_alpha)
    elif abs(alpha_daily) > 1e-12:
        # Zero-residual deterministic edge case (e.g., synthetic constant alpha test).
        t_alpha = float(np.sign(alpha_daily) * 1e6)
    else:
        t_alpha = None
    alpha_annual = (1.0 + alpha_daily) ** 252.0 - 1.0
    up = bench > 0
    down = bench < 0
    up_capture = (
        float(strategy[up].mean() / bench[up].mean())
        if up.any() and bench[up].mean() != 0 else None
    )
    down_capture = (
        float(strategy[down].mean() / bench[down].mean())
        if down.any() and bench[down].mean() != 0 else None
    )
    beta_adjusted_excess = float((strategy - beta * bench).sum())
    alpha_claim = (
        beta < 0.8
        and t_alpha is not None and t_alpha >= 1.5
        and beta_adjusted_excess > 0
    )
    return {
        "beta_vs_b1": beta,
        "alpha_annualized_hac": alpha_annual,
        "alpha_t_stat_hac": t_alpha,
        "alpha_se_daily_hac": se_alpha,
        "alpha_hac_lags": int(hac_lags),
        "up_capture_vs_b1": up_capture,
        "down_capture_vs_b1": down_capture,
        "beta_adjusted_cum_excess": beta_adjusted_excess,
        "alpha_claim_allowed": bool(alpha_claim),
        "interpretation": ("alpha claim permitted" if alpha_claim
                           else "consistent with defensive tilt; alpha unproven"),
    }


def robustness_diagnostic(strategy_returns: pd.Series,
                          bench_returns: pd.Series,
                          top_k: int = 3) -> dict:
    """Pre-registered robustness gate (spec §12 Gate 3, 2026-12-15).

    Drops the ``top_k`` sessions with the largest single-day excess return
    ``r_strategy - r_b1`` and checks whether the remaining cumulative excess
    stays positive. Primary criterion uses arithmetic sum ``sum(r - b1)``
    (matching §12's stricter pre-registered table); geometric compounded
    excess is reported alongside for transparency.
    """
    frame = pd.DataFrame({"strategy": strategy_returns, "bench": bench_returns}).dropna()
    daily_excess = frame["strategy"] - frame["bench"]
    k = min(int(top_k), max(len(frame) - 1, 0))
    top_dates = daily_excess.nlargest(k).index
    remaining = frame.drop(index=top_dates)
    rem_arith = float((remaining["strategy"] - remaining["bench"]).sum())
    rem_geom = float(
        ((1.0 + remaining["strategy"]).prod() - 1.0)
        - ((1.0 + remaining["bench"]).prod() - 1.0)
    )
    total_arith = float(daily_excess.sum())
    top_sum = float(daily_excess.loc[top_dates].sum()) if k > 0 else 0.0
    return {
        "top_k_excluded": int(k),
        "excluded_dates": [
            {"date": d.strftime("%Y-%m-%d"), "daily_excess": float(daily_excess.loc[d])}
            for d in top_dates
        ],
        "top_k_excess_share": (float(top_sum / total_arith) if abs(total_arith) > 1e-12 else None),
        "remaining_cum_excess_arithmetic": rem_arith,
        "remaining_cum_excess_geometric": rem_geom,
        "pass": bool(rem_arith > 0.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args()

    end_candidates = [load_nav(p).index.max() for p in STRATEGIES.values() if p.is_file()]
    if len(end_candidates) != len(STRATEGIES) or not end_candidates:
        raise RuntimeError("both strategy nav.csv files are required")
    if len(set(end_candidates)) != 1:
        raise RuntimeError(f"strategy ledgers do not share a common end date: {end_candidates}")
    end = decision_window_end(end_candidates[0])
    expected = expected_sessions(START, end)
    for name, path in STRATEGIES.items():
        actual = load_nav(path).index
        actual = actual[actual <= end]
        if not actual.equals(expected):
            missing = expected.difference(actual)
            unexpected = actual.difference(expected)
            raise RuntimeError(
                f"{name} ledger dates do not match exchange sessions; "
                f"missing={list(missing.strftime('%Y-%m-%d'))[:10]}, "
                f"unexpected={list(unexpected.strftime('%Y-%m-%d'))[:10]}"
            )
    b1 = b1_returns(START, end)
    if b1.empty:
        raise RuntimeError("B1 (ST-excluded investable equal-weight) is empty")
    print(f"B1 rebuilt: {len(b1)} sessions", flush=True)

    report = {"generated_at": dt.datetime.now().isoformat(timespec="seconds"),
              "window": f"{START.date()}..{end.date()}",
              "input_digests": {
                  "merged_panel": file_digest(MERGED),
                  "pit_st_cache": file_digest(ST_CACHE),
                  "spec": file_digest(ROOT / "docs" / "research" / "EVALUATION_SPEC_2026-11.md"),
                  "evaluator": file_digest(Path(__file__).resolve()),
                  "exchange_calendar": file_digest(ROOT / "utils" / "exchange_calendar.py"),
                  "ledgers": {name: file_digest(path) for name, path in STRATEGIES.items()},
              },
              "strategies": {}}
    for name, path in STRATEGIES.items():
        nav = load_nav(path)
        nav = nav.loc[nav.index <= end]
        if nav.empty or nav.index.max() != end:
            raise RuntimeError(f"{name} nav.csv does not cover the common end date {end.date()}")
        metrics_result = metrics(nav["nav"])
        if not all(np.isfinite(metrics_result[key]) for key in (
                "cum_return", "annualized_return", "annualized_vol",
                "sharpe_rf0", "sharpe_rf3", "max_drawdown")):
            raise RuntimeError(f"{name} metrics contain non-finite values")
        if metrics_result["n_days"] != len(expected):
            raise RuntimeError(f"{name} has unexpected sample size")
        bench_b2 = nav["benchmark_daily_return"].astype(float).copy()
        if not np.isfinite(bench_b2.to_numpy()).all():
            raise RuntimeError(f"B2 has non-finite daily returns for {name}")
        if abs(float(bench_b2.iloc[0])) > 1e-9:
            raise RuntimeError(
                f"B2 inception-day return must be 0 for {name}; "
                f"got {bench_b2.iloc[0]}"
            )
        bench_b2.iloc[0] = 0.0
        b2_cum = float((1.0 + bench_b2).prod() - 1.0)
        aligned = align_b1_returns(b1, nav.index)
        b1_cum = float((1.0 + aligned).prod() - 1.0)
        excess = {
            "b1_st_excluded_investable_ew": metrics_result["cum_return"] - b1_cum,
            "b2_st_including_ew": metrics_result["cum_return"] - b2_cum,
        }
        daily_returns = metrics_result.pop("daily_returns")
        metrics_result.update({"excess": excess,
                               "cum_costs": float(nav["costs_paid"].sum()),
                               "rebalances": int((nav["turnover"] > 0).sum()),
                               "b1_cum": b1_cum, "b2_cum": b2_cum})
        report["strategies"][name] = metrics_result
        report.setdefault("daily_series", {})[name] = [
            {
                "date": date.strftime("%Y-%m-%d"),
                "nav": float(nav.at[date, "nav"]),
                "strategy_return": float(daily_returns.loc[date]),
                "b1_st_excluded_ew_return": float(aligned.loc[date]),
                "b2_st_including_ew_return": float(bench_b2.loc[date]),
            }
            for date in nav.index
        ]
        print(json.dumps({name: metrics_result}, ensure_ascii=False, indent=2))

    strategy_names = list(STRATEGIES)
    daily_matrix = pd.DataFrame({
        name: [row["strategy_return"] for row in report["daily_series"][name]]
        for name in strategy_names
    })
    correlation = float(daily_matrix[strategy_names[0]].corr(daily_matrix[strategy_names[1]]))
    joint_required = correlation > 0.9
    decision_eligible = end >= DECISION_DATE and len(expected) >= MIN_DECISION_DAYS
    individual_pass = {
        name: (values["sharpe_rf0"] >= 0.2
               and values["excess"]["b1_st_excluded_investable_ew"] > 0
               and values["excess"]["b2_st_including_ew"] > 0)
        for name, values in report["strategies"].items()
    }
    report["cross_strategy"] = {
        "daily_return_correlation": correlation,
        "joint_rule_required": joint_required,
        "decision_eligible": decision_eligible,
        "individual_pass_diagnostic": individual_pass,
        "joint_pass": (all(individual_pass.values()) if joint_required else None),
    }
    # Pre-registered attribution diagnostic (§10) and robustness / four-gate
    # evaluation (§12, 2026-12-15).
    report["tilt_attribution"] = {}
    report["robustness"] = {}
    four_gates_per_strategy = {}
    for name in STRATEGIES:
        strategy_returns = pd.Series({
            pd.Timestamp(row["date"]): row["strategy_return"]
            for row in report["daily_series"][name]
        })
        bench_returns = pd.Series({
            pd.Timestamp(row["date"]): row["b1_st_excluded_ew_return"]
            for row in report["daily_series"][name]
        })
        attr = attribution_diagnostic(strategy_returns, bench_returns)
        rob = robustness_diagnostic(strategy_returns, bench_returns, top_k=3)
        report["tilt_attribution"][name] = attr
        report["robustness"][name] = rob
        gate1 = bool(individual_pass[name])
        gate2 = bool(attr["alpha_claim_allowed"])
        gate3 = bool(rob["pass"])
        four_gates_per_strategy[name] = {
            "gate1_direction": gate1,
            "gate2_attribution": gate2,
            "gate3_robustness": gate3,
            "gate4_execution": "not_started",
            "paper_gates_1_to_3_pass": bool(gate1 and gate2 and gate3),
        }
    report["four_gates"] = {
        "decision_eligible": decision_eligible,
        "joint_rule_required": joint_required,
        "per_strategy": four_gates_per_strategy,
        "joint_paper_gates_1_to_3_pass": (
            all(v["paper_gates_1_to_3_pass"] for v in four_gates_per_strategy.values())
            if joint_required else None
        ),
    }
    report["disclaimer"] = (
        "通过门槛 ≠ 证明有效。报告同时输出 Lo (2002) IID 近似与 Newey-West HAC 区间；"
        "3个月节点仅诊断，不授权提前终止或调参；进入小资金试点须满足 §12 四关全部要求。"
    )

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"report_{dt.date.today():%Y%m%d}.json"
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
    print(f"report written: {out_path.name} sha256[:16]={digest}")
    print("NOTE: interim (3-month) runs are diagnostic only; no decision is made by this script.")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
