"""Technical factors for A-share multi-factor strategies.

Implements commonly used technical factors:
- Momentum (1M, 3M, 6M, 12M): cumulative return over lookback period
- Volatility (20d, 60d): daily return standard deviation
- Turnover (20d): average daily turnover rate
- RSI (14d): Relative Strength Index
- Amplitude (20d): average daily (high - low) / close
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_platform.factors.base import BaseFactor, FactorCategory
from quant_platform.factors.registry import get_registry
from quant_platform.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Momentum factors
# ---------------------------------------------------------------------------

class MomentumFactor(BaseFactor):
    """Cumulative return over a lookback period, skipping recent days.

    Standard momentum: return from (t - period - skip) to (t - skip).
    Skipping the most recent period avoids the short-term reversal effect.
    """

    category = FactorCategory.TECHNICAL

    def __init__(self, period: int = 63, name: str = "momentum", skip: int = 0):
        super().__init__({"period": period, "skip": skip})
        self._period = period
        self._skip = skip
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def compute(self, prices: pd.DataFrame, **kwargs) -> pd.DataFrame:
        from quant_platform.utils.numba_accelerator import HAS_NUMBA, momentum_factor_numba

        ret = prices.pct_change(fill_method=None)
        data = ret.shift(self._skip) if self._skip > 0 else ret

        if HAS_NUMBA and data.shape[1] >= 10:
            return momentum_factor_numba(data, self._period)
        return data.rolling(self._period).apply(lambda x: (1 + x).prod() - 1)


class Momentum1M(MomentumFactor):
    # The fixed-period subclasses must accept an override: the YAML ships
    # `params: {period: 21}` for every factor, and `cls(**params)` otherwise
    # raised TypeError and fell back to defaults silently.
    def __init__(self, period: int = 21):
        super().__init__(period=period, name="momentum_1m", skip=0)


class Momentum3M(MomentumFactor):
    def __init__(self, period: int = 63):
        super().__init__(period=period, name="momentum_3m", skip=0)


class Momentum6M(MomentumFactor):
    def __init__(self, period: int = 126):
        super().__init__(period=period, name="momentum_6m", skip=0)


class Momentum12M(MomentumFactor):
    def __init__(self, period: int = 252):
        super().__init__(period=period, name="momentum_12m", skip=21)


# ---------------------------------------------------------------------------
# Volatility factors
# ---------------------------------------------------------------------------

class VolatilityFactor(BaseFactor):
    """Historical volatility: standard deviation of daily returns."""

    category = FactorCategory.TECHNICAL

    def __init__(self, period: int = 20, name: str = "volatility"):
        super().__init__({"period": period})
        self._period = period
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def compute(self, prices: pd.DataFrame, **kwargs) -> pd.DataFrame:
        ret = prices.pct_change(fill_method=None)
        return ret.rolling(self._period).std()


class Volatility20D(VolatilityFactor):
    def __init__(self, period: int = 20):
        super().__init__(period=period, name="volatility_20d")


class Volatility60D(VolatilityFactor):
    def __init__(self, period: int = 60):
        super().__init__(period=period, name="volatility_60d")


# ---------------------------------------------------------------------------
# Turnover factor
# ---------------------------------------------------------------------------

class TurnoverFactor(BaseFactor):
    """Average daily turnover rate over lookback period.

    Turnover = volume / shares outstanding. High turnover may indicate
    investor attention or liquidity-driven mispricing.
    """

    category = FactorCategory.TECHNICAL

    def __init__(self, period: int = 20, name: str = "turnover_20d"):
        super().__init__({"period": period})
        self._period = period
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def compute(self, prices: pd.DataFrame, **kwargs) -> pd.DataFrame:
        turnover = kwargs.get("turnover")
        if turnover is None:
            # Returning a price SMA here used to make a cached run disagree
            # with an uncached one under the same config -- same inputs, a
            # different `turnover_20d`, because the cached path dropped the
            # real turnover. A price-level moving average is not turnover, and
            # naming it `turnover_20d` mislabels whatever the alpha pipeline
            # does with it. Refusing is the honest option.
            raise ValueError(
                "turnover_20d requires turnover data; the caller passed None. "
                "Substituting a price SMA would produce a value that is not "
                "turnover while keeping the factor's name."
            )
        return turnover.rolling(self._period).mean()


# ---------------------------------------------------------------------------
# RSI factor
# ---------------------------------------------------------------------------

class RSIFactor(BaseFactor):
    """Relative Strength Index (14-day).

    RSI = 100 - 100 / (1 + avg_gain / avg_loss)
    Values range 0-100. >70 is overbought, <30 is oversold.
    """

    category = FactorCategory.TECHNICAL

    def __init__(self, period: int = 14, name: str = "rsi_14d"):
        super().__init__({"period": period})
        self._period = period
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def compute(self, prices: pd.DataFrame, **kwargs) -> pd.DataFrame:
        delta = prices.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)

        avg_gain = gain.rolling(self._period).mean()
        avg_loss = loss.rolling(self._period).mean()

        # Avoid division by zero
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - 100 / (1 + rs)
        # A window with no losses is RSI 100, not undefined. Turning the
        # denominator into NaN silently removed strongly trending stocks from
        # the cross-section; flat windows are neutral (50).
        rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
        rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
        rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50.0)
        return rsi


# ---------------------------------------------------------------------------
# Amplitude factor
# ---------------------------------------------------------------------------

class AmplitudeFactor(BaseFactor):
    """Average daily amplitude: (high - low) / close."""

    category = FactorCategory.TECHNICAL

    def __init__(self, period: int = 20, name: str = "amplitude_20d"):
        super().__init__({"period": period})
        self._period = period
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def compute(self, prices: pd.DataFrame, **kwargs) -> pd.DataFrame:
        # prices here should be close prices. If we had high/low we'd use them.
        # For synthetic data compatibility, use daily return magnitude as proxy
        ret = prices.pct_change(fill_method=None).abs()
        return ret.rolling(self._period).mean()


# ---------------------------------------------------------------------------
# Efficiency Ratio factor  (inspired by KF Timing App)
# ---------------------------------------------------------------------------

class EfficiencyRatioFactor(BaseFactor):
    """Efficiency Ratio: trend quality measure from KF Timing App.

    ER = |return(period)| / sum(|daily_return|) over period

    Values in [0, 1]:
    - 1.0 = perfect trend (price goes straight up or down)
    - 0.0 = pure noise (price ends where it started, high total path)

    This measures "trend quality" vs our momentum factors which measure
    "trend magnitude". A high-ER stock has smooth persistent movement.
    A low-ER stock is choppy even if total return is similar.
    """

    category = FactorCategory.TECHNICAL

    def __init__(self, period: int = 20, name: str = "efficiency_ratio"):
        super().__init__({"period": period})
        self._period = period
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def compute(self, prices: pd.DataFrame, **kwargs) -> pd.DataFrame:
        log_prices = np.log(prices.clip(lower=1e-8))

        # Net direction over period
        direction = log_prices.diff(self._period).abs()

        # Total path length (sum of absolute daily differences)
        daily_diff = log_prices.diff().abs()
        volatility = daily_diff.rolling(self._period).sum()

        er = direction / volatility.replace(0, np.nan)
        return er.clip(0, 1)


# ---------------------------------------------------------------------------
# Breakout Ignition factor  (inspired by KF Timing App)
# ---------------------------------------------------------------------------

class BreakoutIgnitionFactor(BaseFactor):
    """Breakout Ignition: simultaneous return shock + volume shock.

    Signals stocks experiencing an abnormal price move accompanied by
    abnormal volume — classic breakout pattern.

    The factor is +1 (upside ignition) or -1 (downside ignition) when:
    1. Return z-score over past N days exceeds the threshold in either
       direction (return shock; the sign keeps the move's direction)
    2. Recent volume / average volume > threshold (volume shock)

    It is 0.0 when the history is available and no ignition occurs, and NaN
    while the return/volume windows are still warming up.
    """

    category = FactorCategory.TECHNICAL

    def __init__(
        self,
        return_window: int = 3,
        reference_window: int = 20,
        volume_short_window: int = 3,
        volume_long_window: int = 20,
        return_z_threshold: float = 1.5,
        volume_ratio_threshold: float = 1.5,
        name: str = "breakout_ignition",
    ):
        super().__init__({
            "return_window": return_window,
            "reference_window": reference_window,
            "volume_short_window": volume_short_window,
            "volume_long_window": volume_long_window,
            "return_z_threshold": return_z_threshold,
            "volume_ratio_threshold": volume_ratio_threshold,
        })
        self._ret_win = return_window
        self._ref_win = reference_window
        self._vol_short = volume_short_window
        self._vol_long = volume_long_window
        self._ret_z = return_z_threshold
        self._vol_ratio = volume_ratio_threshold
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def compute(self, prices: pd.DataFrame, **kwargs) -> pd.DataFrame:
        turnover_data = kwargs.get("turnover")
        volume: pd.DataFrame | None = None

        if turnover_data is not None:
            volume = turnover_data
        else:
            # Use price change magnitude as volume proxy
            volume = prices.pct_change(fill_method=None).abs()

        # Return shock: z-score of k-period return vs history.
        # Compounded return in log space: rolling.apply(lambda: prod) ran once
        # per asset per window (~42 s at the default panel size).
        ret = prices.pct_change(fill_method=None)
        k_ret = np.expm1(
            np.log1p(ret).rolling(
                self._ret_win, min_periods=self._ret_win,
            ).sum()
        )
        ref_mean = k_ret.rolling(self._ref_win).mean()
        ref_std = k_ret.rolling(self._ref_win).std().replace(0, np.nan)
        ret_z = (k_ret - ref_mean) / ref_std
        ret_shock = ret_z.abs() >= self._ret_z

        # Volume shock: recent / baseline
        vol_short_ma = volume.rolling(self._vol_short).mean()
        vol_long_ma = volume.rolling(self._vol_long).mean()
        vol_ratio = vol_short_ma / vol_long_ma.replace(0, np.nan)
        vol_shock = vol_ratio >= self._vol_ratio

        # Composite: both conditions must hold. Keep the sign of the return
        # shock so an upside breakout (+1) is distinguishable from a crash
        # (-1) -- `abs(ret_z)` used to score both as +1.0. Before either
        # window has produced a value the shock status is unknown, so keep
        # NaN rather than reporting 0.0 ("no ignition").
        valid = ret_z.notna() & vol_ratio.notna()
        ignition = np.sign(ret_z) * (ret_shock & vol_shock).astype(float)
        return ignition.where(valid)


# ---------------------------------------------------------------------------
# MACD factor
# ---------------------------------------------------------------------------

class MACDFactor(BaseFactor):
    """Moving Average Convergence Divergence.

    MACD = EMA(12) - EMA(26). Signal = EMA(9) of MACD.
    Factor value = MACD - Signal (histogram).
    """

    category = FactorCategory.TECHNICAL

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        super().__init__({"fast": fast, "slow": slow, "signal": signal})
        self._fast = fast
        self._slow = slow
        self._signal = signal

    @property
    def name(self) -> str:
        return "macd"

    def compute(self, prices: pd.DataFrame, **kwargs) -> pd.DataFrame:
        ema_fast = prices.ewm(span=self._fast, adjust=False).mean()
        ema_slow = prices.ewm(span=self._slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=self._signal, adjust=False).mean()
        return macd_line - signal_line


# ---------------------------------------------------------------------------
# Register all technical factors
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# K-Line candlestick features  (inspired by Qlib Alpha158)
# ---------------------------------------------------------------------------
#
# D39: these factors used to fall back to an all-zero panel (or an unrelated
# pct_change) when the caller omitted OHLC inputs.  The fallback silently fed
# constant zeros into the alpha combination whenever the enabled-factor list
# included candle factors but the caller passed only `turnover` (which is what
# main._compute_factors does today).  Each factor now declares
# `required_inputs` and refuses to compute without them.  main.py is another
# wave's file: the required wiring is to pass adjusted open/high/low into
# `_compute_factors` (see D:/tmp/_orchestrate/data_pipeline_fix_report.md).


def _require_inputs(factor_name: str, required: tuple[str, ...], kwargs) -> None:
    """Raise an actionable error when a declared OHLC input is missing."""
    missing = [name for name in required if kwargs.get(name) is None]
    if missing:
        raise ValueError(
            f"{factor_name} requires input(s) {list(required)} from the "
            f"caller; missing {missing}. Pass adjusted open/high/low panels "
            "(main._compute_factors currently passes only turnover). "
            "Returning a placeholder panel would silently inject zeros or "
            "noise into the alpha combination."
        )


class CandleMidpointFactor(BaseFactor):
    """KMID: (close - open) / open. Positive = green candle."""
    category = FactorCategory.TECHNICAL
    required_inputs: tuple[str, ...] = ("open",)

    @property
    def name(self) -> str:
        return "kmid"

    def compute(self, prices, **kwargs):
        _require_inputs(self.name, self.required_inputs, kwargs)
        o = kwargs["open"]
        c = prices
        return (c - o) / o.replace(0, float("nan"))


class CandleLengthFactor(BaseFactor):
    """KLEN: (high - low) / open. Intraday range."""
    category = FactorCategory.TECHNICAL
    required_inputs: tuple[str, ...] = ("open", "high", "low")

    @property
    def name(self) -> str:
        return "klen"

    def compute(self, prices, **kwargs):
        _require_inputs(self.name, self.required_inputs, kwargs)
        h = kwargs["high"]
        l = kwargs["low"]
        o = kwargs["open"]
        return (h - l) / o.replace(0, float("nan"))


class CandleUpperShadowFactor(BaseFactor):
    """KUP: (high - max(open, close)) / open. Upper wick."""
    category = FactorCategory.TECHNICAL
    required_inputs: tuple[str, ...] = ("open", "high")

    @property
    def name(self) -> str:
        return "kup"

    def compute(self, prices, **kwargs):
        _require_inputs(self.name, self.required_inputs, kwargs)
        h = kwargs["high"]
        o = kwargs["open"]
        c = prices
        upper = h - np.maximum(o.values, c.values)
        return pd.DataFrame(
            upper, index=prices.index, columns=prices.columns
        ) / o.replace(0, float("nan"))


class CandleLowerShadowFactor(BaseFactor):
    """KLOW: (min(open, close) - low) / open. Lower wick."""
    category = FactorCategory.TECHNICAL
    required_inputs: tuple[str, ...] = ("open", "low")

    @property
    def name(self) -> str:
        return "klow"

    def compute(self, prices, **kwargs):
        _require_inputs(self.name, self.required_inputs, kwargs)
        l = kwargs["low"]
        o = kwargs["open"]
        c = prices
        lower = np.minimum(o.values, c.values) - l.values
        return pd.DataFrame(
            lower, index=prices.index, columns=prices.columns
        ) / o.replace(0, float("nan"))


class CandleSoftnessFactor(BaseFactor):
    """KSFT: (2*close - high - low) / open. Close in range."""
    category = FactorCategory.TECHNICAL
    required_inputs: tuple[str, ...] = ("open", "high", "low")

    @property
    def name(self) -> str:
        return "ksft"

    def compute(self, prices, **kwargs):
        _require_inputs(self.name, self.required_inputs, kwargs)
        h = kwargs["high"]
        l = kwargs["low"]
        o = kwargs["open"]
        c = prices
        return (2 * c - h - l) / o.replace(0, float("nan"))


# ---------------------------------------------------------------------------
# MA Convergence factor  (inspired by a-share-hybrid-strategy)
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Trend Stage factor  (inspired by a-share-trend-strategy)
# ---------------------------------------------------------------------------


class TrendStageFactor(BaseFactor):
    """Trend stage: where price sits in its historical range.
    Maps to 'fish head/body/tail' trend stages:
      0-30:   Early stage (鱼头)
      30-70:  Mid stage (鱼身)
      70-100: Late stage (鱼尾)
    """
    category = FactorCategory.TECHNICAL
    def __init__(self, period: int = 120, name: str = "trend_stage"):
        super().__init__({'period': period})
        self._period = period
        self._name = name
    @property
    def name(self) -> str:
        return self._name
    def compute(self, prices, **kwargs):
        high = prices.rolling(self._period).max()
        low = prices.rolling(self._period).min()
        rng = high - low
        stage = (prices - low) / rng.replace(0, float("nan")) * 100
        return stage.clip(0, 100)


class MAConvergenceFactor(BaseFactor):
    """MA convergence: how tightly MA5/MA10/MA20 are clustered.

    When moving averages are bunched closely together (<1.5% gap), it
    signals a coiling pattern — the stock is building energy for a
    breakout. High convergence + low volatility = impending move.

    Score [0, 1] where:
      1.0 = extremely tight (all MAs within 1.5%)
      0.0 = wide separation (gap > 5%)
    """
    category = FactorCategory.TECHNICAL

    @property
    def name(self) -> str:
        return "ma_convergence"

    def compute(self, prices, **kwargs):
        ma5 = prices.rolling(5).mean()
        ma10 = prices.rolling(10).mean()
        ma20 = prices.rolling(20).mean()

        gap1 = (ma5 - ma10).abs() / ma10 * 100
        gap2 = (ma10 - ma20).abs() / ma20 * 100
        # Per asset, the wider of the two gaps. Concatenating the panels and
        # taking max(axis=1) collapses the asset axis -- it returned one value
        # per date, and the single column that then reached the alpha
        # combination ('factor', from processing.process_factor) turned every
        # cross-section of the signal into NaN. np.fmax is the element-wise
        # maximum and, like the old skipna max, ignores a gap that is still
        # NaN (gap2 needs 20 days of history before it exists).
        max_gap = np.fmax(gap1, gap2)

        # Convert gap % to score: 0% gap = 1.0, >=5% gap = 0.0
        score = 1.0 - (max_gap.clip(0, 5) / 5.0)
        return score


class BreakoutProximityFactor(BaseFactor):
    """Breakout proximity: distance from current price to N-day high.

    Measures how close price is to breaking out of its range.
    Value [0, 1] where:
      1.0 = price is AT or above the N-day high (imminent/actual breakout)
      0.5 = price is halfway between the low and high of the range
      0.0 = price is at the N-day low

    When this is high (>0.9) AND MA convergence is also high, it's a
    strong breakout signal.
    """
    category = FactorCategory.TECHNICAL

    def __init__(self, period: int = 20, name: str = "breakout_proximity"):
        super().__init__({'period': period})
        self._period = period
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def compute(self, prices, **kwargs):
        high = prices.rolling(self._period).max()
        low = prices.rolling(self._period).min()
        rng = high - low
        proximity = (prices - low) / rng.replace(0, float("nan"))
        return proximity.clip(0, 1)



# ---------------------------------------------------------------------------
# Pure Volatility Factor  (inspired by Dongwu Securities research)
# ---------------------------------------------------------------------------


class PureVolatilityFactor(BaseFactor):
    """Pure idiosyncratic volatility: FF3 residuals orthogonalized.

    Methodology (from Dongwu Securities research report):
    1. Rolling 20-day FF3 regression → residual returns
    2. Idiosyncratic vol = std(residual) over 20 days
    3. Orthogonalize against turnover → remove trading-activity noise
    4. AR(30) filter → remove serial correlation in factor values

    The resulting 'pure volatility' factor isolates the fundamental
    component of idiosyncratic risk, removing both trading noise
    and cross-period information leakage.

    Higher values = higher idiosyncratic risk = expected lower returns
    (the IVOL anomaly: high IVOL stocks tend to underperform).
    """
    category = FactorCategory.TECHNICAL

    def __init__(self, window: int = 20, ar_lags: int = 30, ar_refit: int = 21,
                 ar_fit_window: int = 504, name: str = "pure_volatility"):
        super().__init__({'window': window, 'ar_lags': ar_lags, 'ar_refit': ar_refit,
                          'ar_fit_window': ar_fit_window})
        self._window = window
        self._ar_lags = ar_lags
        self._ar_refit = max(1, ar_refit)
        self._ar_fit_window = max(ar_lags + 5, ar_fit_window)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def compute(self, prices: pd.DataFrame, **kwargs) -> pd.DataFrame:
        ret = prices.pct_change(fill_method=None)

        # Rolling 20-day FF3 regression per asset
        # FF3 factors: market (excess return), SMB, HML
        # For simplicity, use market return (equal-weight cross-section)
        # as the single factor. Full FF3 would need market cap data.
        market_ret = ret.mean(axis=1)

        # Rolling regression: ret_i = alpha + beta * market_ret + epsilon
        # Then IVOL = std(epsilon) over the window.
        #
        # This was a python callback handed to `rolling().apply`, invoked once
        # per asset per date: 300 assets x 1250 days spent 173 s here, and the
        # factor is enabled in config/default.yaml, so the default 500-stock
        # five-year universe paid roughly five minutes for it. The window
        # statistics below are the same arithmetic done with rolling sums.
        #
        # For a window of n points, beta = cov_ddof1(y, m) / var_ddof0(m), and
        # the residual spread expands over the same sums:
        #     sum(r)   = A1 - beta * B1
        #     sum(r^2) = A2 - 2*beta*AB + beta^2 * B2
        n = float(self._window)
        m = market_ret
        a1 = ret.rolling(self._window).sum()
        a2 = (ret ** 2).rolling(self._window).sum()
        b1 = m.rolling(self._window).sum()
        b2 = (m ** 2).rolling(self._window).sum()
        ab = ret.mul(m, axis=0).rolling(self._window).sum()

        cov1 = (ab - a1.mul(b1, axis=0) / n) / (n - 1)
        # Match the sample covariance's ddof; the old population variance
        # overstated the OLS beta by n/(n-1).
        var1 = (b2 - b1.pow(2) / n) / (n - 1)
        beta = cov1.div(var1.where(var1 > 1e-20), axis=0)

        sum_r = a1.sub(beta.mul(b1, axis=0))
        sum_r2 = a2.sub(beta.mul(ab, axis=0) * 2.0).add(beta.pow(2).mul(b2, axis=0))
        var_r = (sum_r2 - sum_r.pow(2) / n) / (n - 2)

        ivol = np.sqrt(var_r.clip(lower=0.0))
        # `beta` is already NaN wherever the window was incomplete (any of the
        # running sums is NaN) or the market leg had no variance, which is
        # exactly the set the callback returned NaN for. Building the mask by
        # hand from `a1.notna() & (var0 > 1e-20)` would mix DataFrames with a
        # Series and align the Series on columns instead of rows.
        ivol = ivol.where(beta.notna())

        # Orthogonalize against turnover (if available)
        turnover = kwargs.get('turnover')
        if turnover is not None and not turnover.empty:
            # Regress IVOL ~ turnover per date cross-section
            # Return residuals = turnover-orthogonalized IVOL
            aligned = ivol.align(turnover, join='inner')
            ivol_aligned = aligned[0]
            turn_aligned = aligned[1]

            result = ivol_aligned.copy()
            for date in ivol_aligned.index:
                row_ivol = ivol_aligned.loc[date].dropna()
                row_turn = turn_aligned.loc[date].reindex(row_ivol.index).dropna()
                common = row_ivol.index.intersection(row_turn.index)
                if len(common) < 10:
                    continue
                y = row_ivol[common].values
                x = row_turn[common].values
                if np.std(x) < 1e-10:
                    continue
                # Cross-sectional OLS *with an intercept*:
                #     y = alpha + beta * x + resid
                # Demeaning both legs absorbs alpha = ybar - beta * xbar, so
                # resid = yc - beta * xc is orthogonal to x and has zero
                # mean. The old `y - beta * x` omitted the intercept and
                # divided np.cov (ddof=1) by np.var (ddof=0), overstating
                # beta by n/(n-1); use the same ddof for both moments.
                yc = y - y.mean()
                xc = x - x.mean()
                n = len(common)
                var_x = np.dot(xc, xc) / (n - 1)
                if not np.isfinite(var_x) or var_x <= 0.0:
                    continue
                cov_xy = np.dot(xc, yc) / (n - 1)
                beta = cov_xy / var_x
                resid = yc - beta * xc
                result.loc[date, common] = resid

            ivol = result

        # AR(lags) filter to remove serial correlation.
        #
        # Two defects lived in the six lines this replaces.
        #
        # 1. `phi` was fitted on the *whole* series and then used to
        #    residualise every date, so the coefficient applied at date t knew
        #    every date after t -- in a class whose docstring claims to remove
        #    "cross-period information leakage". The fit is now expanding: a
        #    block of dates is residualised with coefficients estimated only
        #    from observations strictly before it, refitted every `ar_refit`
        #    days.
        #
        # 2. The residuals were written back to
        #    `ivol.index[ivol.notna().any(axis=1)][lags:]` -- the dates on
        #    which *any* asset has data -- while `series` came from
        #    `ivol[asset].dropna()`, *this* asset's dates. The two differ as
        #    soon as one stock is suspended anywhere in the panel, and the
        #    insert then raised
        #        ValueError: shape mismatch: value array of shape (471,)
        #        could not be broadcast to indexing result of shape (472,)
        #    ValueError is not LinAlgError, so `except LinAlgError` did not
        #    catch it; it propagated to main.py, which logs any factor failure
        #    as a warning. `pure_volatility` is enabled in config/default.yaml
        #    and the synthetic provider suspends ~2% of stock-days, so the
        #    factor was silently absent from every run.
        result = ivol.copy()
        for asset in ivol.columns:
            observed = ivol.index[ivol[asset].notna()]
            series = ivol.loc[observed, asset].to_numpy()
            if len(series) < self._ar_lags + 10:
                continue

            def _design(rows, _s=series):
                return np.column_stack([
                    _s[rows - 1 - i] for i in range(self._ar_lags)
                ])

            start = self._ar_lags
            while start < len(series):
                # The fit sees a bounded window of recent history. It stays
                # causal -- everything here predates `start` -- and it keeps
                # the least-squares problem a fixed size, where an expanding
                # window made the later fits grow to the full sample.
                fit_start = max(self._ar_lags, start - self._ar_fit_window)
                fit_rows = np.arange(fit_start, start)
                block = np.arange(start, min(start + self._ar_refit, len(series)))
                start += self._ar_refit
                if len(fit_rows) < self._ar_lags + 5:
                    continue  # not enough history to estimate the AR model
                try:
                    phi = np.linalg.lstsq(_design(fit_rows), series[fit_rows], rcond=None)[0]
                except np.linalg.LinAlgError:
                    continue
                resid = series[block] - _design(block) @ phi
                if not np.all(np.isfinite(resid)):
                    continue
                result.loc[observed[block], asset] = resid

        return result



# ---------------------------------------------------------------------------
# Multi-timeframe resonance factor  (inspired by a-share-signal)
# ---------------------------------------------------------------------------


class MultiTimeframeResonanceFactor(BaseFactor):
    """Multi-timeframe resonance: trend alignment across daily/weekly/monthly.

    Checks whether price trends across 3 timeframes are aligned.
    High resonance = daily, weekly, and monthly trends all point same direction.
    Low resonance = timeframes conflict, choppy price action expected.

    Score in [-1, 1]: the sign is the direction of the alignment (bullish
    positive, bearish negative); magnitude is the agreement strength:
      +1.0 / -1.0 = all 3 timeframes aligned (bullish / bearish)
      +0.7 / -0.7 = 2 timeframes aligned, 1 flat
      +0.3 / -0.3 = net 1 timeframe aligned
       0.0        = complete conflict
    Values are NaN while the moving-average slopes are still warming up.
    """
    category = FactorCategory.TECHNICAL

    def __init__(self, name: str = "mtf_resonance"):
        super().__init__()
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def compute(self, prices, **kwargs):
        # Daily trend: 20-day MA slope
        daily_ma = prices.rolling(20).mean()
        daily_slope = (daily_ma - daily_ma.shift(5)) / daily_ma.shift(5).replace(0, float("nan"))

        # Weekly trend: approximate via 60-day MA slope
        weekly_ma = prices.rolling(60).mean()
        weekly_slope = (weekly_ma - weekly_ma.shift(15)) / weekly_ma.shift(15).replace(0, float("nan"))

        # Monthly trend: approximate via 120-day MA slope
        monthly_ma = prices.rolling(120).mean()
        monthly_slope = (monthly_ma - monthly_ma.shift(30)) / monthly_ma.shift(30).replace(0, float("nan"))

        # Direction: 1 = bullish, -1 = bearish, 0 = flat. A slope that is
        # still NaN (window warming up, or a missing price) stays NaN instead
        # of being silently treated as a flat 0 direction.
        def _direction(slope: pd.DataFrame) -> pd.DataFrame:
            d = pd.DataFrame(np.nan, index=slope.index, columns=slope.columns)
            d[slope > 0.001] = 1.0
            d[slope < -0.001] = -1.0
            d[slope.notna() & (slope.abs() <= 0.001)] = 0.0
            return d

        d_dir = _direction(daily_slope)
        w_dir = _direction(weekly_slope)
        m_dir = _direction(monthly_slope)

        # Resonance: how many timeframes agree. NaN propagates from any
        # undefined slope, so the warm-up stays NaN.
        agreement = d_dir + w_dir + m_dir

        # Map the agreement magnitude to [0, 1], then apply its direction
        # sign so an all-bearish alignment is negative instead of sharing
        # the +1.0 assigned to an all-bullish one:
        # ±3 = all agree = ±1.0
        # ±2 = 2 agree, 1 flat = ±0.7
        # ±1 = net 1 agree = ±0.3
        # 0 = conflict = 0.0
        magnitude = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        magnitude[agreement.abs() >= 3] = 1.0
        magnitude[agreement.abs() == 2] = 0.7
        magnitude[agreement.abs() == 1] = 0.3

        return np.sign(agreement) * magnitude

def register_all():
    registry = get_registry()
    for cls in [
        Momentum1M, Momentum3M, Momentum6M, Momentum12M,
        Volatility20D, Volatility60D,
        TurnoverFactor, RSIFactor, AmplitudeFactor, MACDFactor,
        EfficiencyRatioFactor, BreakoutIgnitionFactor,
        CandleMidpointFactor, CandleLengthFactor,
        CandleUpperShadowFactor, CandleLowerShadowFactor,
        CandleSoftnessFactor,
        TrendStageFactor,
        MAConvergenceFactor,
        BreakoutProximityFactor,
        PureVolatilityFactor,
        MultiTimeframeResonanceFactor,
    ]:
        registry.register(cls)
