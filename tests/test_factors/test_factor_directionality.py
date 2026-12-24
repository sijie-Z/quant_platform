"""Direction sign and warm-up NaN for regime/event technical factors.

``BreakoutIgnitionFactor`` and ``MultiTimeframeResonanceFactor`` used to map
both a crash and a surge onto ``1.0`` (``abs(ret_z)`` / ``abs(agreement)``),
throwing away the direction of the move, and to report ``0.0`` while their
rolling windows were still warming up instead of leaving the undefined values
as NaN.
"""

import numpy as np
import pandas as pd
import pytest
from quant_platform.factors.technical import (
    BreakoutIgnitionFactor,
    MultiTimeframeResonanceFactor,
)


class TestBreakoutIgnitionDirection:
    @staticmethod
    def _panel(n_days: int = 60):
        dates = pd.bdate_range("2024-01-02", periods=n_days)
        base_ret = np.tile([0.001, -0.001], n_days)[:n_days]
        calm = 100 * np.cumprod(1 + base_ret)
        up = calm.copy()
        up[-1] = up[-2] * 1.08  # +8% last-day upside breakout
        down = calm.copy()
        down[-1] = down[-2] * 0.92  # -8% last-day breakdown
        prices = pd.DataFrame(
            {"UP": up, "DOWN": down, "CALM": calm}, index=dates,
        )
        turnover = pd.DataFrame(0.02, index=dates, columns=prices.columns)
        turnover.iloc[-1, :2] = 0.10  # volume shock only on UP / DOWN
        return prices, turnover

    def test_upside_and_downside_breakouts_have_opposite_signs(self):
        prices, turnover = self._panel()
        out = BreakoutIgnitionFactor().compute(prices, turnover=turnover)

        assert out.iloc[-1]["UP"] == pytest.approx(1.0)
        assert out.iloc[-1]["DOWN"] == pytest.approx(-1.0)
        assert out.iloc[-1]["CALM"] == pytest.approx(0.0)

    def test_warm_up_is_nan_not_zero(self):
        prices, turnover = self._panel()
        out = BreakoutIgnitionFactor().compute(prices, turnover=turnover)

        # k-period return needs return_window observations and its reference
        # mean/std needs reference_window more.
        n_warm = 3 + 20 - 1
        assert out.iloc[:n_warm].isna().all().all()
        assert out.iloc[n_warm:].notna().any().any()


class TestMultiTimeframeResonanceDirection:
    @staticmethod
    def _panel(n_days: int = 220):
        dates = pd.bdate_range("2023-01-02", periods=n_days)
        t = np.arange(n_days, dtype=float)
        return pd.DataFrame(
            {
                "UP": 100 * np.exp(0.004 * t),
                "DOWN": 100 * np.exp(-0.004 * t),
                "FLAT": np.full(n_days, 100.0),
            },
            index=dates,
        )

    def test_bullish_and_bearish_alignment_get_opposite_signs(self):
        out = MultiTimeframeResonanceFactor().compute(self._panel())

        assert out.iloc[-1]["UP"] == pytest.approx(1.0)
        assert out.iloc[-1]["DOWN"] == pytest.approx(-1.0)
        assert out.iloc[-1]["FLAT"] == pytest.approx(0.0)

    def test_warm_up_is_nan_not_zero(self):
        out = MultiTimeframeResonanceFactor().compute(self._panel())

        # monthly MA(120) shifted by 30 needs 150 observations; the first 149
        # rows (indices 0..148) have no monthly slope yet.
        assert out.iloc[:149].isna().all().all()
        assert out.iloc[149:].notna().any().any()
