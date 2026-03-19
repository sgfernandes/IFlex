"""
nifva.foi – Stage 2: Flexibility Opportunity Index computation and calibration.

Implements Equations (6)–(8) from the paper.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from nifva.config import FOIWeights
from nifva.network import SCEDResults

logger = logging.getLogger(__name__)


class FlexibilityOpportunityIndex:
    """Compute and calibrate the FOI for every bus in the network."""

    def __init__(self, weights: Optional[FOIWeights] = None):
        self.weights = weights or FOIWeights()
        self.weights.validate()

    # ------------------------------------------------------------------
    # Core computation (Eq. 6)
    # ------------------------------------------------------------------
    def compute(self, sced: SCEDResults) -> pd.Series:
        """
        Compute FOI_n = α·σ̃_LMP + β·μ_cong + γ·R_curt + δ·(1 − RM)

        Parameters
        ----------
        sced : SCEDResults
            Stage 1 outputs for a single scenario.

        Returns
        -------
        pd.Series
            FOI score per bus (index = bus name).
        """
        w = self.weights

        # Normalise each component to [0, 1]
        lmp_vol = self._normalise(sced.lmp_volatility)
        cong_freq = self._normalise(sced.congestion_frequency)
        curt_rate = self._normalise(sced.curtailment_rate)
        inv_rm = self._normalise(1.0 - sced.reserve_margin.clip(upper=1.0))

        foi = (
            w.alpha * lmp_vol
            + w.beta * cong_freq
            + w.gamma * curt_rate
            + w.delta * inv_rm
        )

        logger.info(
            "FOI computed: min=%.3f, max=%.3f, mean=%.3f",
            foi.min(), foi.max(), foi.mean(),
        )
        return foi

    def compute_seasonal(self, sced: SCEDResults, window_hours: int = 2160) -> pd.DataFrame:
        """
        Compute time-varying FOI with a rolling window (Eq. 7).

        Returns a DataFrame (T × N) with rolling FOI per node.
        """
        T = sced.n_timesteps
        buses = sced.buses
        foi_ts = pd.DataFrame(index=sced.lmps.index, columns=buses, dtype=float)

        # Rolling LMP volatility
        rolling_vol = sced.lmps.rolling(window=window_hours, min_periods=1).std()
        mean_lmp = sced.lmps.values.mean()
        if mean_lmp == 0:
            mean_lmp = 1.0
        rolling_vol /= mean_lmp

        # Rolling congestion frequency
        cong_binary = (sced.congestion.abs() > 0.01).astype(float)
        rolling_cong = cong_binary.rolling(window=window_hours, min_periods=1).mean()

        # Rolling curtailment rate
        rolling_curt = sced.curtailment.rolling(window=window_hours, min_periods=1).sum()
        max_curt = rolling_curt.max().max()
        if max_curt > 0:
            rolling_curt /= max_curt

        # Reserve margin is static per node
        inv_rm = (1.0 - sced.reserve_margin.clip(upper=1.0))

        w = self.weights
        for bus in buses:
            foi_ts[bus] = (
                w.alpha * self._normalise_series(rolling_vol[bus])
                + w.beta * self._normalise_series(rolling_cong[bus])
                + w.gamma * self._normalise_series(rolling_curt[bus])
                + w.delta * self._normalise_val(inv_rm.get(bus, 0.0))
            )

        return foi_ts

    # ------------------------------------------------------------------
    # Calibration (Eq. 8) — constrained least-squares
    # ------------------------------------------------------------------
    def calibrate(
        self,
        sced: SCEDResults,
        historical_revenue: pd.Series,
    ) -> FOIWeights:
        """
        Calibrate FOI weights by maximising R² between FOI and historical
        per-kW DR revenue at each node.

        Parameters
        ----------
        sced : SCEDResults
            Stage 1 outputs.
        historical_revenue : pd.Series
            Historical per-kW revenue at each node (index = bus name).

        Returns
        -------
        FOIWeights
            Optimal weights.
        """
        # Build the feature matrix X (N × 4)
        common_buses = sced.buses.intersection(historical_revenue.index)
        if len(common_buses) < 5:
            logger.warning("Too few common buses (%d) for calibration; using defaults", len(common_buses))
            return self.weights

        X = np.column_stack([
            self._normalise(sced.lmp_volatility[common_buses]).values,
            self._normalise(sced.congestion_frequency[common_buses]).values,
            self._normalise(sced.curtailment_rate[common_buses]).values,
            self._normalise(1.0 - sced.reserve_margin[common_buses].clip(upper=1.0)).values,
        ])
        y = historical_revenue[common_buses].values.astype(float)

        # Normalise y
        y_mean = y.mean()
        y_std = y.std()
        if y_std == 0:
            y_std = 1.0
        y_norm = (y - y_mean) / y_std

        def neg_r2(w_raw):
            # Softmax to enforce sum=1, all ≥ 0
            exp_w = np.exp(w_raw - w_raw.max())
            w = exp_w / exp_w.sum()
            foi_pred = X @ w
            # R²
            ss_res = np.sum((y_norm - foi_pred) ** 2)
            ss_tot = np.sum((y_norm - y_norm.mean()) ** 2)
            if ss_tot == 0:
                return 0.0
            return -(1 - ss_res / ss_tot)

        # Initial guess (log of current weights)
        w0 = np.log(np.array([self.weights.alpha, self.weights.beta,
                               self.weights.gamma, self.weights.delta]) + 1e-8)

        result = minimize(neg_r2, w0, method="Nelder-Mead",
                          options={"maxiter": 5000, "xatol": 1e-8})

        exp_w = np.exp(result.x - result.x.max())
        w_opt = exp_w / exp_w.sum()

        best_r2 = -result.fun
        logger.info("Calibrated FOI weights: α=%.3f β=%.3f γ=%.3f δ=%.3f  (R²=%.4f)",
                     *w_opt, best_r2)

        self.weights = FOIWeights(
            alpha=float(w_opt[0]),
            beta=float(w_opt[1]),
            gamma=float(w_opt[2]),
            delta=float(w_opt[3]),
        )
        return self.weights

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _normalise(s: pd.Series) -> pd.Series:
        """Min-max normalise a Series to [0, 1]."""
        s_min, s_max = s.min(), s.max()
        if s_max - s_min < 1e-12:
            return pd.Series(0.0, index=s.index)
        return (s - s_min) / (s_max - s_min)

    @staticmethod
    def _normalise_series(s: pd.Series) -> pd.Series:
        s_min, s_max = s.min(), s.max()
        if s_max - s_min < 1e-12:
            return pd.Series(0.0, index=s.index)
        return (s - s_min) / (s_max - s_min)

    @staticmethod
    def _normalise_val(v: float) -> float:
        return max(0.0, min(1.0, v))
