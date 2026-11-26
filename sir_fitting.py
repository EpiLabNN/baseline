"""Least-squares beta estimation from daily reported SIR incidence."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from simulator.sir import SIRConfig, expected_reports


class SIRFitter:
    """Fit one beta per outbreak with all other simulation settings fixed.

    The deterministic expected-flow approximation uses the simulator's discrete
    daily hazards and reporting probability. It does not observe latent cases.
    """

    def __init__(
        self,
        config: SIRConfig = SIRConfig(),
        beta_bounds: tuple[float, float] = (0.08, 0.45),
    ) -> None:
        bounds = np.asarray(beta_bounds, dtype=float)
        if bounds.shape != (2,) or not np.all(np.isfinite(bounds)):
            raise ValueError("beta_bounds must contain two finite numbers")
        if bounds[0] < 0 or bounds[1] <= bounds[0]:
            raise ValueError("beta_bounds must satisfy 0 <= lower < upper")
        self.config = config
        self.beta_bounds = (float(bounds[0]), float(bounds[1]))

    def fit_one(self, counts: np.ndarray) -> float:
        """Return the bounded least-squares beta for a single outbreak."""
        counts = np.asarray(counts, dtype=float)
        if counts.shape != (self.config.days,):
            raise ValueError(f"counts must have shape ({self.config.days},)")
        if not np.all(np.isfinite(counts)) or np.any(counts < 0):
            raise ValueError("counts must be finite and nonnegative")

        def objective(beta: float) -> float:
            residual = expected_reports(beta, self.config) - counts
            return float(residual @ residual)

        result = minimize_scalar(
            objective, bounds=self.beta_bounds, method="bounded",
            options={"xatol": 1e-7},
        )
        if not result.success:
            raise RuntimeError(f"SIR least-squares fitting failed: {result.message}")
        # A bounded scalar search evaluates interior points, so check endpoints
        # explicitly for all-zero outbreaks and rates near the allowed limits.
        candidates = (*self.beta_bounds, float(result.x))
        return min(candidates, key=objective)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Estimate beta independently for each row of reported counts."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.config.days:
            raise ValueError(f"X must have shape (n_outbreaks, {self.config.days})")
        if not np.all(np.isfinite(X)) or np.any(X < 0):
            raise ValueError("X must contain finite, nonnegative counts")
        return np.asarray([self.fit_one(row) for row in X], dtype=float)
