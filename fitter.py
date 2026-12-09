"""Fit beta by matching deterministic SIR reports to observed incidence."""

import numpy as np

from simulator import SIRConfig, expected_reports


class SIRFitter:
    """Search a fixed beta grid using unweighted daily squared errors."""

    def __init__(
        self,
        config: SIRConfig = SIRConfig(),
        beta_bounds: tuple[float, float] = (0.08, 0.45),
        grid_size: int = 3701,
    ) -> None:
        lower, upper = beta_bounds
        if not np.isfinite([lower, upper]).all() or not 0 <= lower < upper:
            raise ValueError("beta_bounds must be finite, nonnegative, and increasing")
        if isinstance(grid_size, bool) or not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
            raise ValueError("grid_size must be an integer of at least two")
        self._days = config.days
        self._betas = np.linspace(lower, upper, grid_size)
        self._reports = np.stack([expected_reports(beta, config) for beta in self._betas])

    def fit_one(self, counts: np.ndarray) -> float:
        """Return the least-squares grid value for one outbreak."""
        counts = np.asarray(counts, dtype=float)
        if counts.shape != (self._days,):
            raise ValueError(f"counts must have shape ({self._days},)")
        return float(self.predict(counts[None, :])[0])

    def predict(self, counts: np.ndarray) -> np.ndarray:
        """Return beta estimates in inverse days, in original outbreak order."""
        counts = np.asarray(counts, dtype=float)
        if counts.ndim != 2 or counts.shape[1] != self._days:
            raise ValueError(f"counts must have shape (n_outbreaks, {self._days})")
        if not np.isfinite(counts).all() or np.any(counts < 0):
            raise ValueError("counts must be finite and nonnegative")

        estimates = np.empty(len(counts))
        for index, observed in enumerate(counts):
            residuals = self._reports - observed
            squared_errors = np.einsum("ij,ij->i", residuals, residuals)
            estimates[index] = self._betas[np.argmin(squared_errors)]
        return estimates