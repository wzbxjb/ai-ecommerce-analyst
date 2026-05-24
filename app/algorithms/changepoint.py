"""Bayesian Changepoint Detection for time-series anomaly discovery.

Implements a Bayesian online changepoint detection algorithm using a
Gaussian observation model with conjugate priors. Detects structural
breaks in time series (e.g. sudden revenue drops, traffic spikes)
without requiring pre-specified window sizes.

Reference: Adams & MacKay (2007) "Bayesian Online Changepoint Detection"
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.special import gammaln
from scipy.stats import t as t_dist


@dataclass
class ChangepointResult:
    """Container for changepoint detection output."""

    dates: list
    values: np.ndarray
    changepoints: list[int]  # indices where change detected
    run_length_probs: np.ndarray  # (T, T) matrix: P(run_length | data)
    changepoint_probs: np.ndarray  # (T,) P(changepoint at each timestep)
    hazard_rate: float

    @property
    def n_changepoints(self) -> int:
        return len(self.changepoints)

    @property
    def segments(self) -> list[dict]:
        """Return segment summaries for each detected regime."""
        segs = []
        cps = [0] + sorted(self.changepoints) + [len(self.values)]
        for i in range(len(cps) - 1):
            start, end = cps[i], cps[i + 1]
            seg_vals = self.values[start:end]
            segs.append(
                {
                    "start_idx": int(start),
                    "end_idx": int(end - 1),
                    "n_points": int(len(seg_vals)),
                    "mean": float(np.mean(seg_vals)),
                    "std": float(np.std(seg_vals)),
                    "min": float(np.min(seg_vals)),
                    "max": float(np.max(seg_vals)),
                }
            )
        return segs


class BayesianChangepointDetector:
    """Online Bayesian changepoint detection with Student-t predictive.

    Uses a conjugate Gaussian-Gamma prior for the observation model.
    The run-length posterior is computed recursively, and changepoints
    are identified by thresholding the changepoint probability.
    """

    def __init__(
        self,
        hazard_rate: float = 0.01,
        threshold: float = 0.3,
        min_segment_length: int = 3,
        alpha0: float = 1.0,
        beta0: float = 1.0,
        kappa0: float = 1.0,
        mu0: float = 0.0,
    ):
        """
        Args:
            hazard_rate: Constant hazard λ — prior probability of changepoint at each step.
            threshold: Minimum changepoint probability to flag a break.
            min_segment_length: Minimum points between detected changepoints.
            alpha0, beta0: Gamma prior hyperparameters for precision.
            kappa0: Prior pseudo-count for mean.
            mu0: Prior mean.
        """
        if not 0 < hazard_rate < 1:
            raise ValueError(f"hazard_rate must be in (0,1), got {hazard_rate}")
        self.hazard_rate = hazard_rate
        self.threshold = threshold
        self.min_segment_length = min_segment_length
        self.alpha0 = alpha0
        self.beta0 = beta0
        self.kappa0 = kappa0
        self.mu0 = mu0

    def detect(
        self, values: np.ndarray, dates: Optional[list] = None
    ) -> ChangepointResult:
        """Run Bayesian changepoint detection on a 1D time series.

        Args:
            values: 1D array of observations.
            dates: Optional list of date labels (same length as values).

        Returns:
            ChangepointResult with detected breakpoints and probabilities.
        """
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"Expected 1D array, got shape {values.shape}")
        T = len(values)
        if T < self.min_segment_length * 2:
            return ChangepointResult(
                dates=dates or list(range(T)),
                values=values,
                changepoints=[],
                run_length_probs=np.ones((T, T)) / T,
                changepoint_probs=np.zeros(T),
                hazard_rate=self.hazard_rate,
            )

        # Standardize for numerical stability
        mean = values.mean()
        std = values.std()
        if std > 0:
            x = (values - mean) / std
        else:
            x = values - mean

        # Run-length posterior: R[t, r] = P(run_length=r at time t | data_1:t)
        R = np.zeros((T, T))
        R[0, 0] = 1.0
        # Predictive likelihood cache
        pred_lik = np.zeros(T)

        # Hyperparameter updates
        alpha = np.zeros(T)
        beta = np.zeros(T)
        kappa = np.zeros(T)
        mu = np.zeros(T)

        alpha[0] = self.alpha0
        beta[0] = self.beta0
        kappa[0] = self.kappa0
        mu[0] = self.mu0

        for t in range(1, T):
            # Predictive probability under run-length = 0 (changepoint)
            pred_lik[0] = self._student_t_pdf(
                x[t], mu[0], beta[0] * (kappa[0] + 1) / (alpha[0] * kappa[0]), 2 * alpha[0]
            )

            # Predictive probabilities under run-length > 0
            for r in range(1, t + 1):
                a = self.alpha0 + r / 2.0
                b = self.beta0 + 0.5 * r * (x[t] - mu[r - 1]) ** 2 / (r + 1)
                pred_lik[r] = self._student_t_pdf(
                    x[t],
                    mu[r - 1],
                    b * (r + 2) / (a * (r + 1)),
                    2 * a,
                )

            # Growth probabilities (no changepoint)
            for r in range(1, t + 1):
                R[t, r] = R[t - 1, r - 1] * pred_lik[r] * (1 - self.hazard_rate)

            # Changepoint probability
            cp_prob = 0.0
            for r_prev in range(t):
                cp_prob += R[t - 1, r_prev] * pred_lik[0] * self.hazard_rate
            R[t, 0] = cp_prob

            # Normalize
            row_sum = R[t, : t + 1].sum()
            if row_sum > 0:
                R[t, : t + 1] /= row_sum

            # Update sufficient statistics for next step
            if t < T - 1:
                alpha[t] = self.alpha0 + t / 2.0
                beta[t] = self.beta0 + 0.5 * np.sum((x[: t + 1] - np.mean(x[: t + 1])) ** 2)
                kappa[t] = self.kappa0 + t + 1
                mu[t] = (self.kappa0 * self.mu0 + np.sum(x[: t + 1])) / kappa[t]

        # Extract changepoint probabilities: P(run_length=0 | data)
        cp_probs = R[:, 0].copy()

        # Identify changepoints by thresholding with minimum segment constraint
        changepoints = []
        last_cp = -self.min_segment_length
        for t in range(1, T):
            if (
                cp_probs[t] >= self.threshold
                and t - last_cp >= self.min_segment_length
            ):
                changepoints.append(t)
                last_cp = t

        if dates is None:
            dates = list(range(T))

        return ChangepointResult(
            dates=dates,
            values=values,
            changepoints=changepoints,
            run_length_probs=R,
            changepoint_probs=cp_probs,
            hazard_rate=self.hazard_rate,
        )

    @staticmethod
    def _student_t_pdf(x: float, mu: float, scale: float, df: float) -> float:
        """Log-pdf of generalized Student-t distribution."""
        return t_dist.logpdf(x, df=df, loc=mu, scale=np.sqrt(max(scale, 1e-10)))
