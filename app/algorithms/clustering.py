"""Gaussian Mixture Model clustering with automatic model selection.

Uses BIC (Bayesian Information Criterion) to auto-select optimal K,
silhouette score for cluster quality, and provides interpretable
segment profiles for business use.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


@dataclass
class ClusterResult:
    """Container for clustering output."""

    labels: np.ndarray
    n_clusters: int
    bic_values: dict[int, float]
    silhouette: float
    cluster_profiles: dict[int, dict[str, float]]
    converged: bool
    n_iterations: int

    def describe(self) -> str:
        lines = [
            f"Optimal clusters: {self.n_clusters}",
            f"Silhouette score: {self.silhouette:.4f}",
            f"Converged: {self.converged} ({self.n_iterations} iterations)",
            "",
            "Cluster centroids (Z-score space):",
        ]
        for k in sorted(self.cluster_profiles.keys()):
            profile = self.cluster_profiles[k]
            members = (self.labels == k).sum()
            lines.append(f"  Cluster {k} (n={members}):")
            for feat, val in profile.items():
                lines.append(f"    {feat}: {val:+.3f}")
        return "\n".join(lines)


class CustomerSegmenter:
    """GMM-based customer segmentation with automatic K selection via BIC.

    Fits GMMs for K in [k_min, k_max], selects model with minimum BIC,
    validates with silhouette score, and builds interpretable profiles.
    """

    def __init__(
        self,
        k_min: int = 2,
        k_max: int = 8,
        covariance_type: str = "full",
        random_state: int = 42,
        max_iter: int = 200,
    ):
        if k_min < 1:
            raise ValueError(f"k_min must be >= 1, got {k_min}")
        if k_max < k_min:
            raise ValueError(f"k_max ({k_max}) must be >= k_min ({k_min})")

        self.k_min = k_min
        self.k_max = k_max
        self.covariance_type = covariance_type
        self.random_state = random_state
        self.max_iter = max_iter
        self._best_model: Optional[GaussianMixture] = None
        self._scaler: Optional[StandardScaler] = None
        self._feature_names: list[str] = []

    def fit(self, data: np.ndarray, feature_names: Optional[list[str]] = None) -> ClusterResult:
        """Fit GMM across K range, select best by BIC.

        Args:
            data: (n_samples, n_features) array of numeric features.
            feature_names: Optional human-readable names for each feature column.

        Returns:
            ClusterResult with labels, BIC curve, silhouette, and profiles.
        """
        if data.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {data.shape}")
        n_samples = data.shape[0]
        if n_samples < self.k_min:
            raise ValueError(
                f"n_samples ({n_samples}) must be >= k_min ({self.k_min})"
            )

        self._feature_names = feature_names or [f"f{i}" for i in range(data.shape[1])]
        self._scaler = StandardScaler()
        X = self._scaler.fit_transform(data)

        best_k = self.k_min
        best_bic = float("inf")
        best_model = None
        bic_values: dict[int, float] = {}

        for k in range(self.k_min, min(self.k_max, n_samples) + 1):
            gmm = GaussianMixture(
                n_components=k,
                covariance_type=self.covariance_type,
                random_state=self.random_state,
                max_iter=self.max_iter,
                n_init=3,
            )
            gmm.fit(X)
            bic = gmm.bic(X)
            bic_values[k] = bic

            if bic < best_bic:
                best_bic = bic
                best_k = k
                best_model = gmm

        if best_model is None:
            raise RuntimeError("Failed to fit any GMM model")

        labels = best_model.predict(X)

        # Silhouette: only valid when k >= 2
        sil = silhouette_score(X, labels) if best_k >= 2 else 1.0

        # Build cluster profiles in original feature space
        profiles = self._build_profiles(data, labels, best_k)

        self._best_model = best_model
        return ClusterResult(
            labels=labels,
            n_clusters=best_k,
            bic_values=bic_values,
            silhouette=sil,
            cluster_profiles=profiles,
            converged=best_model.converged_,
            n_iterations=best_model.n_iter_,
        )

    def predict(self, data: np.ndarray) -> np.ndarray:
        """Assign new samples to clusters using the fitted model."""
        if self._best_model is None or self._scaler is None:
            raise RuntimeError("Must call fit() before predict()")
        X = self._scaler.transform(data)
        return self._best_model.predict(X)

    def _build_profiles(
        self, data: np.ndarray, labels: np.ndarray, n_clusters: int
    ) -> dict[int, dict[str, float]]:
        profiles: dict[int, dict[str, float]] = {}
        global_mean = data.mean(axis=0)
        global_std = data.std(axis=0)

        for k in range(n_clusters):
            mask = labels == k
            cluster_data = data[mask]
            cluster_mean = cluster_data.mean(axis=0)
            # Z-score of cluster mean relative to global distribution
            z_scores = (cluster_mean - global_mean) / np.where(global_std > 0, global_std, 1.0)
            profiles[k] = {
                name: round(float(z), 3)
                for name, z in zip(self._feature_names, z_scores)
            }

        return profiles
