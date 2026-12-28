"""Density reference and distances used by the streaming monitor."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


@dataclass
class Config:
    random_state: int = 42
    pca_dim: int = 15
    max_components: int = 4
    covariance_type: str = "diag"
    gmm_reg_covar: float = 1e-5
    explanation_min_points: int = 10
    marginal_topk: int = 5


def trimmed_mean(v, q=0.10):
    v = np.asarray(v, float).ravel()
    if v.size == 0:
        return 0.0
    if v.size < 5:
        return float(v.mean())
    lo, hi = np.quantile(v, [q, 1 - q])
    keep = v[(v >= lo) & (v <= hi)]
    return float((keep if keep.size else v).mean())

def mean_feature_wasserstein(A, B):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    d = min(A.shape[1], B.shape[1])
    out = np.zeros(d, float)
    for j in range(d):
        out[j] = wasserstein_distance(A[:, j], B[:, j])
    return out

class ReferenceModel:
    """Reference density model: StandardScaler, optional PCA, and BIC-selected GMM scoring."""
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.scaler = None
        self.pca = None
        self.gmm = None
        self.k_ = 1
        self.n_active_dims_ = 1

        self.ref_X_original_ = None
        self.ref_mean_ = None
        self.ref_scale_ = None

        self.ref_assignments_ = None
        self.ref_cluster_mu_ = None
        self.ref_cluster_scale_ = None
        self.ref_cluster_mass_ = None
        self.ref_cluster_mean_nll_ = None

    def fit(self, X_ref):
        X_ref = np.asarray(X_ref, float)
        self.ref_X_original_ = X_ref.copy()
        self.ref_mean_ = X_ref.mean(axis=0)
        self.ref_scale_ = X_ref.std(axis=0) + 1e-8

        self.scaler = StandardScaler().fit(X_ref)
        Xs = self.scaler.transform(X_ref)
        d = Xs.shape[1]

        if self.cfg.pca_dim > 0 and d > self.cfg.pca_dim and len(X_ref) > self.cfg.pca_dim + 2:
            k = min(self.cfg.pca_dim, d, len(X_ref) - 1)
            self.pca = PCA(n_components=k, random_state=self.cfg.random_state)
            Xz = self.pca.fit_transform(Xs)
        else:
            self.pca = None
            Xz = Xs
        self.n_active_dims_ = int(Xz.shape[1])

        best_bic, best_gmm, best_k = np.inf, None, 1
        for k in range(1, int(self.cfg.max_components) + 1):
            try:
                gm = GaussianMixture(
                    n_components=k,
                    covariance_type=self.cfg.covariance_type,
                    reg_covar=self.cfg.gmm_reg_covar,
                    random_state=self.cfg.random_state,
                    n_init=3,
                ).fit(Xz)
                bic = gm.bic(Xz)
                if bic < best_bic:
                    best_bic, best_gmm, best_k = bic, gm, k
            except Exception:
                pass

        if best_gmm is None:
            best_gmm = GaussianMixture(
                n_components=1,
                covariance_type="diag",
                reg_covar=self.cfg.gmm_reg_covar,
                random_state=self.cfg.random_state,
                n_init=1,
            ).fit(Xz)
            best_k = 1

        self.gmm = best_gmm
        self.k_ = int(best_k)

        self.ref_assignments_ = self.gmm.predict(Xz)
        nll = self.score_samples(X_ref)

        K = self.k_
        d_orig = X_ref.shape[1]
        self.ref_cluster_mu_ = np.zeros((K, d_orig), float)
        self.ref_cluster_scale_ = np.ones((K, d_orig), float)
        self.ref_cluster_mass_ = np.zeros(K, float)
        self.ref_cluster_mean_nll_ = np.zeros(K, float)

        for c in range(K):
            mask = self.ref_assignments_ == c
            xr = X_ref[mask] if mask.sum() >= 2 else X_ref
            self.ref_cluster_mu_[c] = xr.mean(axis=0)
            self.ref_cluster_scale_[c] = xr.std(axis=0) + 1e-8
            self.ref_cluster_mass_[c] = float(mask.mean())
            if mask.sum():
                self.ref_cluster_mean_nll_[c] = float(np.mean(nll[mask]))
            else:
                self.ref_cluster_mean_nll_[c] = float(np.mean(nll))
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        Xs = self.scaler.transform(X)
        return self.pca.transform(Xs) if self.pca is not None else Xs

    def score_samples(self, X):
        Xz = self.transform(X)
        raw = -self.gmm.score_samples(Xz)
        return np.asarray(raw / max(self.n_active_dims_, 1), float)

    def window_score(self, X):
        return float(trimmed_mean(self.score_samples(X)))

    def predict_clusters(self, X):
        return self.gmm.predict(self.transform(X))


def safe_corr_matrix(X):
    """Numerically safe Pearson correlation matrix with zero diagonal."""
    X = np.asarray(X, float)
    if X.ndim != 2:
        X = np.asarray(X).reshape(len(X), -1)
    d = int(X.shape[1]) if X.ndim == 2 else 1
    if d < 2 or X.shape[0] < 3:
        return np.zeros((max(d, 1), max(d, 1)), float)
    # Constant columns have zero pair contribution in the correlation matrix.
    # A non-zero float residual of a repeated decimal must not acquire unit norm.
    variable = np.ptp(X, axis=0) > 0
    if not variable.all():
        R = np.zeros((d, d), float)
        if variable.sum() >= 2:
            R[np.ix_(variable, variable)] = safe_corr_matrix(X[:, variable])
        return R
    Xs = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    R = np.corrcoef(Xs, rowvar=False)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    if R.ndim == 0:
        R = np.zeros((d, d), float)
    np.fill_diagonal(R, 0.0)
    return R

def corr_fro_score(R_ref, R_cur):
    """Scale-normalized Frobenius shift between two correlation matrices."""
    R_ref = np.asarray(R_ref, float)
    R_cur = np.asarray(R_cur, float)
    m = min(R_ref.shape[0], R_cur.shape[0])
    if m < 2:
        return 0.0
    D = R_cur[:m, :m] - R_ref[:m, :m]
    return float(np.linalg.norm(D, ord="fro") / np.sqrt(max(m * (m - 1), 1)))


class FittedReference:
    def __init__(self, ref, seed, cap):
        self.cfg = Config(random_state=int(seed), max_components=cap)
        self.reference = ReferenceModel(self.cfg).fit(ref)
        self.ref_snapshot = ref.copy()
        d = ref.shape[1]
        self.dependency_enabled_ = d <= 32
        self.dependency_idx_ = np.argsort(np.var(ref, axis=0))[::-1][:min(32, d)]

    @staticmethod
    def _normalise(values):
        values = np.maximum(np.nan_to_num(np.asarray(values, float)), 0.0)
        maximum = float(values.max()) if values.size else 0.0
        return values / maximum if maximum > 0 else np.zeros_like(values)

    def _marginal(self, X_cur):
        X_ref = self.reference.ref_X_original_
        scale = np.asarray(self.reference.ref_scale_, float)
        scores = mean_feature_wasserstein(X_ref, X_cur) / np.maximum(scale, 1e-8)
        k = int(max(1, min(getattr(self.cfg, 'marginal_topk', 5), len(scores))))
        score = float(np.mean(np.sort(scores)[-k:])) if scores.size else 0.0
        return score, self._normalise(scores)

    def _dependency(self, X_cur):
        X_ref = self.reference.ref_X_original_
        idx = self.dependency_idx_
        contribution = np.zeros(X_ref.shape[1], float)
        if len(idx) < 2:
            return 0.0, contribution
        R_ref = safe_corr_matrix(X_ref[:, idx])
        R_cur = safe_corr_matrix(np.asarray(X_cur, float)[:, idx])
        score = corr_fro_score(R_ref, R_cur)
        contribution[idx] = self._normalise(np.abs(R_cur - R_ref).sum(axis=1))
        return float(score), contribution


def newfit(ref, seed, cap=4):
    return FittedReference(ref, seed, cap)
