"""Pure-NumPy/SciPy statistical, causal, psychometric, and GBDT helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from ..models import Construct, Edge


def safe_zscore(arr: np.ndarray) -> np.ndarray:
    """Standardize a 1D array, returning zeros if standard deviation is near zero."""
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return arr
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - mean) / std


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Adjust p-values using the Benjamini-Hochberg FDR procedure."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    q_vals = [1.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_idx]
        rank = rank_idx + 1
        candidate = min(1.0, float(p) * m / rank)
        running_min = min(running_min, candidate)
        q_vals[orig_idx] = running_min
    return q_vals


def ols_regression(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict[str, Any]:
    """Fit OLS regression with standardized betas, t-tests, Cohen's f2, and VIFs."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n, p = X.shape
    if n <= p + 2 or p == 0:
        return {
            "n": int(n),
            "p": int(p),
            "r2": 0.0,
            "adj_r2": 0.0,
            "rmse": float(np.std(y)) if n > 0 else 0.0,
            "intercept": float(np.mean(y)) if n > 0 else 0.0,
            "features": [],
            "residuals": (y - float(np.mean(y))) if n > 0 else np.array([]),
        }

    X_design = np.column_stack([np.ones(n, dtype=float), X])
    coef, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    y_hat = X_design @ coef
    residuals = y - y_hat

    ss_res = float(np.sum(residuals ** 2))
    y_mean = float(np.mean(y))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    r2 = float(np.clip(r2, 0.0, 1.0))

    dof = max(1, n - p - 1)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / dof if n > p + 1 else r2
    rmse = float(np.sqrt(ss_res / max(1, n)))
    sigma2 = ss_res / dof

    XtX = X_design.T @ X_design
    try:
        if np.linalg.cond(XtX) < 1e10:
            cov_inv = np.linalg.inv(XtX)
        else:
            cov_inv = np.linalg.inv(XtX + 1e-6 * np.eye(p + 1))
    except np.linalg.LinAlgError:
        cov_inv = np.linalg.pinv(XtX + 1e-6 * np.eye(p + 1))

    se_all = np.sqrt(np.maximum(1e-16, np.diag(cov_inv) * max(sigma2, 1e-16)))

    # VIFs via precision matrix of standardized X
    vifs = np.ones(p, dtype=float)
    if p >= 2:
        Xz = np.column_stack([safe_zscore(X[:, j]) for j in range(p)])
        corr = (Xz.T @ Xz) / max(1, n)
        try:
            inv_corr = np.linalg.inv(corr + 1e-6 * np.eye(p))
            vifs = np.maximum(1.0, np.diag(inv_corr))
        except np.linalg.LinAlgError:
            vifs = np.ones(p, dtype=float)

    y_std = float(np.std(y))
    features: list[dict[str, Any]] = []
    for j, fname in enumerate(feature_names):
        b = float(coef[j + 1])
        se = float(se_all[j + 1])
        t_stat = b / se if se > 1e-12 else 0.0
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=dof))
        x_std = float(np.std(X[:, j]))
        beta_std = b * (x_std / y_std) if y_std > 1e-12 else 0.0
        f2 = float((t_stat ** 2) / dof)
        features.append(
            {
                "name": fname,
                "unstd_coef": round(b, 6),
                "beta": round(beta_std, 6),
                "se": round(se, 6),
                "t_stat": round(t_stat, 4),
                "p_value": float(np.clip(p_val, 0.0, 1.0)),
                "f2": round(f2, 5),
                "vif": round(float(vifs[j]), 4),
            }
        )

    return {
        "n": int(n),
        "p": int(p),
        "dof": int(dof),
        "r2": round(r2, 5),
        "adj_r2": round(float(adj_r2), 5),
        "rmse": round(rmse, 5),
        "intercept": round(float(coef[0]), 6),
        "features": features,
        "residuals": residuals,
    }


def partial_correlation(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    cond_cols: list[str],
) -> dict[str, Any]:
    """Compute partial Pearson correlation between col_x and col_y given cond_cols."""
    cond = [c for c in cond_cols if c not in {col_x, col_y} and c in df.columns]
    # Deduplicate preserving order
    cond = list(dict.fromkeys(cond))
    x = df[col_x].to_numpy(dtype=float)
    y = df[col_y].to_numpy(dtype=float)
    n = len(x)

    if len(cond) > 0 and n > len(cond) + 4:
        Z = df[cond].to_numpy(dtype=float)
        Z_design = np.column_stack([np.ones(n, dtype=float), Z])
        bx, _, _, _ = np.linalg.lstsq(Z_design, x, rcond=None)
        by, _, _, _ = np.linalg.lstsq(Z_design, y, rcond=None)
        rx = x - Z_design @ bx
        ry = y - Z_design @ by
    else:
        rx = x - float(np.mean(x))
        ry = y - float(np.mean(y))

    denom = float(np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
    r = float(np.sum(rx * ry) / denom) if denom > 1e-14 else 0.0
    r_clip = float(np.clip(r, -0.99999, 0.99999))
    z_val = 0.5 * float(np.log((1.0 + r_clip) / (1.0 - r_clip)))
    se = 1.0 / np.sqrt(max(1, n - len(cond) - 3))
    z_stat = z_val / se
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    return {
        "r": round(r, 5),
        "z_stat": round(z_stat, 4),
        "p_value": float(np.clip(p_val, 0.0, 1.0)),
        "n": int(n),
        "k": len(cond),
        "cond_cols": cond,
    }


def distance_correlation(
    x: np.ndarray,
    y: np.ndarray,
    max_n: int = 320,
    seed: int = 42,
) -> float:
    """Compute sample distance correlation in [0, 1], subsampling large arrays deterministically."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = len(x)
    if n < 5:
        return 0.0
    if n > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_n, replace=False)
        x = x[idx]
        y = y[idx]
        n = max_n

    x = safe_zscore(x)
    y = safe_zscore(y)
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])

    a_row = a.mean(axis=1, keepdims=True)
    a_col = a.mean(axis=0, keepdims=True)
    a_cent = a - a_row - a_col + a.mean()

    b_row = b.mean(axis=1, keepdims=True)
    b_col = b.mean(axis=0, keepdims=True)
    b_cent = b - b_row - b_col + b.mean()

    dcov2_xy = float(np.mean(a_cent * b_cent))
    dcov2_xx = float(np.mean(a_cent * a_cent))
    dcov2_yy = float(np.mean(b_cent * b_cent))
    denom = float(np.sqrt(max(0.0, dcov2_xx) * max(0.0, dcov2_yy)))
    if denom < 1e-14 or dcov2_xy <= 0.0:
        return 0.0
    return float(np.clip(np.sqrt(dcov2_xy / denom), 0.0, 1.0))


def varimax_rotation(
    loadings: np.ndarray,
    gamma: float = 1.0,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> np.ndarray:
    """Perform orthogonal Kaiser-Varimax rotation on a (p, k) factor loading matrix."""
    p, k = loadings.shape
    if k <= 1:
        return loadings.copy()
    R = np.eye(k)
    d = 0.0
    for _ in range(max_iter):
        d_old = d
        L_rot = loadings @ R
        u, s, vt = np.linalg.svd(
            loadings.T @ (L_rot ** 3 - (gamma / p) * L_rot @ np.diag(np.sum(L_rot ** 2, axis=0)))
        )
        R = u @ vt
        d = float(np.sum(s))
        if d_old != 0.0 and d - d_old < tol:
            break
    return loadings @ R


def promax_rotation(loadings: np.ndarray, power: float = 4.0) -> np.ndarray:
    """Perform Hendrickson-White Promax oblique rotation starting from an orthogonal loading matrix."""
    p, k = loadings.shape
    if k <= 1:
        return loadings.copy()
    row_norms = np.sqrt(np.sum(loadings ** 2, axis=1, keepdims=True))
    H = loadings / np.where(row_norms < 1e-12, 1.0, row_norms)
    P = np.sign(H) * (np.abs(H) ** power)
    Q, _, _, _ = np.linalg.lstsq(loadings, P, rcond=None)
    QtQ = Q.T @ Q
    try:
        QtQ_inv = np.linalg.inv(QtQ + 1e-8 * np.eye(k))
    except np.linalg.LinAlgError:
        QtQ_inv = np.linalg.pinv(QtQ)
    D = np.diag(np.sqrt(np.maximum(1e-12, np.diag(QtQ_inv))))
    A = Q @ D
    return loadings @ A


@dataclass
class _TreeNode:
    value: float = 0.0
    feature: int = -1
    threshold: float = 0.0
    left: Optional[_TreeNode] = None
    right: Optional[_TreeNode] = None


class VectorizedGBDT:
    """Fast pure-NumPy Gradient Boosted Regression Trees using quantile-binned splits."""

    def __init__(
        self,
        n_estimators: int = 32,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 10,
        n_bins: int = 14,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_bins = n_bins
        self.base_value: float = 0.0
        self.trees: list[_TreeNode] = []

    def _fit_tree(
        self,
        X: np.ndarray,
        bins: np.ndarray,
        thresholds_list: list[np.ndarray],
        residuals: np.ndarray,
        idx: np.ndarray,
        depth: int,
    ) -> _TreeNode:
        val = float(np.mean(residuals[idx]))
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return _TreeNode(value=val)

        r_sub = residuals[idx]
        total_sum = float(np.sum(r_sub))
        total_cnt = len(idx)
        parent_score = (total_sum ** 2) / total_cnt

        best_gain = 1e-7
        best_feat = -1
        best_thresh = 0.0

        n_features = X.shape[1]
        for f in range(n_features):
            th = thresholds_list[f]
            if len(th) == 0:
                continue
            b_idx = bins[idx, f]
            n_b = len(th) + 1
            counts = np.bincount(b_idx, minlength=n_b)
            sums = np.bincount(b_idx, weights=r_sub, minlength=n_b)

            left_cnt = np.cumsum(counts[:-1])
            left_sum = np.cumsum(sums[:-1])
            right_cnt = total_cnt - left_cnt
            right_sum = total_sum - left_sum

            valid = (left_cnt >= self.min_samples_leaf) & (right_cnt >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            gains = np.full(len(th), -np.inf, dtype=float)
            gains[valid] = (
                (left_sum[valid] ** 2) / left_cnt[valid]
                + (right_sum[valid] ** 2) / right_cnt[valid]
                - parent_score
            )
            local_best = int(np.argmax(gains))
            if gains[local_best] > best_gain:
                best_gain = float(gains[local_best])
                best_feat = f
                best_thresh = float(th[local_best])

        if best_feat == -1:
            return _TreeNode(value=val)

        mask_left = X[idx, best_feat] <= best_thresh
        left_idx = idx[mask_left]
        right_idx = idx[~mask_left]
        if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
            return _TreeNode(value=val)

        return _TreeNode(
            value=val,
            feature=best_feat,
            threshold=best_thresh,
            left=self._fit_tree(X, bins, thresholds_list, residuals, left_idx, depth + 1),
            right=self._fit_tree(X, bins, thresholds_list, residuals, right_idx, depth + 1),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> VectorizedGBDT:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n, p = X.shape
        self.base_value = float(np.mean(y)) if n > 0 else 0.0
        self.trees = []
        if n < 2 * self.min_samples_leaf or p == 0:
            return self

        thresholds_list: list[np.ndarray] = []
        bins = np.zeros((n, p), dtype=np.int32)
        q_points = np.linspace(0.05, 0.95, self.n_bins)
        for f in range(p):
            col = X[:, f]
            th = np.unique(np.quantile(col, q_points))
            if len(th) > 1:
                th = th[:-1] if len(th) > self.n_bins else th
            thresholds_list.append(th)
            if len(th) > 0:
                bins[:, f] = np.searchsorted(th, col, side="right")

        preds = np.full(n, self.base_value, dtype=float)
        all_idx = np.arange(n, dtype=np.int32)
        for _ in range(self.n_estimators):
            residuals = y - preds
            tree = self._fit_tree(X, bins, thresholds_list, residuals, all_idx, 0)
            self.trees.append(tree)
            preds += self.learning_rate * self._predict_tree_batch(tree, X)
        return self

    def _predict_tree_batch(self, node: _TreeNode, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=float)

        def _walk(cur: _TreeNode, idx: np.ndarray) -> None:
            if cur.feature == -1 or cur.left is None or cur.right is None:
                out[idx] = cur.value
                return
            mask = X[idx, cur.feature] <= cur.threshold
            if np.any(mask):
                _walk(cur.left, idx[mask])
            if np.any(~mask):
                _walk(cur.right, idx[~mask])

        _walk(node, np.arange(X.shape[0], dtype=np.int32))
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        preds = np.full(X.shape[0], self.base_value, dtype=float)
        for tree in self.trees:
            preds += self.learning_rate * self._predict_tree_batch(tree, X)
        return preds

    def cross_val_r2(self, X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42) -> float:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n = len(y)
        if n < 20 or X.shape[1] == 0:
            return 0.0
        k = max(2, min(k, n // 5))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        folds = np.array_split(perm, k)
        oof = np.zeros(n, dtype=float)
        for fold_idx in range(k):
            val_idx = folds[fold_idx]
            train_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
            model = VectorizedGBDT(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                n_bins=self.n_bins,
            )
            model.fit(X[train_idx], y[train_idx])
            oof[val_idx] = model.predict(X[val_idx])
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot < 1e-12:
            return 0.0
        ss_res = float(np.sum((y - oof) ** 2))
        return float(1.0 - ss_res / ss_tot)

    def permutation_importance(
        self,
        X: np.ndarray,
        y: np.ndarray,
        k: int = 4,
        n_repeats: int = 4,
        seed: int = 42,
    ) -> np.ndarray:
        """Compute out-of-fold CV permutation importance (drop in R^2 when feature is shuffled)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n, p = X.shape
        if n < 20 or p == 0:
            return np.zeros(p, dtype=float)
        k = max(2, min(k, n // 5))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        folds = np.array_split(perm, k)
        importances = np.zeros(p, dtype=float)

        for fold_idx in range(k):
            val_idx = folds[fold_idx]
            train_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
            model = VectorizedGBDT(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                n_bins=self.n_bins,
            )
            model.fit(X[train_idx], y[train_idx])
            y_val = y[val_idx]
            ss_tot = float(np.sum((y_val - np.mean(y_val)) ** 2))
            if ss_tot < 1e-12:
                continue
            base_r2 = 1.0 - float(np.sum((y_val - model.predict(X[val_idx])) ** 2)) / ss_tot
            X_val = X[val_idx].copy()
            for f in range(p):
                drops: list[float] = []
                orig_col = X_val[:, f].copy()
                for _ in range(n_repeats):
                    X_val[:, f] = rng.permutation(orig_col)
                    perm_r2 = 1.0 - float(np.sum((y_val - model.predict(X_val)) ** 2)) / ss_tot
                    drops.append(max(0.0, base_r2 - perm_r2))
                X_val[:, f] = orig_col
                importances[f] += float(np.mean(drops))
        return importances / k

    def cross_val_r2_and_importance(
        self,
        X: np.ndarray,
        y: np.ndarray,
        k: int = 3,
        n_repeats: int = 2,
        seed: int = 42,
    ) -> tuple[float, np.ndarray]:
        """Single-pass k-fold CV computing both out-of-fold R^2 and permutation importance."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n, p = X.shape
        if n < 20 or p == 0:
            return 0.0, np.zeros(p, dtype=float)
        k = max(2, min(k, n // 5))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        folds = np.array_split(perm, k)
        oof = np.zeros(n, dtype=float)
        importances = np.zeros(p, dtype=float)

        for fold_idx in range(k):
            val_idx = folds[fold_idx]
            train_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
            model = VectorizedGBDT(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                n_bins=self.n_bins,
            )
            model.fit(X[train_idx], y[train_idx])
            preds_val = model.predict(X[val_idx])
            oof[val_idx] = preds_val

            y_val = y[val_idx]
            ss_tot_v = float(np.sum((y_val - np.mean(y_val)) ** 2))
            if ss_tot_v < 1e-12:
                continue
            base_r2 = 1.0 - float(np.sum((y_val - preds_val) ** 2)) / ss_tot_v
            X_val = X[val_idx].copy()
            for f in range(p):
                drops: list[float] = []
                orig_col = X_val[:, f].copy()
                for _ in range(n_repeats):
                    X_val[:, f] = rng.permutation(orig_col)
                    perm_r2 = 1.0 - float(np.sum((y_val - model.predict(X_val)) ** 2)) / ss_tot_v
                    drops.append(max(0.0, base_r2 - perm_r2))
                X_val[:, f] = orig_col
                importances[f] += float(np.mean(drops))

        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        cv_r2 = float(1.0 - float(np.sum((y - oof) ** 2)) / ss_tot) if ss_tot >= 1e-12 else 0.0
        return cv_r2, importances / k


def linear_cv_r2(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42) -> float:
    """Compute k-fold cross-validated R^2 for OLS linear regression."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n, p = X.shape
    if n < p + 8 or p == 0:
        return 0.0
    k = max(2, min(k, n // 4))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    oof = np.zeros(n, dtype=float)
    for fold_idx in range(k):
        val_idx = folds[fold_idx]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
        X_tr = np.column_stack([np.ones(len(train_idx)), X[train_idx]])
        coef, _, _, _ = np.linalg.lstsq(X_tr, y[train_idx], rcond=None)
        X_va = np.column_stack([np.ones(len(val_idx)), X[val_idx]])
        oof[val_idx] = X_va @ coef
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - float(np.sum((y - oof) ** 2)) / ss_tot)


def compute_construct_scores(
    df: pd.DataFrame,
    constructs: list[Construct],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Compute standardized composite/first-PC scores for each construct available in df."""
    scores: dict[str, np.ndarray] = {}
    meta: dict[str, dict[str, Any]] = {}

    for c in constructs:
        declared = list(c.indicators)
        present = [col for col in declared if col in df.columns]
        if not present and c.name in df.columns:
            present = [c.name]
        if not present and c.id in df.columns:
            present = [c.id]

        if not present:
            meta[c.id] = {
                "present_indicators": [],
                "missing_indicators": declared,
                "coverage": 0.0,
                "loadings": {},
            }
            continue

        if len(present) == 1:
            z = safe_zscore(df[present[0]].to_numpy(dtype=float))
            scores[c.id] = z
            meta[c.id] = {
                "present_indicators": present,
                "missing_indicators": [x for x in declared if x not in present],
                "coverage": round(len(present) / max(1, len(declared)), 3),
                "loadings": {present[0]: 1.0},
            }
            continue

        mat = np.column_stack([safe_zscore(df[col].to_numpy(dtype=float)) for col in present])
        try:
            u, s, vt = np.linalg.svd(mat, full_matrices=False)
            raw_score = u[:, 0] * s[0]
            # Align sign so average correlation with indicators is positive
            corrs = [
                float(np.corrcoef(raw_score, mat[:, j])[0, 1]) if np.std(raw_score) > 1e-12 else 0.0
                for j in range(mat.shape[1])
            ]
            if np.nanmean(corrs) < 0:
                raw_score = -raw_score
            z = safe_zscore(raw_score)
        except Exception:
            z = safe_zscore(np.mean(mat, axis=1))

        loadings = {}
        for j, col in enumerate(present):
            if np.std(z) > 1e-12 and np.std(mat[:, j]) > 1e-12:
                ld = float(np.corrcoef(z, mat[:, j])[0, 1])
            else:
                ld = 0.0
            loadings[col] = round(ld, 4)

        scores[c.id] = z
        meta[c.id] = {
            "present_indicators": present,
            "missing_indicators": [x for x in declared if x not in present],
            "coverage": round(len(present) / max(1, len(declared)), 3),
            "loadings": loadings,
        }

    return pd.DataFrame(scores), meta


def build_causal_nx_graph(constructs: list[Construct], edges: list[Edge]) -> nx.DiGraph:
    """Build directed graph from structural ('direct' and 'mediates') edges."""
    g = nx.DiGraph()
    for c in constructs:
        g.add_node(c.id)
    for e in edges:
        if e.relation_type in {"direct", "mediates"} and e.source_id in g and e.target_id in g:
            if e.source_id != e.target_id:
                g.add_edge(e.source_id, e.target_id, edge_id=e.id)
    return g


def check_dag_acyclic(constructs: list[Construct], edges: list[Edge]) -> tuple[bool, list[str]]:
    """Return (is_acyclic, cycle_nodes) for the structural subgraph."""
    g = build_causal_nx_graph(constructs, edges)
    if nx.is_directed_acyclic_graph(g):
        return True, []
    try:
        cyc = nx.find_cycle(g)
        nodes = [u for u, _ in cyc]
        return False, nodes
    except Exception:
        return False, []


def assign_layered_positions(
    constructs: list[Construct],
    edges: list[Edge],
    x_start: float = 130.0,
    x_step: float = 240.0,
    y_center: float = 280.0,
    y_step: float = 125.0,
) -> None:
    """Assign clean left-to-right topological layer coordinates to constructs in-place."""
    if not constructs:
        return
    g = nx.DiGraph()
    for c in constructs:
        g.add_node(c.id)
    for e in edges:
        if e.relation_type in {"direct", "mediates"} and e.source_id in g and e.target_id in g:
            if e.source_id != e.target_id:
                g.add_edge(e.source_id, e.target_id)

    # Remove back-edges if cycle exists just for layout safety
    while not nx.is_directed_acyclic_graph(g):
        cyc = nx.find_cycle(g)
        g.remove_edge(*cyc[-1])

    layers: dict[str, int] = {}
    for node in nx.topological_sort(g):
        preds = list(g.predecessors(node))
        layers[node] = (max(layers[p] for p in preds) + 1) if preds else 0

    # Place moderators slightly offset between source & target or in layer 0/1
    c_map = {c.id: c for c in constructs}
    for e in edges:
        if e.relation_type == "moderates" and e.source_id in layers and e.target_id in layers:
            if g.in_degree(e.source_id) == 0 and g.out_degree(e.source_id) == 0:
                layers[e.source_id] = max(0, layers[e.target_id] - 1)

    max_layer = max(layers.values()) if layers else 0
    for c in constructs:
        if c.role == "outcome" and g.out_degree(c.id) == 0 and max_layer >= 1:
            layers[c.id] = max(layers[c.id], max_layer)

    by_layer: dict[int, list[Construct]] = {}
    for c in constructs:
        lyr = layers.get(c.id, 0)
        by_layer.setdefault(lyr, []).append(c)

    for lyr, items in sorted(by_layer.items()):
        items.sort(key=lambda item: (item.role == "moderator", item.name.lower()))
        n_items = len(items)
        y0 = y_center - 0.5 * (n_items - 1) * y_step
        for idx, item in enumerate(items):
            item.x = round(x_start + lyr * x_step, 1)
            item.y = round(max(70.0, y0 + idx * y_step), 1)
