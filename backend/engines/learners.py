"""Unified pure-NumPy/SciPy & R learner library for quantitative and qualitative prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import optimize

from ..r_runtime import R_LEARNER_CATALOG, fit_predict_r_learner

try:
    import sklearn
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge

    HAS_SKLEARN = True
    SKLEARN_VERSION: Optional[str] = getattr(sklearn, "__version__", "unknown")
except ImportError:
    HAS_SKLEARN = False
    SKLEARN_VERSION = None

try:
    import joblib  # noqa: F401

    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False


def get_python_backend_info() -> dict[str, Any]:
    """Report active Python ML backend (scikit-learn hybrid vs pure NumPy/SciPy fallback)."""
    return {
        "engine": "scikit-learn" if HAS_SKLEARN else "numpy_scipy",
        "engine_label": f"Python scikit-learn {SKLEARN_VERSION}" if HAS_SKLEARN else "Python NumPy/SciPy (Pure Native)",
        "has_sklearn": HAS_SKLEARN,
        "sklearn_version": SKLEARN_VERSION,
        "has_joblib": HAS_JOBLIB,
    }


NATIVE_LEARNER_CATALOG: dict[str, dict[str, str]] = {
    "prevalence": {
        "id": "prevalence",
        "name": "Prevalence / Mean Baseline",
        "family": "baseline",
        "description": "Intercept-only baseline predicting empirical class prevalence (qualitative) or sample mean (quantitative), equivalent to SL.mean.",
    },
    "glm": {
        "id": "glm",
        "name": "Logistic / Linear Regression (GLM)",
        "family": "linear",
        "description": "Unpenalized Logistic (binomial logit) / Multinomial classification or OLS linear regression.",
    },
    "ridge": {
        "id": "ridge",
        "name": "Ridge Regression (L2)",
        "family": "linear",
        "description": "L2-penalized logistic or linear regression tuned via Inner CV.",
    },
    "lasso": {
        "id": "lasso",
        "name": "Lasso Regression (L1)",
        "family": "linear",
        "description": "Sparse L1-penalized logistic or linear regression via coordinate descent.",
    },
    "elastic_net": {
        "id": "elastic_net",
        "name": "Elastic Net (L1 + L2)",
        "family": "linear",
        "description": "Combined L1 + L2 shrinkage balancing sparsity and correlated predictors.",
    },
    "gam": {
        "id": "gam",
        "name": "Generalized Additive Model (GAM)",
        "family": "additive_spline",
        "description": "Penalized cubic-spline GAM (binomial logit for binary 0/1 outcomes, gaussian for continuous) tuned via Inner CV.",
    },
    "random_forest": {
        "id": "random_forest",
        "name": "Random Forest",
        "family": "tree_ensemble",
        "description": "Bootstrap ensemble of random-subspace decision trees (MSE / Gini impurity).",
    },
    "xgboost_gbdt": {
        "id": "xgboost_gbdt",
        "name": "XGBoost (Regularized GBDT)",
        "family": "boosting",
        "description": "Second-order Newton gradient boosted trees with L2 leaf regularization & column subsampling.",
    },
}

HYPERPARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "prevalence": [{}],
    "glm": [{}],
    "ridge": [{"lam": 0.1}, {"lam": 1.0}, {"lam": 10.0}],
    "lasso": [{"lam": 0.005}, {"lam": 0.025}, {"lam": 0.08}],
    "elastic_net": [
        {"lam": 0.01, "l1_ratio": 0.5},
        {"lam": 0.04, "l1_ratio": 0.5},
        {"lam": 0.02, "l1_ratio": 0.25},
    ],
    "gam": [
        {"smooth_lam": 0.5, "n_knots": 3},
        {"smooth_lam": 3.0, "n_knots": 3},
        {"smooth_lam": 15.0, "n_knots": 3},
    ],
    "random_forest": [
        {"max_depth": 4, "min_samples_leaf": 6, "n_estimators": 15},
        {"max_depth": 6, "min_samples_leaf": 10, "n_estimators": 15},
    ],
    "xgboost_gbdt": [
        {"max_depth": 2, "learning_rate": 0.08, "reg_lambda": 2.0, "n_estimators": 18},
        {"max_depth": 3, "learning_rate": 0.10, "reg_lambda": 1.0, "n_estimators": 18},
    ],
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(np.clip(shifted, -20.0, 20.0))
    return exps / np.sum(exps, axis=1, keepdims=True)


def _soft_threshold(val: float, thresh: float) -> float:
    if val > thresh:
        return val - thresh
    if val < -thresh:
        return val + thresh
    return 0.0


class LinearLogisticCore:
    """Unified L2-regularized GLM / Ridge solver for quantitative and qualitative responses."""

    def __init__(self, task_type: str, n_classes: int = 2, lam: float = 1e-4) -> None:
        self.task_type = task_type
        self.n_classes = max(2, int(n_classes)) if task_type == "qualitative" else 1
        self.lam = float(lam)
        self.weights: Optional[np.ndarray] = None
        self.intercept: Any = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearLogisticCore:
        X = np.asarray(X, dtype=float)
        n, p = X.shape
        if n == 0:
            self.weights = np.zeros(p)
            return self

        if self.task_type == "quantitative":
            y_arr = np.asarray(y, dtype=float)
            if p == 0:
                self.intercept = float(np.mean(y_arr))
                self.weights = np.zeros(0)
                return self
            x_mean = np.mean(X, axis=0)
            y_mean = float(np.mean(y_arr))
            Xc = X - x_mean
            yc = y_arr - y_mean
            XtX = Xc.T @ Xc + max(1e-6, self.lam) * np.eye(p)
            w = np.linalg.solve(XtX, Xc.T @ yc)
            self.weights = w
            self.intercept = float(y_mean - np.dot(x_mean, w))
            return self

        # Qualitative: binary or multiclass logistic with L-BFGS-B
        y_int = np.asarray(y, dtype=int)
        if p == 0:
            counts = np.bincount(y_int, minlength=self.n_classes).astype(float)
            probs = (counts + 1e-2) / (np.sum(counts) + 1e-2 * self.n_classes)
            self.intercept = probs
            self.weights = np.zeros((0, self.n_classes))
            return self

        if self.n_classes == 2:
            y_bin = (y_int == 1).astype(float)
            theta0 = np.zeros(p + 1, dtype=float)
            reg = max(1e-5, self.lam) / max(1, n)

            def _obj_bin(theta: np.ndarray) -> tuple[float, np.ndarray]:
                b0, w = theta[0], theta[1:]
                logits = b0 + X @ w
                probs = _sigmoid(logits)
                eps = 1e-9
                loss = -np.mean(y_bin * np.log(probs + eps) + (1.0 - y_bin) * np.log(1.0 - probs + eps))
                loss += 0.5 * reg * float(np.sum(w ** 2))
                diff = (probs - y_bin) / max(1, n)
                g0 = float(np.sum(diff))
                gw = X.T @ diff + reg * w
                return float(loss), np.concatenate([[g0], gw])

            res = optimize.minimize(_obj_bin, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 150})
            self.intercept = float(res.x[0])
            self.weights = res.x[1:]
            return self

        # Multiclass softmax
        K = self.n_classes
        Y_oh = np.eye(K, dtype=float)[y_int]
        theta0 = np.zeros((p + 1) * K, dtype=float)
        reg = max(1e-5, self.lam) / max(1, n)

        def _obj_multi(theta: np.ndarray) -> tuple[float, np.ndarray]:
            mat = theta.reshape(p + 1, K)
            b0, W = mat[0], mat[1:]
            probs = _softmax(b0 + X @ W)
            loss = -np.mean(np.sum(Y_oh * np.log(probs + 1e-9), axis=1)) + 0.5 * reg * float(np.sum(W ** 2))
            diff = (probs - Y_oh) / max(1, n)
            gb = np.sum(diff, axis=0)
            gW = X.T @ diff + reg * W
            return float(loss), np.vstack([gb, gW]).ravel()

        res = optimize.minimize(_obj_multi, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 160})
        mat = res.x.reshape(p + 1, K)
        self.intercept = mat[0]
        self.weights = mat[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.task_type == "quantitative":
            if X.shape[1] == 0 or self.weights is None or len(self.weights) == 0:
                return np.full(X.shape[0], float(self.intercept), dtype=float)
            return float(self.intercept) + X @ self.weights

        if X.shape[1] == 0 or self.weights is None or self.weights.size == 0:
            probs = np.asarray(self.intercept, dtype=float)
            return np.tile(probs, (X.shape[0], 1))

        if self.n_classes == 2:
            p1 = _sigmoid(float(self.intercept) + X @ self.weights)
            p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
            return np.column_stack([1.0 - p1, p1])

        probs = _softmax(self.intercept + X @ self.weights)
        probs = np.clip(probs, 1e-6, 1.0)
        return probs / np.sum(probs, axis=1, keepdims=True)


class ElasticNetCore:
    """Coordinate-descent Lasso / Elastic Net solver for quantitative & qualitative outcomes."""

    def __init__(
        self,
        task_type: str,
        n_classes: int = 2,
        lam: float = 0.02,
        l1_ratio: float = 0.5,
        max_iter: int = 80,
    ) -> None:
        self.task_type = task_type
        self.n_classes = max(2, int(n_classes)) if task_type == "qualitative" else 1
        self.lam = float(lam)
        self.l1_ratio = float(l1_ratio)
        self.max_iter = max_iter
        self.models: list[tuple[float, np.ndarray]] = []
        self.fallback_probs: Optional[np.ndarray] = None

    def _fit_cd_linear(self, X: np.ndarray, y: np.ndarray, sample_w: Optional[np.ndarray] = None) -> tuple[float, np.ndarray]:
        n, p = X.shape
        sw = np.ones(n, dtype=float) if sample_w is None else np.asarray(sample_w, dtype=float)
        sw_sum = max(1e-9, float(np.sum(sw)))
        x_mean = np.sum(X * sw[:, None], axis=0) / sw_sum
        y_mean = float(np.sum(y * sw) / sw_sum)
        Xc = X - x_mean
        yc = y - y_mean

        w = np.zeros(p, dtype=float)
        if p == 0:
            return y_mean, w
        col_norm = np.sum((Xc ** 2) * sw[:, None], axis=0) / sw_sum
        l1 = self.lam * self.l1_ratio
        l2 = self.lam * (1.0 - self.l1_ratio)

        r = yc.copy()
        for _ in range(self.max_iter):
            max_delta = 0.0
            for j in range(p):
                if col_norm[j] < 1e-12:
                    continue
                old_wj = w[j]
                r_no_j = r + old_wj * Xc[:, j]
                rho = float(np.sum(sw * Xc[:, j] * r_no_j) / sw_sum)
                new_wj = _soft_threshold(rho, l1) / (col_norm[j] + l2 + 1e-12)
                if new_wj != old_wj:
                    w[j] = new_wj
                    r = r_no_j - new_wj * Xc[:, j]
                    max_delta = max(max_delta, abs(new_wj - old_wj))
            if max_delta < 1e-5:
                break

        b0 = float(y_mean - np.dot(x_mean, w))
        return b0, w

    def _fit_binary_logistic(self, X: np.ndarray, y_bin: np.ndarray) -> tuple[float, np.ndarray]:
        n, p = X.shape
        pos_rate = float(np.clip(np.mean(y_bin), 0.01, 0.99))
        b0 = float(np.log(pos_rate / (1.0 - pos_rate)))
        w = np.zeros(p, dtype=float)
        if p == 0:
            return b0, w

        # Proximal Newton (IRLS + Coordinate Descent)
        for _ in range(8):
            eta = np.clip(b0 + X @ w, -10.0, 10.0)
            prob = _sigmoid(eta)
            wt = np.maximum(1e-3, prob * (1.0 - prob))
            z = eta + (y_bin - prob) / wt
            b0_new, w_new = self._fit_cd_linear(X, z, sample_w=wt)
            if np.max(np.abs(w_new - w)) < 1e-4 and abs(b0_new - b0) < 1e-4:
                b0, w = b0_new, w_new
                break
            b0, w = b0_new, w_new
        return b0, w

    def fit(self, X: np.ndarray, y: np.ndarray) -> ElasticNetCore:
        X = np.asarray(X, dtype=float)
        self.models = []
        if self.task_type == "quantitative":
            b0, w = self._fit_cd_linear(X, np.asarray(y, dtype=float))
            self.models = [(b0, w)]
            return self

        y_int = np.asarray(y, dtype=int)
        if X.shape[1] == 0:
            counts = np.bincount(y_int, minlength=self.n_classes).astype(float)
            self.fallback_probs = (counts + 1e-2) / (np.sum(counts) + 1e-2 * self.n_classes)
            return self

        if self.n_classes == 2:
            b0, w = self._fit_binary_logistic(X, (y_int == 1).astype(float))
            self.models = [(b0, w)]
            return self

        for k in range(self.n_classes):
            b0, w = self._fit_binary_logistic(X, (y_int == k).astype(float))
            self.models.append((b0, w))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.task_type == "quantitative":
            b0, w = self.models[0]
            return b0 + (X @ w if X.shape[1] > 0 else 0.0)

        if self.fallback_probs is not None:
            return np.tile(self.fallback_probs, (X.shape[0], 1))

        if self.n_classes == 2:
            b0, w = self.models[0]
            p1 = np.clip(_sigmoid(b0 + X @ w), 1e-6, 1.0 - 1e-6)
            return np.column_stack([1.0 - p1, p1])

        probs = np.column_stack([_sigmoid(b0 + X @ w) for b0, w in self.models])
        probs = np.clip(probs, 1e-6, 1.0)
        return probs / np.sum(probs, axis=1, keepdims=True)


@dataclass
class _RFNode:
    pred: Any
    feature: int = -1
    threshold: float = 0.0
    left: Optional[_RFNode] = None
    right: Optional[_RFNode] = None


class RandomForestModel:
    """Fast quantile-binned Random Forest for quantitative regression & Gini classification."""

    def __init__(
        self,
        task_type: str,
        n_classes: int = 2,
        n_estimators: int = 15,
        max_depth: int = 5,
        min_samples_leaf: int = 8,
        n_bins: int = 10,
        seed: int = 42,
    ) -> None:
        self.task_type = task_type
        self.n_classes = max(2, int(n_classes)) if task_type == "qualitative" else 1
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_bins = n_bins
        self.seed = seed
        self.trees: list[_RFNode] = []

    def _leaf_value(self, y: np.ndarray, idx: np.ndarray) -> Any:
        if self.task_type == "quantitative":
            return float(np.mean(y[idx]))
        counts = np.bincount(y[idx].astype(int), minlength=self.n_classes).astype(float)
        probs = (counts + 0.25 / self.n_classes) / (len(idx) + 0.25)
        return probs

    def _fit_tree(
        self,
        X: np.ndarray,
        bins: np.ndarray,
        thresholds: list[np.ndarray],
        y: np.ndarray,
        idx: np.ndarray,
        depth: int,
        rng: np.random.Generator,
        mtry: int,
    ) -> _RFNode:
        leaf_pred = self._leaf_value(y, idx)
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return _RFNode(pred=leaf_pred)

        p = X.shape[1]
        feat_subset = rng.choice(p, size=min(mtry, p), replace=False)
        total_cnt = len(idx)
        best_gain = 1e-7
        best_feat = -1
        best_thresh = 0.0

        if self.task_type == "quantitative":
            y_sub = y[idx]
            total_sum = float(np.sum(y_sub))
            parent_score = (total_sum ** 2) / total_cnt
            for f in feat_subset:
                th = thresholds[f]
                if len(th) == 0:
                    continue
                b_idx = bins[idx, f]
                n_b = len(th) + 1
                cnt = np.bincount(b_idx, minlength=n_b)
                sums = np.bincount(b_idx, weights=y_sub, minlength=n_b)
                lc = np.cumsum(cnt[:-1])
                ls = np.cumsum(sums[:-1])
                rc = total_cnt - lc
                rs = total_sum - ls
                valid = (lc >= self.min_samples_leaf) & (rc >= self.min_samples_leaf)
                if not np.any(valid):
                    continue
                gains = np.full(len(th), -np.inf)
                gains[valid] = (ls[valid] ** 2) / lc[valid] + (rs[valid] ** 2) / rc[valid] - parent_score
                loc = int(np.argmax(gains))
                if gains[loc] > best_gain:
                    best_gain = float(gains[loc])
                    best_feat = int(f)
                    best_thresh = float(th[loc])
        else:
            y_sub = y[idx].astype(int)
            tot_counts = np.bincount(y_sub, minlength=self.n_classes).astype(float)
            parent_score = float(np.sum(tot_counts ** 2)) / total_cnt
            for f in feat_subset:
                th = thresholds[f]
                if len(th) == 0:
                    continue
                b_idx = bins[idx, f]
                n_b = len(th) + 1
                cnt = np.bincount(b_idx, minlength=n_b)
                lc = np.cumsum(cnt[:-1])
                rc = total_cnt - lc
                valid = (lc >= self.min_samples_leaf) & (rc >= self.min_samples_leaf)
                if not np.any(valid):
                    continue
                score_sum = np.zeros(len(th), dtype=float)
                for k in range(self.n_classes):
                    k_mask = (y_sub == k).astype(float)
                    k_bins = np.bincount(b_idx, weights=k_mask, minlength=n_b)
                    lk = np.cumsum(k_bins[:-1])
                    rk = tot_counts[k] - lk
                    score_sum[valid] += (lk[valid] ** 2) / lc[valid] + (rk[valid] ** 2) / rc[valid]
                gains = np.full(len(th), -np.inf)
                gains[valid] = score_sum[valid] - parent_score
                loc = int(np.argmax(gains))
                if gains[loc] > best_gain:
                    best_gain = float(gains[loc])
                    best_feat = int(f)
                    best_thresh = float(th[loc])

        if best_feat == -1:
            return _RFNode(pred=leaf_pred)

        mask_l = X[idx, best_feat] <= best_thresh
        l_idx, r_idx = idx[mask_l], idx[~mask_l]
        if len(l_idx) < self.min_samples_leaf or len(r_idx) < self.min_samples_leaf:
            return _RFNode(pred=leaf_pred)

        return _RFNode(
            pred=leaf_pred,
            feature=best_feat,
            threshold=best_thresh,
            left=self._fit_tree(X, bins, thresholds, y, l_idx, depth + 1, rng, mtry),
            right=self._fit_tree(X, bins, thresholds, y, r_idx, depth + 1, rng, mtry),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestModel:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, p = X.shape
        self.trees = []
        if n == 0 or p == 0:
            self.trees = [_RFNode(pred=self._leaf_value(y, np.arange(n)) if n else 0.0)]
            return self

        thresholds: list[np.ndarray] = []
        bins = np.zeros((n, p), dtype=np.int32)
        qs = np.linspace(0.06, 0.94, self.n_bins)
        for f in range(p):
            th = np.unique(np.quantile(X[:, f], qs))
            if len(th) > 1 and len(th) > self.n_bins:
                th = th[:-1]
            thresholds.append(th)
            if len(th) > 0:
                bins[:, f] = np.searchsorted(th, X[:, f], side="right")

        rng = np.random.default_rng(self.seed)
        mtry = max(1, int(round(np.sqrt(p))))
        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n, size=n, dtype=np.int32)
            self.trees.append(self._fit_tree(X, bins, thresholds, y, boot_idx, 0, rng, mtry))
        return self

    def _predict_tree(self, node: _RFNode, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if self.task_type == "quantitative":
            out = np.empty(n, dtype=float)
        else:
            out = np.empty((n, self.n_classes), dtype=float)

        def _walk(cur: _RFNode, idx: np.ndarray) -> None:
            if cur.feature == -1 or cur.left is None or cur.right is None:
                out[idx] = cur.pred
                return
            mask = X[idx, cur.feature] <= cur.threshold
            if np.any(mask):
                _walk(cur.left, idx[mask])
            if np.any(~mask):
                _walk(cur.right, idx[~mask])

        _walk(node, np.arange(n, dtype=np.int32))
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = [self._predict_tree(t, X) for t in self.trees]
        avg = np.mean(preds, axis=0)
        if self.task_type == "qualitative":
            avg = np.clip(avg, 1e-6, 1.0)
            avg /= np.sum(avg, axis=1, keepdims=True)
        return avg


class XGBoostGBDTModel:
    """Second-order Newton GBDT with L2 leaf regularization for quantitative & qualitative tasks."""

    def __init__(
        self,
        task_type: str,
        n_classes: int = 2,
        n_estimators: int = 18,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        reg_lambda: float = 1.0,
        min_samples_leaf: int = 8,
        n_bins: int = 10,
        seed: int = 42,
    ) -> None:
        self.task_type = task_type
        self.n_classes = max(2, int(n_classes)) if task_type == "qualitative" else 1
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.min_samples_leaf = min_samples_leaf
        self.n_bins = n_bins
        self.seed = seed
        self.base_scores: Any = 0.0
        self.trees: list[list[_RFNode]] = []

    def _fit_xgb_tree(
        self,
        X: np.ndarray,
        bins: np.ndarray,
        thresholds: list[np.ndarray],
        grad: np.ndarray,
        hess: np.ndarray,
        idx: np.ndarray,
        depth: int,
        rng: np.random.Generator,
    ) -> _RFNode:
        G_tot = float(np.sum(grad[idx]))
        H_tot = float(np.sum(hess[idx]))
        leaf_w = -G_tot / (H_tot + self.reg_lambda + 1e-9)
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return _RFNode(pred=leaf_w)

        p = X.shape[1]
        k_sub = max(1, int(np.ceil(0.8 * p)))
        feat_subset = rng.choice(p, size=k_sub, replace=False) if k_sub < p else np.arange(p)
        parent_gain = (G_tot ** 2) / (H_tot + self.reg_lambda + 1e-9)

        best_gain = 1e-6
        best_feat = -1
        best_thresh = 0.0
        g_sub = grad[idx]
        h_sub = hess[idx]

        for f in feat_subset:
            th = thresholds[f]
            if len(th) == 0:
                continue
            b_idx = bins[idx, f]
            n_b = len(th) + 1
            cnt = np.bincount(b_idx, minlength=n_b)
            g_bin = np.bincount(b_idx, weights=g_sub, minlength=n_b)
            h_bin = np.bincount(b_idx, weights=h_sub, minlength=n_b)

            lc = np.cumsum(cnt[:-1])
            rc = len(idx) - lc
            GL = np.cumsum(g_bin[:-1])
            HL = np.cumsum(h_bin[:-1])
            GR = G_tot - GL
            HR = H_tot - HL

            valid = (lc >= self.min_samples_leaf) & (rc >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            gains = np.full(len(th), -np.inf)
            gains[valid] = (
                (GL[valid] ** 2) / (HL[valid] + self.reg_lambda + 1e-9)
                + (GR[valid] ** 2) / (HR[valid] + self.reg_lambda + 1e-9)
                - parent_gain
            )
            loc = int(np.argmax(gains))
            if gains[loc] > best_gain:
                best_gain = float(gains[loc])
                best_feat = int(f)
                best_thresh = float(th[loc])

        if best_feat == -1:
            return _RFNode(pred=leaf_w)

        mask_l = X[idx, best_feat] <= best_thresh
        l_idx, r_idx = idx[mask_l], idx[~mask_l]
        if len(l_idx) < self.min_samples_leaf or len(r_idx) < self.min_samples_leaf:
            return _RFNode(pred=leaf_w)

        return _RFNode(
            pred=leaf_w,
            feature=best_feat,
            threshold=best_thresh,
            left=self._fit_xgb_tree(X, bins, thresholds, grad, hess, l_idx, depth + 1, rng),
            right=self._fit_xgb_tree(X, bins, thresholds, grad, hess, r_idx, depth + 1, rng),
        )

    def _pred_scalar_tree(self, node: _RFNode, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=float)

        def _walk(cur: _RFNode, idx: np.ndarray) -> None:
            if cur.feature == -1 or cur.left is None or cur.right is None:
                out[idx] = float(cur.pred)
                return
            mask = X[idx, cur.feature] <= cur.threshold
            if np.any(mask):
                _walk(cur.left, idx[mask])
            if np.any(~mask):
                _walk(cur.right, idx[~mask])

        _walk(node, np.arange(X.shape[0], dtype=np.int32))
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> XGBoostGBDTModel:
        X = np.asarray(X, dtype=float)
        n, p = X.shape
        self.trees = []

        if self.task_type == "quantitative":
            y_arr = np.asarray(y, dtype=float)
            self.base_scores = float(np.mean(y_arr)) if n else 0.0
            if n < 2 * self.min_samples_leaf or p == 0:
                return self
        else:
            y_int = np.asarray(y, dtype=int)
            if self.n_classes == 2:
                pos = float(np.clip(np.mean(y_int == 1), 0.01, 0.99)) if n else 0.5
                self.base_scores = float(np.log(pos / (1.0 - pos)))
                if n < 2 * self.min_samples_leaf or p == 0:
                    return self
            else:
                counts = np.bincount(y_int, minlength=self.n_classes).astype(float)
                priors = (counts + 0.5) / (n + 0.5 * self.n_classes)
                self.base_scores = np.log(priors)
                if n < 2 * self.min_samples_leaf or p == 0:
                    return self

        thresholds: list[np.ndarray] = []
        bins = np.zeros((n, p), dtype=np.int32)
        qs = np.linspace(0.06, 0.94, self.n_bins)
        for f in range(p):
            th = np.unique(np.quantile(X[:, f], qs))
            if len(th) > 1 and len(th) > self.n_bins:
                th = th[:-1]
            thresholds.append(th)
            if len(th) > 0:
                bins[:, f] = np.searchsorted(th, X[:, f], side="right")

        rng = np.random.default_rng(self.seed)
        all_idx = np.arange(n, dtype=np.int32)

        if self.task_type == "quantitative":
            y_arr = np.asarray(y, dtype=float)
            preds = np.full(n, float(self.base_scores), dtype=float)
            hess = np.ones(n, dtype=float)
            for _ in range(self.n_estimators):
                grad = preds - y_arr
                tree = self._fit_xgb_tree(X, bins, thresholds, grad, hess, all_idx, 0, rng)
                self.trees.append([tree])
                preds += self.learning_rate * self._pred_scalar_tree(tree, X)
            return self

        y_int = np.asarray(y, dtype=int)
        if self.n_classes == 2:
            y_bin = (y_int == 1).astype(float)
            raw = np.full(n, float(self.base_scores), dtype=float)
            for _ in range(self.n_estimators):
                p1 = _sigmoid(raw)
                grad = p1 - y_bin
                hess = np.maximum(1e-4, p1 * (1.0 - p1))
                tree = self._fit_xgb_tree(X, bins, thresholds, grad, hess, all_idx, 0, rng)
                self.trees.append([tree])
                raw += self.learning_rate * self._pred_scalar_tree(tree, X)
            return self

        Y_oh = np.eye(self.n_classes, dtype=float)[y_int]
        raw_mat = np.tile(np.asarray(self.base_scores, dtype=float), (n, 1))
        for _ in range(self.n_estimators):
            probs = _softmax(raw_mat)
            step_trees: list[_RFNode] = []
            for k in range(self.n_classes):
                grad = probs[:, k] - Y_oh[:, k]
                hess = np.maximum(1e-4, 2.0 * probs[:, k] * (1.0 - probs[:, k]))
                tree_k = self._fit_xgb_tree(X, bins, thresholds, grad, hess, all_idx, 0, rng)
                step_trees.append(tree_k)
                raw_mat[:, k] += self.learning_rate * self._pred_scalar_tree(tree_k, X)
            self.trees.append(step_trees)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        if self.task_type == "quantitative":
            preds = np.full(n, float(self.base_scores), dtype=float)
            for step in self.trees:
                preds += self.learning_rate * self._pred_scalar_tree(step[0], X)
            return preds

        if self.n_classes == 2:
            raw = np.full(n, float(self.base_scores), dtype=float)
            for step in self.trees:
                raw += self.learning_rate * self._pred_scalar_tree(step[0], X)
            p1 = np.clip(_sigmoid(raw), 1e-6, 1.0 - 1e-6)
            return np.column_stack([1.0 - p1, p1])

        raw_mat = np.tile(np.asarray(self.base_scores, dtype=float), (n, 1))
        for step in self.trees:
            for k in range(self.n_classes):
                raw_mat[:, k] += self.learning_rate * self._pred_scalar_tree(step[k], X)
        probs = _softmax(raw_mat)
        probs = np.clip(probs, 1e-6, 1.0)
        return probs / np.sum(probs, axis=1, keepdims=True)


def get_learner_grid(learner_id: str) -> list[dict[str, Any]]:
    """Return hyperparameter candidates for Inner CV tuning."""
    if learner_id in HYPERPARAM_GRIDS:
        return HYPERPARAM_GRIDS[learner_id]
    return [{}]


def get_learner_display_name(learner_id: str, custom_learners: Optional[dict[str, dict[str, str]]] = None) -> str:
    if learner_id in NATIVE_LEARNER_CATALOG:
        return NATIVE_LEARNER_CATALOG[learner_id]["name"]
    if learner_id in R_LEARNER_CATALOG:
        return R_LEARNER_CATALOG[learner_id]["name"]
    if custom_learners and learner_id in custom_learners:
        return custom_learners[learner_id].get("name", learner_id)
    return learner_id


class PrevalenceModel:
    """Intercept-only baseline predicting empirical class prevalence or sample mean (SL.mean)."""

    def __init__(self, task_type: str, n_classes: int = 2) -> None:
        self.task_type = task_type
        self.n_classes = max(2, int(n_classes)) if task_type == "qualitative" else 1
        self.mean_val: float = 0.0
        self.class_probs: np.ndarray = np.full(self.n_classes, 1.0 / self.n_classes, dtype=float)

    def fit(self, X: np.ndarray, y: np.ndarray) -> PrevalenceModel:
        if len(y) == 0:
            return self
        if self.task_type == "quantitative":
            self.mean_val = float(np.mean(np.asarray(y, dtype=float)))
        else:
            y_int = np.asarray(y, dtype=int)
            counts = np.bincount(y_int, minlength=self.n_classes).astype(float)
            self.class_probs = (counts + 1e-3) / (np.sum(counts) + 1e-3 * self.n_classes)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        n = np.asarray(X).shape[0]
        if self.task_type == "quantitative":
            return np.full(n, self.mean_val, dtype=float)
        return np.tile(self.class_probs, (n, 1))


class GAMModel:
    """Penalized cubic-spline Generalized Additive Model (binomial logit / multinomial / gaussian)."""

    def __init__(
        self,
        task_type: str,
        n_classes: int = 2,
        smooth_lam: float = 3.0,
        n_knots: int = 3,
    ) -> None:
        self.task_type = task_type
        self.n_classes = max(2, int(n_classes)) if task_type == "qualitative" else 1
        self.smooth_lam = float(smooth_lam)
        self.n_knots = max(1, int(n_knots))
        self.basis_specs: list[dict[str, Any]] = []
        self.penalties: np.ndarray = np.zeros(0, dtype=float)
        self.intercept: Any = 0.0
        self.weights: Optional[np.ndarray] = None

    def _fit_basis(self, X: np.ndarray) -> np.ndarray:
        n, p = X.shape
        self.basis_specs = []
        blocks: list[np.ndarray] = []
        pens: list[float] = []

        q_grid = np.linspace(0.20, 0.80, self.n_knots)
        for j in range(p):
            col = X[:, j]
            uniq = np.unique(col)
            blocks.append(col.reshape(-1, 1))
            pens.append(1e-3)
            if len(uniq) >= 6:
                knots = np.unique(np.quantile(col, q_grid))
                scales: list[float] = []
                for kn in knots:
                    h = np.maximum(0.0, col - kn) ** 3
                    sc = float(np.std(h))
                    if sc < 1e-6:
                        sc = 1.0
                    scales.append(sc)
                    blocks.append((h / sc).reshape(-1, 1))
                    pens.append(self.smooth_lam)
                self.basis_specs.append({"col": j, "knots": knots, "scales": scales})
            else:
                self.basis_specs.append({"col": j, "knots": np.array([]), "scales": []})

        self.penalties = np.array(pens, dtype=float)
        return np.hstack(blocks) if blocks else np.zeros((n, 0), dtype=float)

    def _transform_basis(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        blocks: list[np.ndarray] = []
        for spec in self.basis_specs:
            col = X[:, spec["col"]]
            blocks.append(col.reshape(-1, 1))
            for kn, sc in zip(spec["knots"], spec["scales"]):
                h = np.maximum(0.0, col - kn) ** 3
                blocks.append((h / sc).reshape(-1, 1))
        return np.hstack(blocks) if blocks else np.zeros((n, 0), dtype=float)

    def fit(self, X: np.ndarray, y: np.ndarray) -> GAMModel:
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        B = self._fit_basis(X)
        d = B.shape[1]

        if n == 0 or d == 0:
            if self.task_type == "quantitative":
                self.intercept = float(np.mean(y)) if n else 0.0
                self.weights = np.zeros(0)
            else:
                y_int = np.asarray(y, dtype=int)
                counts = np.bincount(y_int, minlength=self.n_classes).astype(float)
                self.intercept = (counts + 1e-2) / (np.sum(counts) + 1e-2 * self.n_classes)
                self.weights = np.zeros((0, self.n_classes))
            return self

        if self.task_type == "quantitative":
            y_arr = np.asarray(y, dtype=float)
            b_mean = np.mean(B, axis=0)
            y_mean = float(np.mean(y_arr))
            Bc = B - b_mean
            yc = y_arr - y_mean
            BtB = Bc.T @ Bc + np.diag(self.penalties)
            w = np.linalg.solve(BtB, Bc.T @ yc)
            self.weights = w
            self.intercept = float(y_mean - np.dot(b_mean, w))
            return self

        y_int = np.asarray(y, dtype=int)
        pen_vec = self.penalties / max(1, n)

        if self.n_classes == 2:
            y_bin = (y_int == 1).astype(float)
            theta0 = np.zeros(d + 1, dtype=float)

            def _obj_bin(theta: np.ndarray) -> tuple[float, np.ndarray]:
                b0, w = theta[0], theta[1:]
                probs = _sigmoid(b0 + B @ w)
                loss = -np.mean(y_bin * np.log(probs + 1e-9) + (1.0 - y_bin) * np.log(1.0 - probs + 1e-9))
                loss += 0.5 * float(np.sum(pen_vec * (w ** 2)))
                diff = (probs - y_bin) / max(1, n)
                g0 = float(np.sum(diff))
                gw = B.T @ diff + pen_vec * w
                return float(loss), np.concatenate([[g0], gw])

            res = optimize.minimize(_obj_bin, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 160})
            self.intercept = float(res.x[0])
            self.weights = res.x[1:]
            return self

        K = self.n_classes
        Y_oh = np.eye(K, dtype=float)[y_int]
        theta0 = np.zeros((d + 1) * K, dtype=float)

        def _obj_multi(theta: np.ndarray) -> tuple[float, np.ndarray]:
            mat = theta.reshape(d + 1, K)
            b0, W = mat[0], mat[1:]
            probs = _softmax(b0 + B @ W)
            loss = -np.mean(np.sum(Y_oh * np.log(probs + 1e-9), axis=1))
            loss += 0.5 * float(np.sum(pen_vec[:, None] * (W ** 2)))
            diff = (probs - Y_oh) / max(1, n)
            gb = np.sum(diff, axis=0)
            gW = B.T @ diff + pen_vec[:, None] * W
            return float(loss), np.vstack([gb, gW]).ravel()

        res = optimize.minimize(_obj_multi, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 160})
        mat = res.x.reshape(d + 1, K)
        self.intercept = mat[0]
        self.weights = mat[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        B = self._transform_basis(X)
        if self.task_type == "quantitative":
            if B.shape[1] == 0 or self.weights is None or len(self.weights) == 0:
                return np.full(X.shape[0], float(self.intercept), dtype=float)
            return float(self.intercept) + B @ self.weights

        if B.shape[1] == 0 or self.weights is None or self.weights.size == 0:
            probs = np.asarray(self.intercept, dtype=float)
            return np.tile(probs, (X.shape[0], 1))

        if self.n_classes == 2:
            p1 = np.clip(_sigmoid(float(self.intercept) + B @ self.weights), 1e-6, 1.0 - 1e-6)
            return np.column_stack([1.0 - p1, p1])

        probs = _softmax(self.intercept + B @ self.weights)
        probs = np.clip(probs, 1e-6, 1.0)
        return probs / np.sum(probs, axis=1, keepdims=True)


class _SklearnLearnerAdapter:
    """Adapter wrapping scikit-learn estimators with strict class-order alignment and finite probability audits."""

    def __init__(self, estimator: Any, task_type: str, n_classes: int = 2) -> None:
        self.estimator = estimator
        self.task_type = task_type
        self.n_classes = max(2, int(n_classes)) if task_type == "qualitative" else 1
        self._single_class_probs: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_SklearnLearnerAdapter":
        X_arr = np.asarray(X, dtype=float)
        if self.task_type == "quantitative":
            self.estimator.fit(X_arr, np.asarray(y, dtype=float))
            return self
        y_int = np.asarray(y, dtype=int)
        uniq = np.unique(y_int)
        if len(uniq) < 2:
            probs = np.full(self.n_classes, 1e-6, dtype=float)
            probs[int(uniq[0])] = 1.0 - 1e-6 * (self.n_classes - 1)
            self._single_class_probs = probs / np.sum(probs)
            return self
        self._single_class_probs = None
        self.estimator.fit(X_arr, y_int)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        n = len(X_arr)
        if self.task_type == "quantitative":
            out = np.asarray(self.estimator.predict(X_arr), dtype=float).ravel()
            if not np.isfinite(out).all():
                raise ValueError("Non-finite predictions returned by sklearn regressor.")
            return out

        if self._single_class_probs is not None:
            return np.tile(self._single_class_probs, (n, 1))

        raw_p = np.asarray(self.estimator.predict_proba(X_arr), dtype=float)
        out = np.full((n, self.n_classes), 1e-6, dtype=float)
        est_classes = np.asarray(self.estimator.classes_, dtype=int)
        for col_idx, cls_val in enumerate(est_classes):
            if 0 <= cls_val < self.n_classes:
                out[:, cls_val] = raw_p[:, col_idx]
        if not np.isfinite(out).all():
            raise ValueError("Non-finite probabilities returned by sklearn classifier.")
        out = np.clip(out, 1e-6, 1.0 - 1e-6)
        out /= np.sum(out, axis=1, keepdims=True)
        return out


def _validate_prediction_output(pred: np.ndarray, task_type: str, n_classes: int) -> np.ndarray:
    arr = np.asarray(pred, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Learner produced non-finite predictions.")
    if task_type == "qualitative":
        if arr.ndim == 1:
            p1 = np.clip(arr, 1e-6, 1.0 - 1e-6)
            arr = np.column_stack([1.0 - p1, p1])
        if arr.shape[1] != n_classes:
            raise ValueError(f"Expected {n_classes} probability columns, got {arr.shape[1]}.")
        arr = np.clip(arr, 1e-6, 1.0 - 1e-6)
        arr /= np.sum(arr, axis=1, keepdims=True)
    return arr


def fit_learner_model(
    learner_id: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    task_type: str,
    n_classes: int,
    hyperparams: Optional[dict[str, Any]] = None,
    seed: int = 42,
) -> Any:
    """Fit and return a serializable Python learner (uses scikit-learn when available, else NumPy/SciPy)."""
    hp = hyperparams or {}

    if HAS_SKLEARN and learner_id in {"prevalence", "glm", "ridge", "lasso", "elastic_net", "random_forest", "xgboost_gbdt"}:
        if task_type == "qualitative":
            if learner_id == "prevalence":
                est = DummyClassifier(strategy="prior")
            elif learner_id == "glm":
                est = LogisticRegression(C=1e4, max_iter=500)
            elif learner_id == "ridge":
                lam = max(1e-4, float(hp.get("lam", 1.0)))
                est = LogisticRegression(C=1.0 / lam, max_iter=500)
            elif learner_id == "lasso":
                lam = max(1e-4, float(hp.get("lam", 0.02)))
                c_val = 1.0 / max(1e-4, lam * max(1, len(X_train)) * 0.1)
                est = LogisticRegression(penalty="l1", solver="saga", C=c_val, max_iter=600, random_state=seed)
            elif learner_id == "elastic_net":
                lam = max(1e-4, float(hp.get("lam", 0.02)))
                c_val = 1.0 / max(1e-4, lam * max(1, len(X_train)) * 0.1)
                est = LogisticRegression(
                    penalty="elasticnet",
                    solver="saga",
                    l1_ratio=float(hp.get("l1_ratio", 0.5)),
                    C=c_val,
                    max_iter=600,
                    random_state=seed,
                )
            elif learner_id == "random_forest":
                est = RandomForestClassifier(
                    n_estimators=max(40, int(hp.get("n_estimators", 80))),
                    max_depth=hp.get("max_depth", 6),
                    min_samples_leaf=int(hp.get("min_samples_leaf", 8)),
                    random_state=seed,
                )
            else:  # xgboost_gbdt -> HistGradientBoostingClassifier
                est = HistGradientBoostingClassifier(
                    max_iter=max(40, int(hp.get("n_estimators", 60))),
                    learning_rate=float(hp.get("learning_rate", 0.08)),
                    max_depth=int(hp.get("max_depth", 3)),
                    l2_regularization=float(hp.get("reg_lambda", 1.0)),
                    early_stopping=False,
                    random_state=seed,
                )
        else:
            if learner_id == "prevalence":
                est = DummyRegressor(strategy="mean")
            elif learner_id == "glm":
                est = LinearRegression()
            elif learner_id == "ridge":
                est = Ridge(alpha=max(1e-4, float(hp.get("lam", 1.0))))
            elif learner_id == "lasso":
                est = Lasso(alpha=max(1e-4, float(hp.get("lam", 0.02))), max_iter=1000)
            elif learner_id == "elastic_net":
                est = ElasticNet(
                    alpha=max(1e-4, float(hp.get("lam", 0.02))),
                    l1_ratio=float(hp.get("l1_ratio", 0.5)),
                    max_iter=1000,
                )
            elif learner_id == "random_forest":
                est = RandomForestRegressor(
                    n_estimators=max(40, int(hp.get("n_estimators", 80))),
                    max_depth=hp.get("max_depth", 6),
                    min_samples_leaf=int(hp.get("min_samples_leaf", 8)),
                    random_state=seed,
                )
            else:  # xgboost_gbdt -> HistGradientBoostingRegressor
                est = HistGradientBoostingRegressor(
                    max_iter=max(40, int(hp.get("n_estimators", 60))),
                    learning_rate=float(hp.get("learning_rate", 0.08)),
                    max_depth=int(hp.get("max_depth", 3)),
                    l2_regularization=float(hp.get("reg_lambda", 1.0)),
                    early_stopping=False,
                    random_state=seed,
                )
        return _SklearnLearnerAdapter(est, task_type=task_type, n_classes=n_classes).fit(X_train, y_train)

    # Pure NumPy/SciPy fallback (and always used for penalized cubic-spline GAM)
    if learner_id == "prevalence":
        return PrevalenceModel(task_type, n_classes=n_classes).fit(X_train, y_train)
    if learner_id == "glm":
        return LinearLogisticCore(task_type, n_classes=n_classes, lam=1e-4).fit(X_train, y_train)
    if learner_id == "ridge":
        return LinearLogisticCore(task_type, n_classes=n_classes, lam=hp.get("lam", 1.0)).fit(X_train, y_train)
    if learner_id == "lasso":
        return ElasticNetCore(task_type, n_classes=n_classes, lam=hp.get("lam", 0.02), l1_ratio=1.0).fit(X_train, y_train)
    if learner_id == "elastic_net":
        return ElasticNetCore(
            task_type,
            n_classes=n_classes,
            lam=hp.get("lam", 0.02),
            l1_ratio=hp.get("l1_ratio", 0.5),
        ).fit(X_train, y_train)
    if learner_id == "gam":
        return GAMModel(
            task_type,
            n_classes=n_classes,
            smooth_lam=hp.get("smooth_lam", 3.0),
            n_knots=hp.get("n_knots", 3),
        ).fit(X_train, y_train)
    if learner_id == "random_forest":
        return RandomForestModel(
            task_type,
            n_classes=n_classes,
            n_estimators=hp.get("n_estimators", 24),
            max_depth=hp.get("max_depth", 5),
            min_samples_leaf=hp.get("min_samples_leaf", 8),
        ).fit(X_train, y_train)
    if learner_id == "xgboost_gbdt":
        return XGBoostGBDTModel(
            task_type,
            n_classes=n_classes,
            n_estimators=hp.get("n_estimators", 30),
            learning_rate=hp.get("learning_rate", 0.1),
            max_depth=hp.get("max_depth", 3),
            reg_lambda=hp.get("reg_lambda", 1.0),
        ).fit(X_train, y_train)

    raise ValueError(f"Unknown native Python learner: {learner_id}")


def fit_and_predict_learner(
    learner_id: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    task_type: str,
    n_classes: int,
    classes: list[str],
    hyperparams: Optional[dict[str, Any]] = None,
    r_ctx: Optional[dict[str, Any]] = None,
) -> np.ndarray:
    """Train and predict using either the hybrid Python engine or an optional R package learner."""
    if learner_id in NATIVE_LEARNER_CATALOG:
        model = fit_learner_model(learner_id, X_train, y_train, task_type, n_classes, hyperparams=hyperparams)
        return _validate_prediction_output(model.predict(X_test), task_type, n_classes)

    if learner_id.startswith("r_") or (r_ctx and learner_id in (r_ctx.get("custom_r_learners") or {})):
        if not r_ctx or not r_ctx.get("root_dir"):
            raise RuntimeError(f"Missing R runtime context for R learner '{learner_id}'.")
        custom_map = r_ctx.get("custom_r_learners") or {}
        custom_code = custom_map.get(learner_id, {}).get("code", "")
        raw_pred = fit_predict_r_learner(
            learner_id=learner_id,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            task_type=task_type,
            classes=classes,
            root_dir=r_ctx["root_dir"],
            custom_path=r_ctx.get("rscript_path", ""),
            custom_r_code=custom_code,
        )
        return _validate_prediction_output(raw_pred, task_type, n_classes)

    raise ValueError(f"Unknown learner: {learner_id}")
