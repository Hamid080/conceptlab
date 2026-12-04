"""Repeated Nested CV Super Learner & Causal Super Learner (G-Computation, TMLE & DML)."""

from __future__ import annotations

import csv
import io
from typing import Any, Optional

import networkx as nx
import numpy as np
import pandas as pd
from scipy import optimize, stats

from ..models import FrameworkVersion, new_id, sanitize_json
from .learners import (
    NATIVE_LEARNER_CATALOG,
    fit_and_predict_learner,
    fit_learner_model,
    get_learner_display_name,
    get_learner_grid,
    get_python_backend_info,
)
from .preprocessing import FoldPreprocessor, audit_missingness_and_sample_size, encode_response
from .stats_utils import build_causal_nx_graph, ols_regression

PROB_EPS = 1e-6


def compute_backdoor_guidance(
    framework: Optional[FrameworkVersion],
    treatment_col: str,
    outcome_col: str,
    all_cols: list[str],
) -> dict[str, Any]:
    """Identify recommended backdoor confounders, mediators, and colliders from the active DAG."""
    if not framework or not treatment_col or not outcome_col:
        return {
            "has_framework": False,
            "recommended_confounders": [c for c in all_cols if c not in {treatment_col, outcome_col}],
            "mediators_warning": [],
            "colliders_warning": [],
            "explanation": "No active conceptual DAG found; all non-treatment/non-outcome variables are listed as candidate covariates.",
        }

    col_to_cids: dict[str, list[str]] = {}
    for c in framework.constructs:
        for ind in c.indicators:
            col_to_cids.setdefault(ind, []).append(c.id)
        if not c.indicators:
            col_to_cids.setdefault(c.name, []).append(c.id)

    t_cids = set(col_to_cids.get(treatment_col, []))
    o_cids = set(col_to_cids.get(outcome_col, []))
    if not t_cids or not o_cids:
        return {
            "has_framework": True,
            "recommended_confounders": [c for c in all_cols if c not in {treatment_col, outcome_col}],
            "mediators_warning": [],
            "colliders_warning": [],
            "explanation": "Treatment or outcome column is not mapped to a construct in the active DAG.",
        }

    g = build_causal_nx_graph(framework.constructs, framework.edges)
    t_desc = set()
    t_anc = set()
    for tc in t_cids:
        if tc in g:
            t_desc |= nx.descendants(g, tc)
            t_anc |= nx.ancestors(g, tc)

    o_anc = set()
    o_desc = set()
    for oc in o_cids:
        if oc in g:
            o_anc |= nx.ancestors(g, oc)
            o_desc |= nx.descendants(g, oc)

    mediator_cids = (t_desc & o_anc) - t_cids - o_cids
    collider_cids = ((t_desc - mediator_cids) | o_desc) - t_cids - o_cids
    confounder_cids = ((t_anc | o_anc) - t_desc - t_cids - o_cids)

    recommended: list[str] = []
    mediators: list[str] = []
    colliders: list[str] = []

    for col in all_cols:
        if col in {treatment_col, outcome_col}:
            continue
        cids = set(col_to_cids.get(col, []))
        if cids & mediator_cids:
            mediators.append(col)
        elif cids & collider_cids:
            colliders.append(col)
        elif cids & confounder_cids:
            recommended.append(col)
        else:
            # Exogenous / precision covariates not downstream of T or O
            if not (cids & t_desc):
                recommended.append(col)

    return sanitize_json(
        {
            "has_framework": True,
            "recommended_confounders": recommended,
            "mediators_warning": mediators,
            "colliders_warning": colliders,
            "explanation": (
                f"DAG backdoor set selected {len(recommended)} pre-treatment covariate(s); "
                f"excluded {len(mediators)} mediator(s) and {len(colliders)} collider/descendant(s)."
            ),
        }
    )


def _binary_auc(y_true_bin: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true_bin == 1]
    neg = scores[y_true_bin == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U statistic via ranks
    combined = np.concatenate([pos, neg])
    ranks = stats.rankdata(combined)
    r_pos = float(np.sum(ranks[: len(pos)]))
    n1, n0 = len(pos), len(neg)
    auc = (r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return float(np.clip(auc, 0.0, 1.0))


def _binary_auprc(y_true_bin: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact Average Precision (AUPRC) for binary outcomes."""
    y = np.asarray(y_true_bin, dtype=int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or n_pos == len(y):
        return float(np.mean(y))
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(1, tp + fp)
    recall = tp / n_pos
    # Step-wise average precision: sum(precision_i * delta_recall_i)
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = float(np.sum(precision * (recall - recall_prev)))
    return float(np.clip(ap, 0.0, 1.0))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _fit_calibration_intercept_slope(y_bin: np.ndarray, p1: np.ndarray) -> tuple[float, Optional[float]]:
    """Compute Van Calster (2025) logistic calibration intercept (offset=lp) and slope (None if constant)."""
    y = np.asarray(y_bin, dtype=float)
    lp = _logit(p1)
    if len(y) < 4 or np.std(y) < 1e-9:
        return 0.0, None
    if float(np.ptp(lp)) < 1e-10:
        prev = float(np.clip(np.mean(y), PROB_EPS, 1.0 - PROB_EPS))
        return float(np.log(prev / (1.0 - prev)) - lp[0]), None

    # Calibration intercept: Y ~ a + 1 * lp
    def _nll_int(arr: np.ndarray) -> float:
        eta = np.clip(arr[0] + lp, -20.0, 20.0)
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta) + 1e-6 * arr[0] ** 2)

    res_int = optimize.minimize(_nll_int, np.array([0.0]), method="BFGS")
    cal_intercept = float(np.clip(res_int.x[0], -10.0, 10.0))

    # Calibration slope: Y ~ a0 + b * lp
    def _nll_slope(arr: np.ndarray) -> float:
        eta = np.clip(arr[0] + arr[1] * lp, -20.0, 20.0)
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta) + 1e-6 * (arr[0] ** 2 + (arr[1] - 1.0) ** 2))

    res_slope = optimize.minimize(_nll_slope, np.array([0.0, 1.0]), method="BFGS")
    cal_slope = float(np.clip(res_slope.x[1], -5.0, 10.0)) if res_slope.success else None
    return cal_intercept, cal_slope


def _fit_platt_recalibration(y_bin: np.ndarray, p1: np.ndarray) -> tuple[float, float]:
    """Fit inner-fold 1D logistic (Platt) recalibration parameters (a, b) on logit(p)."""
    y = np.asarray(y_bin, dtype=float)
    lp = _logit(p1)
    if len(y) < 8 or np.std(y) < 1e-9 or np.std(lp) < 1e-9:
        return 0.0, 1.0

    def _obj(arr: np.ndarray) -> float:
        p = _sigmoid(arr[0] + arr[1] * lp)
        # Gentle prior toward identity (a=0, b=1) prevents extreme recalibration on small folds
        reg = 1e-3 * (arr[0] ** 2 + (arr[1] - 1.0) ** 2)
        return float(-np.mean(y * np.log(p + 1e-9) + (1.0 - y) * np.log(1.0 - p + 1e-9)) + reg)

    res = optimize.minimize(_obj, np.array([0.0, 1.0]), method="BFGS")
    a = float(np.clip(res.x[0], -6.0, 6.0))
    b = float(np.clip(res.x[1], 0.1, 6.0))
    return a, b


def _apply_platt_recalibration(probs: np.ndarray, a: float, b: float) -> np.ndarray:
    """Apply Platt logistic recalibration to binary (n, 2) probability array."""
    arr = np.asarray(probs, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return arr
    p1_cal = np.clip(_sigmoid(a + b * _logit(arr[:, 1])), 1e-6, 1.0 - 1e-6)
    return np.column_stack([1.0 - p1_cal, p1_cal])


def compute_clinical_evaluation(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_classes: int = 2,
    custom_threshold: float = 0.20,
) -> Optional[dict[str, Any]]:
    """Compute Van Calster (2025) / TRIPOD+AI calibration, DCA Net Benefit & threshold operating table."""
    if n_classes != 2:
        return None
    y_bin = (np.asarray(y_true, dtype=int) == 1).astype(int)
    p_arr = np.asarray(probs, dtype=float)
    p1 = np.clip(p_arr[:, 1] if p_arr.ndim == 2 else p_arr, 1e-6, 1.0 - 1e-6)
    n = len(y_bin)
    if n < 4:
        return None

    prev = float(np.mean(y_bin))
    brier_bin = float(np.mean((p1 - y_bin) ** 2))
    brier_null = prev * (1.0 - prev)
    scaled_brier = 1.0 - (brier_bin / brier_null) if brier_null > 1e-9 else 0.0
    auroc = _binary_auc(y_bin, p1)
    auprc = _binary_auprc(y_bin, p1)
    log_loss = float(-np.mean(y_bin * np.log(p1) + (1.0 - y_bin) * np.log(1.0 - p1)))
    cal_int, cal_slope = _fit_calibration_intercept_slope(y_bin, p1)

    # 10 quantile calibration bins
    n_bins = min(10, max(3, len(np.unique(np.round(p1, 5)))))
    edges = np.quantile(p1, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -1e-9
    edges[-1] = 1.0 + 1e-9
    cal_bins: list[dict[str, Any]] = []
    for b_idx in range(n_bins):
        lo, hi = edges[b_idx], edges[b_idx + 1]
        if b_idx == n_bins - 1:
            mask = (p1 >= lo) & (p1 <= hi)
        else:
            mask = (p1 >= lo) & (p1 < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            cal_bins.append(
                {
                    "bin": b_idx + 1,
                    "n": cnt,
                    "mean_pred": round(float(np.mean(p1[mask])), 4),
                    "obs_rate": round(float(np.mean(y_bin[mask])), 4),
                }
            )

    # Threshold operating table
    ct = round(float(np.clip(custom_threshold, 0.02, 0.98)), 3)
    base_thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    thresholds = sorted(set(base_thresholds + [ct]))
    threshold_table: list[dict[str, Any]] = []
    for thr in thresholds:
        pred_pos = p1 >= thr
        tp = int(np.sum(pred_pos & (y_bin == 1)))
        fp = int(np.sum(pred_pos & (y_bin == 0)))
        tn = int(np.sum((~pred_pos) & (y_bin == 0)))
        fn = int(np.sum((~pred_pos) & (y_bin == 1)))
        sens = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        ppv = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / max(1, tn + fn) if (tn + fn) > 0 else 0.0
        alert_rate = (tp + fp) / max(1, n)
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        threshold_table.append(
            {
                "threshold": round(thr, 3),
                "is_custom": abs(thr - ct) < 1e-6,
                "sensitivity": round(float(sens), 4),
                "specificity": round(float(spec), 4),
                "ppv": round(float(ppv), 4),
                "npv": round(float(npv), 4),
                "alert_rate": round(float(alert_rate), 4),
                "f1": round(float(f1), 4),
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
            }
        )

    # Decision Curve Analysis (DCA) Net Benefit across 0.05..0.50
    dca_curve: list[dict[str, Any]] = []
    for pt in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        w_odds = pt / (1.0 - pt)
        pred_pos = p1 >= pt
        tp_rate = float(np.mean(pred_pos & (y_bin == 1)))
        fp_rate = float(np.mean(pred_pos & (y_bin == 0)))
        nb_model = tp_rate - fp_rate * w_odds
        nb_all = prev - (1.0 - prev) * w_odds
        dca_curve.append(
            {
                "threshold": round(pt, 2),
                "net_benefit_model": round(float(nb_model), 5),
                "net_benefit_all": round(float(nb_all), 5),
                "net_benefit_none": 0.0,
            }
        )

    return {
        "prevalence": round(prev, 4),
        "auroc": round(auroc, 5),
        "auprc": round(auprc, 5),
        "log_loss": round(log_loss, 5),
        "brier": round(brier_bin, 5),
        "scaled_brier": round(scaled_brier, 5),
        "calibration_intercept": round(cal_int, 4),
        "calibration_slope": round(cal_slope, 4) if cal_slope is not None else None,
        "calibration_bins": cal_bins,
        "threshold_table": threshold_table,
        "dca_curve": dca_curve,
    }


def _bootstrap_holdout_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: str,
    n_classes: int,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute independent bootstrap 95% CIs on untouched holdout test set."""
    rng = np.random.default_rng(seed + 777)
    n = len(y_true)
    if n < 10:
        return {}
    samples: dict[str, list[float]] = {}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if task_type == "qualitative" and len(np.unique(yb)) < 2:
            continue
        pb = y_pred[idx]
        m = compute_metrics(yb, pb, task_type, n_classes=n_classes)
        for k, v in m.items():
            samples.setdefault(k, []).append(float(v))
    out: dict[str, dict[str, float]] = {}
    for k, vals in samples.items():
        if len(vals) >= 10:
            arr = np.asarray(vals, dtype=float)
            out[k] = {
                "ci_low": round(float(np.quantile(arr, 0.025)), 5),
                "ci_high": round(float(np.quantile(arr, 0.975)), 5),
            }
    return out


def _bootstrap_paired_comparison(
    y_true: np.ndarray,
    sl_pred: np.ndarray,
    comp_preds: dict[str, np.ndarray],
    task_type: str,
    n_classes: int,
    n_boot: int = 500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Paired participant bootstrap 95% CIs for (Super Learner - comparator) on a frozen test set (Ch. 19)."""
    n = len(y_true)
    if n < 10 or not comp_preds:
        return []
    rng = np.random.default_rng(seed + 1919)
    primary_key = "rmse" if task_type == "quantitative" else "log_loss"

    def _row_losses(pred: np.ndarray) -> np.ndarray:
        if task_type == "quantitative":
            return (np.asarray(y_true, dtype=float) - np.asarray(pred, dtype=float)) ** 2
        yt = np.asarray(y_true, dtype=int)
        p = np.clip(np.asarray(pred, dtype=float), PROB_EPS, 1.0 - PROB_EPS)
        if p.ndim == 1:
            p = np.column_stack([1.0 - p, p])
        p = p / np.sum(p, axis=1, keepdims=True)
        return -np.log(np.clip(p[np.arange(n), yt], PROB_EPS, 1.0))

    sl_row_l = _row_losses(sl_pred)
    results: list[dict[str, Any]] = []
    boot_indices = rng.integers(0, n, size=(n_boot, n))

    for cname, cpred in comp_preds.items():
        c_row_l = _row_losses(cpred)
        if task_type == "quantitative":
            est = float(np.sqrt(np.mean(sl_row_l)) - np.sqrt(np.mean(c_row_l)))
            diffs_boot = np.sqrt(np.mean(sl_row_l[boot_indices], axis=1)) - np.sqrt(np.mean(c_row_l[boot_indices], axis=1))
        else:
            row_diff = sl_row_l - c_row_l
            est = float(np.mean(row_diff))
            diffs_boot = np.mean(row_diff[boot_indices], axis=1)
        lo, hi = float(np.quantile(diffs_boot, 0.025)), float(np.quantile(diffs_boot, 0.975))
        results.append(
            {
                "comparator": cname,
                "metric": primary_key,
                "diff_sl_minus_comp": round(est, 5),
                "ci_low": round(lo, 5),
                "ci_high": round(hi, 5),
                "draws": int(n_boot),
                "sl_better": bool(hi < 0.0),
            }
        )
    return results


def _make_train_test_split(
    n: int,
    test_split_pct: float,
    seed: int,
    y: np.ndarray,
    task_type: str,
    split_strategy: str = "stratified",
    groups: Optional[np.ndarray] = None,
    time_order: Optional[np.ndarray] = None,
    time_gap: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified, Grouped, or Chronological Train (Dev) / Untouched Holdout Test split."""
    frac = float(np.clip(test_split_pct, 0.0, 50.0)) / 100.0
    if frac <= 0.0:
        return np.arange(n, dtype=int), np.array([], dtype=int)
    rng = np.random.default_rng(seed + 9999)

    if split_strategy == "time" and time_order is not None:
        order = np.argsort(time_order, kind="mergesort")
        n_te = max(1, int(round(n * frac)))
        gap = max(0, int(time_gap))
        cut = n - n_te
        dev_pos = order[: max(0, cut - gap)]
        test_pos = order[cut:]
        return np.sort(dev_pos), np.sort(test_pos)

    if split_strategy == "group" and groups is not None:
        uniq_g = np.unique(groups)
        rng.shuffle(uniq_g)
        n_g_te = max(1, int(round(len(uniq_g) * frac)))
        if n_g_te >= len(uniq_g):
            n_g_te = max(0, len(uniq_g) - 1)
        te_groups = set(uniq_g[:n_g_te].tolist())
        te_mask = np.array([g in te_groups for g in groups], dtype=bool)
        return np.where(~te_mask)[0].astype(int), np.where(te_mask)[0].astype(int)

    if task_type == "qualitative":
        y_int = np.asarray(y, dtype=int)
        dev_list: list[int] = []
        test_list: list[int] = []
        for cls_val in np.unique(y_int):
            cls_idx = np.where(y_int == cls_val)[0]
            rng.shuffle(cls_idx)
            n_te_cls = max(1, int(round(len(cls_idx) * frac)))
            if n_te_cls >= len(cls_idx):
                n_te_cls = max(0, len(cls_idx) - 1)
            test_list.extend(cls_idx[:n_te_cls].tolist())
            dev_list.extend(cls_idx[n_te_cls:].tolist())
        return np.array(sorted(dev_list), dtype=int), np.array(sorted(test_list), dtype=int)
    perm = rng.permutation(n)
    n_te = max(1, int(round(n * frac)))
    return np.sort(perm[n_te:]), np.sort(perm[:n_te])


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: str,
    n_classes: int = 2,
) -> dict[str, float]:
    """Compute quantitative or qualitative evaluation metrics."""
    if task_type == "quantitative":
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        err = yt - yp
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = 1.0 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0
        return {"rmse": round(rmse, 5), "mae": round(mae, 5), "r2": round(r2, 5)}

    yt_int = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_pred, dtype=float)
    if probs.ndim == 1:
        p1 = np.clip(probs, 1e-7, 1.0 - 1e-7)
        probs = np.column_stack([1.0 - p1, p1])
    probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
    probs = probs / np.sum(probs, axis=1, keepdims=True)

    n = len(yt_int)
    chosen_p = probs[np.arange(n), yt_int]
    log_loss = float(-np.mean(np.log(chosen_p)))
    pred_cls = np.argmax(probs, axis=1)
    accuracy = float(np.mean(pred_cls == yt_int))

    Y_oh = np.eye(n_classes, dtype=float)[yt_int]
    if n_classes == 2:
        p1 = probs[:, 1]
        y1 = (yt_int == 1).astype(int)
        brier = float(np.mean((p1 - y1) ** 2))
        prev = float(np.mean(y1))
        brier_null = prev * (1.0 - prev)
        scaled_brier = 1.0 - (brier / brier_null) if brier_null > 1e-9 else 0.0
        auc = _binary_auc(y1, p1)
        auprc = _binary_auprc(y1, p1)
        tp = float(np.sum((pred_cls == 1) & (yt_int == 1)))
        fp = float(np.sum((pred_cls == 1) & (yt_int == 0)))
        fn = float(np.sum((pred_cls == 0) & (yt_int == 1)))
        f1 = (2.0 * tp) / max(1e-9, 2.0 * tp + fp + fn)
        return {
            "log_loss": round(log_loss, 5),
            "accuracy": round(accuracy, 5),
            "brier": round(brier, 5),
            "scaled_brier": round(scaled_brier, 5),
            "auc": round(auc, 5),
            "auprc": round(auprc, 5),
            "f1": round(f1, 5),
        }

    brier = float(np.mean(np.sum((probs - Y_oh) ** 2, axis=1)))
    aucs = [_binary_auc((yt_int == k).astype(int), probs[:, k]) for k in range(n_classes)]
    auc = float(np.mean(aucs))
    f1s = []
    for k in range(n_classes):
        tp = float(np.sum((pred_cls == k) & (yt_int == k)))
        fp = float(np.sum((pred_cls == k) & (yt_int != k)))
        fn = float(np.sum((pred_cls != k) & (yt_int == k)))
        f1s.append((2.0 * tp) / max(1e-9, 2.0 * tp + fp + fn))
    f1 = float(np.mean(f1s))

    return {
        "log_loss": round(log_loss, 5),
        "accuracy": round(accuracy, 5),
        "brier": round(brier, 5),
        "auc": round(auc, 5),
        "f1": round(f1, 5),
    }


def _solve_simplex_convex(
    objective: Any,
    gradient: Any,
    M: int,
    w0: np.ndarray,
    tol_gap: float = 1e-6,
) -> tuple[np.ndarray, float, bool]:
    """Solve convex simplex optimization with analytic gradient, vertex check & Frank-Wolfe polish."""
    vertices = np.eye(M, dtype=float)
    vertex_losses = np.array([float(objective(v)) for v in vertices], dtype=float)
    best_v_idx = int(np.argmin(vertex_losses))
    best_v_loss = float(vertex_losses[best_v_idx])

    res = optimize.minimize(
        objective,
        w0,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * M,
        constraints={
            "type": "eq",
            "fun": lambda w: float(np.sum(w) - 1.0),
            "jac": lambda w: np.ones(M, dtype=float),
        },
        options={"ftol": 1e-13, "maxiter": 500},
    )

    cand_w: Optional[np.ndarray] = None
    if res.success and np.isfinite(res.x).all() and abs(float(np.sum(res.x)) - 1.0) <= 1e-6 and float(np.min(res.x)) >= -1e-6:
        w = np.maximum(res.x, 0.0)
        w = w / np.sum(w)
        if float(objective(w)) <= best_v_loss + 1e-9:
            cand_w = w

    if cand_w is None:
        cand_w = vertices[best_v_idx].copy()

    g = np.asarray(gradient(cand_w), dtype=float)
    gap = float(cand_w @ g - np.min(g))

    # Deterministic Frank-Wolfe / pairwise simplex line-search polish if SLSQP stopped short of tol_gap
    if gap > tol_gap:
        w = cand_w.copy()
        for _ in range(400):
            g = np.asarray(gradient(w), dtype=float)
            j_star = int(np.argmin(g))
            gap = float(w @ g - g[j_star])
            if gap <= tol_gap:
                break
            e_j = vertices[j_star]
            d = e_j - w
            # Backtracking Armijo line search on [0, 1]
            f_cur = float(objective(w))
            slope = float(g @ d)  # == -gap < 0
            step = 1.0
            improved = False
            for _ls in range(25):
                w_try = w + step * d
                if float(objective(w_try)) <= f_cur + 1e-4 * step * slope:
                    w = w_try
                    improved = True
                    break
                step *= 0.5
            if not improved:
                break
        w = np.maximum(w, 0.0)
        w = w / np.sum(w)
        if float(objective(w)) <= float(objective(cand_w)) + 1e-12:
            cand_w = w
        g = np.asarray(gradient(cand_w), dtype=float)
        gap = float(max(0.0, cand_w @ g - np.min(g)))

    # Final vertex dominance safeguard
    if float(objective(cand_w)) > best_v_loss + 1e-9:
        cand_w = vertices[best_v_idx].copy()
        g = np.asarray(gradient(cand_w), dtype=float)
        gap = float(max(0.0, cand_w @ g - np.min(g)))

    audit_ok = bool(
        np.isfinite(cand_w).all()
        and abs(float(np.sum(cand_w)) - 1.0) <= 1e-8
        and float(np.min(cand_w)) >= -1e-9
        and float(objective(cand_w)) <= best_v_loss + 1e-8
        and gap <= max(tol_gap * 10.0, 1e-5)
    )
    return cand_w, max(0.0, gap), audit_ok


def optimize_super_learner_weights_audited(
    oof_list: list[np.ndarray],
    y: np.ndarray,
    task_type: str,
    meta_loss: str = "log_loss",
) -> tuple[np.ndarray, float, bool]:
    """Solve convex Super Learner weights with analytic gradients and KKT optimality gap certificate."""
    M = len(oof_list)
    if M == 0:
        return np.array([], dtype=float), 0.0, True
    if M == 1:
        return np.array([1.0], dtype=float), 0.0, True

    w0 = np.full(M, 1.0 / M, dtype=float)

    if task_type == "quantitative":
        Z = np.column_stack([np.asarray(p, dtype=float) for p in oof_list])
        y_arr = np.asarray(y, dtype=float)
        n = max(1, len(y_arr))

        def _mse_loss(w: np.ndarray) -> float:
            diff = Z @ w - y_arr
            return float(np.mean(diff ** 2))

        def _mse_grad(w: np.ndarray) -> np.ndarray:
            return (2.0 / n) * (Z.T @ (Z @ w - y_arr))

        return _solve_simplex_convex(_mse_loss, _mse_grad, M, w0)

    # Qualitative: pre-clip candidate probabilities for exact objective/prediction alignment
    y_int = np.asarray(y, dtype=int)
    n = max(1, len(y_int))

    if meta_loss == "brier":
        n_cls = int(np.asarray(oof_list[0]).shape[1]) if np.asarray(oof_list[0]).ndim == 2 else 2
        Y_oh = np.eye(n_cls, dtype=float)[y_int]
        P_stack = np.stack(
            [
                np.clip(np.asarray(p, dtype=float), PROB_EPS, 1.0 - PROB_EPS)
                for p in oof_list
            ],
            axis=0,
        )  # (M, n, C)

        def _brier_loss(w: np.ndarray) -> float:
            blend = np.tensordot(w, P_stack, axes=(0, 0))
            return float(np.mean(np.sum((blend - Y_oh) ** 2, axis=1)))

        def _brier_grad(w: np.ndarray) -> np.ndarray:
            blend = np.tensordot(w, P_stack, axes=(0, 0))
            diff = blend - Y_oh  # (n, C)
            return (2.0 / n) * np.einsum("mnc,nc->m", P_stack, diff)

        return _solve_simplex_convex(_brier_loss, _brier_grad, M, w0)

    # Default: cross-entropy log-loss with exact analytic gradient (Ch. 5 & 16)
    correct = np.column_stack(
        [np.clip(np.asarray(p, dtype=float)[np.arange(n), y_int], PROB_EPS, 1.0 - PROB_EPS) for p in oof_list]
    )

    def _nll(w: np.ndarray) -> float:
        blend = np.clip(correct @ w, PROB_EPS, 1.0)
        return float(-np.mean(np.log(blend)))

    def _nll_grad(w: np.ndarray) -> np.ndarray:
        blend = np.clip(correct @ w, PROB_EPS, 1.0)
        return -(correct / blend[:, None]).mean(axis=0)

    return _solve_simplex_convex(_nll, _nll_grad, M, w0)


def optimize_super_learner_weights(
    oof_list: list[np.ndarray],
    y: np.ndarray,
    task_type: str,
    meta_loss: str = "log_loss",
) -> np.ndarray:
    """Solve convex Super Learner metalearner weights (w >= 0, sum(w) = 1)."""
    w, _gap, _ok = optimize_super_learner_weights_audited(oof_list, y, task_type, meta_loss=meta_loss)
    return w


def _make_cv_splits(
    n: int,
    n_folds: int,
    seed: int,
    y: np.ndarray,
    task_type: str,
    split_strategy: str = "stratified",
    groups: Optional[np.ndarray] = None,
    time_order: Optional[np.ndarray] = None,
    time_gap: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate Stratified/Random, Grouped K-Fold, or Chronological Time-Series CV splits."""
    all_idx = np.arange(n, dtype=int)

    if split_strategy == "time" and time_order is not None:
        order = np.argsort(time_order, kind="mergesort")
        k = max(2, min(int(n_folds), max(2, n // 4)))
        gap = max(0, int(time_gap))
        block_size = max(2, n // (k + 1))
        splits_t: list[tuple[np.ndarray, np.ndarray]] = []
        for f_idx in range(k):
            te_start = (f_idx + 1) * block_size
            te_end = n if f_idx == k - 1 else min(n, te_start + block_size)
            tr_end = te_start - gap
            if tr_end < 4 or te_end <= te_start:
                continue
            tr_idx = np.sort(order[:tr_end])
            te_idx = np.sort(order[te_start:te_end])
            splits_t.append((tr_idx, te_idx))
        if splits_t:
            return splits_t

    if split_strategy == "group" and groups is not None:
        uniq_g = np.unique(groups)
        k = max(2, min(int(n_folds), len(uniq_g)))
        rng = np.random.default_rng(seed)
        g_list = list(uniq_g)
        rng.shuffle(g_list)
        # Assign groups to folds greedily to balance fold sizes without ever splitting a group
        g_sizes = {g: int(np.sum(groups == g)) for g in g_list}
        g_list.sort(key=lambda g: g_sizes[g], reverse=True)
        fold_groups: list[list[Any]] = [[] for _ in range(k)]
        fold_counts = [0] * k
        for g in g_list:
            tgt = int(np.argmin(fold_counts))
            fold_groups[tgt].append(g)
            fold_counts[tgt] += g_sizes[g]
        splits_g: list[tuple[np.ndarray, np.ndarray]] = []
        for f_idx in range(k):
            te_g = set(fold_groups[f_idx])
            te_mask = np.array([gv in te_g for gv in groups], dtype=bool)
            te_idx = all_idx[te_mask]
            tr_idx = all_idx[~te_mask]
            if len(tr_idx) > 0 and len(te_idx) > 0:
                splits_g.append((tr_idx, te_idx))
        if splits_g:
            return splits_g

    k = max(2, min(int(n_folds), n // 2))
    rng = np.random.default_rng(seed)

    if task_type == "qualitative":
        y_int = np.asarray(y, dtype=int)
        folds: list[list[int]] = [[] for _ in range(k)]
        for cls_val in np.unique(y_int):
            cls_idx = np.where(y_int == cls_val)[0]
            rng.shuffle(cls_idx)
            for pos, idx in enumerate(cls_idx):
                folds[pos % k].append(int(idx))
        fold_arrays = [np.array(sorted(f), dtype=int) for f in folds]
    else:
        perm = rng.permutation(n)
        fold_arrays = [np.sort(f) for f in np.array_split(perm, k)]

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f_idx in range(k):
        test_idx = fold_arrays[f_idx]
        mask = np.ones(n, dtype=bool)
        mask[test_idx] = False
        train_idx = all_idx[mask]
        splits.append((train_idx, test_idx))
    return splits


def _weighted_blend(preds_list: list[np.ndarray], weights: np.ndarray, task_type: str) -> np.ndarray:
    """Convex combination of candidate predictions (pre-clips probabilities before blending for exact Ch. 5/16 alignment)."""
    out = np.zeros_like(preds_list[0], dtype=float)
    for w, p in zip(weights, preds_list):
        if w > 0:
            arr = np.asarray(p, dtype=float)
            if task_type == "qualitative":
                arr = np.clip(arr, PROB_EPS, 1.0 - PROB_EPS)
            out += float(w) * arr
    if task_type == "qualitative":
        out = np.clip(out, PROB_EPS, 1.0)
        out /= np.sum(out, axis=1, keepdims=True)
    return out


def _primary_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: str,
    n_classes: int,
    meta_loss: str = "log_loss",
) -> float:
    m = compute_metrics(y_true, y_pred, task_type, n_classes=n_classes)
    if task_type == "quantitative":
        return m["rmse"]
    return m["brier"] if meta_loss == "brier" else m["log_loss"]


def _fit_propensity_scores(
    W_tr: np.ndarray,
    a_tr: np.ndarray,
    W_te: np.ndarray,
    t_type: str,
    n_t_classes: int,
    t_classes: list[str],
) -> np.ndarray:
    """Cross-fit treatment nuisance model g(A|W) using regularized GLM + XGBoost blend."""
    if t_type == "qualitative":
        p_glm = fit_and_predict_learner("ridge", W_tr, a_tr, W_te, "qualitative", n_t_classes, t_classes, {"lam": 1.0})
        p_xgb = fit_and_predict_learner(
            "xgboost_gbdt",
            W_tr,
            a_tr,
            W_te,
            "qualitative",
            n_t_classes,
            t_classes,
            {"max_depth": 2, "learning_rate": 0.08, "reg_lambda": 2.0, "n_estimators": 25},
        )
        probs = 0.5 * p_glm + 0.5 * p_xgb
        return np.clip(probs, 0.025, 0.975)

    a_glm = fit_and_predict_learner("ridge", W_tr, a_tr, W_te, "quantitative", 1, [], {"lam": 1.0})
    a_xgb = fit_and_predict_learner(
        "xgboost_gbdt",
        W_tr,
        a_tr,
        W_te,
        "quantitative",
        1,
        [],
        {"max_depth": 2, "learning_rate": 0.08, "reg_lambda": 2.0, "n_estimators": 25},
    )
    return 0.5 * a_glm + 0.5 * a_xgb


def _compute_reference_glm_summary(
    full_df: pd.DataFrame,
    y_encoded: np.ndarray,
    response_type: str,
    classes: list[str],
    predictor_specs: list[dict[str, Any]],
    knn_k: int,
    knn_weights: str,
    imputation_method: str = "knn_gower",
    add_missing_indicators: bool = False,
) -> list[dict[str, Any]]:
    """Fit full imputed GLM to display exact predictor coefficients & qualitative reference contrasts."""
    prep = FoldPreprocessor(
        predictor_specs,
        knn_k=knn_k,
        knn_weights=knn_weights,
        imputation_method=imputation_method,
        add_missing_indicators=add_missing_indicators,
    ).fit(full_df)
    X_full, _, _ = prep.transform(full_df, is_train=True)
    feat_names = prep.feature_names
    if not feat_names:
        return []

    if response_type == "quantitative":
        reg = ols_regression(X_full, np.asarray(y_encoded, dtype=float), feat_names)
        return [
            {
                "term": f["name"],
                "coef": round(f["unstd_coef"], 4),
                "std_beta": round(f["beta"], 4),
                "se": round(f["se"], 4),
                "p_value": round(f["p_value"], 6),
                "vif": round(f["vif"], 3),
            }
            for f in reg["features"]
        ]

    # Binary or multiclass logistic contrast summary (positive vs ref_level)
    y_bin = (np.asarray(y_encoded, dtype=int) == 1).astype(float) if len(classes) == 2 else (np.asarray(y_encoded, dtype=int) > 0).astype(float)
    from .learners import LinearLogisticCore

    clf = LinearLogisticCore("qualitative", n_classes=2, lam=1e-2).fit(X_full, y_bin.astype(int))
    w = np.asarray(clf.weights, dtype=float).ravel()
    probs = clf.predict(X_full)[:, 1]
    wt = np.maximum(1e-4, probs * (1.0 - probs))
    Xd = np.column_stack([np.ones(len(X_full)), X_full])
    info = Xd.T @ (Xd * wt[:, None]) + 1e-4 * np.eye(Xd.shape[1])
    try:
        cov = np.linalg.inv(info)
        ses = np.sqrt(np.maximum(1e-12, np.diag(cov)[1:]))
    except np.linalg.LinAlgError:
        ses = np.ones(len(w))

    out: list[dict[str, Any]] = []
    for j, fname in enumerate(feat_names):
        log_or = float(w[j])
        se = float(ses[j])
        z = log_or / max(1e-8, se)
        p_val = float(2.0 * stats.norm.sf(abs(z)))
        out.append(
            {
                "term": fname,
                "coef": round(log_or, 4),
                "odds_ratio": round(float(np.exp(np.clip(log_or, -10.0, 10.0))), 4),
                "se": round(se, 4),
                "p_value": round(p_val, 6),
            }
        )
    return out


def run_repeated_nested_super_learner(
    df: pd.DataFrame,
    config: dict[str, Any],
    framework: Optional[FrameworkVersion] = None,
    r_ctx: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run Repeated Nested CV (Outer = R * K_outer, Inner = K_inner) with k-NN imputation & Causal Super Learner."""
    response_var = str(config["response_var"])
    response_type = str(config.get("response_type", "quantitative"))
    response_ref = config.get("response_ref_level")
    mode = str(config.get("mode", "causal_super_learner"))
    treatment_var = config.get("treatment_var")
    treatment_type = config.get("treatment_type")
    treatment_ref = config.get("treatment_ref_level")

    predictor_specs: list[dict[str, Any]] = list(config.get("predictor_specs") or [])
    if not predictor_specs:
        raise ValueError("Select at least one predictor variable.")

    knn_k = max(1, int(config.get("knn_k", 5)))
    knn_weights = str(config.get("knn_weights", "distance"))
    imputation_method = str(config.get("imputation_method", "knn_gower"))
    if imputation_method == "knn":
        imputation_method = "knn_gower"
    add_missing_indicators = bool(config.get("add_missing_indicators", False))
    meta_loss = str(config.get("meta_loss", "log_loss"))
    if meta_loss not in {"log_loss", "brier"}:
        meta_loss = "log_loss"
    apply_recalibration = bool(config.get("apply_recalibration", False))
    decision_threshold = float(np.clip(float(config.get("decision_threshold", 0.20)), 0.02, 0.98))
    test_split_pct = float(np.clip(float(config.get("test_split_pct", 0.0)), 0.0, 50.0))

    split_strategy = str(config.get("split_strategy", "stratified"))
    if split_strategy not in {"stratified", "group", "time"}:
        split_strategy = "stratified"
    group_col = str(config.get("group_col") or "").strip() or None
    time_col = str(config.get("time_col") or "").strip() or None
    time_gap = max(0, int(config.get("time_gap", 0)))

    n_repeats = max(1, int(config.get("n_repeats", 3)))
    if split_strategy == "time":
        n_repeats = 1  # Chronological forward-chaining is deterministic
    n_outer_folds = max(2, int(config.get("n_outer_folds", 5)))
    n_inner_folds = max(2, int(config.get("n_inner_folds", 4)))
    seed = int(config.get("seed", 42))

    learners: list[str] = list(
        dict.fromkeys(
            config.get("learners")
            or ["prevalence", "glm", "ridge", "lasso", "elastic_net", "gam", "random_forest", "xgboost_gbdt"]
        )
    )
    if not learners:
        raise ValueError("Select at least one learner for the Super Learner library.")

    if response_var not in df.columns:
        raise ValueError(f"Response column '{response_var}' not found in dataset.")

    # Pre-modeling missingness & Riley (2018) sample-size audit on full dataset
    data_audit = audit_missingness_and_sample_size(
        df,
        response_var=response_var,
        response_type=response_type,
        response_ref_level=response_ref,
        predictor_specs=predictor_specs,
    )

    valid_mask, y_all_full, classes = encode_response(df[response_var], response_type, ref_level=response_ref)
    df_full_clean = df.loc[valid_mask].reset_index(drop=True)
    n_total_clean = len(df_full_clean)
    if n_total_clean < max(16, n_outer_folds * 3):
        raise ValueError(f"Not enough valid rows ({n_total_clean}) for {n_outer_folds}-fold nested CV.")

    n_classes = len(classes) if response_type == "qualitative" else 1
    actual_resp_ref = classes[0] if classes else None

    # Validate causal mode treatment on full clean dataset BEFORE train/test split
    do_causal = bool(mode == "causal_super_learner" and treatment_var and treatment_var in df_full_clean.columns)
    t_levels: list[str] = []
    t_encoded_full = None
    w_specs: list[dict[str, Any]] = []
    actual_treat_ref = treatment_ref

    if do_causal:
        # Ensure treatment is in predictor_specs
        t_spec = next((s for s in predictor_specs if s["name"] == treatment_var), None)
        if t_spec is None:
            t_spec = {"name": treatment_var, "var_type": treatment_type or "qualitative", "ref_level": treatment_ref}
            predictor_specs = [t_spec] + predictor_specs
        treatment_type = t_spec.get("var_type", "qualitative")
        w_specs = [s for s in predictor_specs if s["name"] != treatment_var]

        if treatment_type == "qualitative":
            # Filter rows where treatment itself is missing (cannot estimate counterfactual contrast without observed A)
            t_mask, t_enc, t_levels = encode_response(df_full_clean[treatment_var], "qualitative", ref_level=t_spec.get("ref_level"))
            if not np.all(t_mask):
                df_full_clean = df_full_clean.loc[t_mask].reset_index(drop=True)
                y_all_full = y_all_full[t_mask]
                n_total_clean = len(df_full_clean)
            t_encoded_full = t_enc
            actual_treat_ref = t_levels[0]
            t_spec["ref_level"] = actual_treat_ref
        else:
            t_num = pd.to_numeric(df_full_clean[treatment_var], errors="coerce").to_numpy(dtype=float)
            t_mask = np.isfinite(t_num)
            if not np.all(t_mask):
                df_full_clean = df_full_clean.loc[t_mask].reset_index(drop=True)
                y_all_full = y_all_full[t_mask]
                t_num = t_num[t_mask]
                n_total_clean = len(df_full_clean)
            t_encoded_full = t_num

    # Extract optional group / time arrays on full clean dataset
    groups_full: Optional[np.ndarray] = None
    time_order_full: Optional[np.ndarray] = None
    if split_strategy == "group":
        if not group_col or group_col not in df_full_clean.columns:
            raise ValueError("Grouped CV requires a valid group_col present in the dataset.")
        groups_full = df_full_clean[group_col].astype(str).to_numpy(dtype=object)
        if len(np.unique(groups_full)) < max(2, n_outer_folds):
            raise ValueError(f"Group column '{group_col}' has fewer unique groups ({len(np.unique(groups_full))}) than n_outer_folds ({n_outer_folds}).")
    elif split_strategy == "time":
        if not time_col or time_col not in df_full_clean.columns:
            raise ValueError("Chronological time split requires a valid time_col present in the dataset.")
        s_time = df_full_clean[time_col]
        num_t = pd.to_numeric(s_time, errors="coerce")
        if num_t.notna().all():
            time_order_full = num_t.to_numpy(dtype=float)
        else:
            dt_t = pd.to_datetime(s_time, errors="coerce")
            if dt_t.notna().all():
                time_order_full = dt_t.astype("int64").to_numpy(dtype=float)
            else:
                time_order_full = np.arange(n_total_clean, dtype=float)

    # Optional Train (Development) / Untouched Holdout Test Split
    dev_idx, test_idx = _make_train_test_split(
        n_total_clean,
        test_split_pct,
        seed=seed,
        y=y_all_full,
        task_type=response_type,
        split_strategy=split_strategy,
        groups=groups_full,
        time_order=time_order_full,
        time_gap=time_gap,
    )
    has_holdout = len(test_idx) >= 5 and len(dev_idx) >= max(16, n_outer_folds * 3)
    if test_split_pct > 0.0 and not has_holdout:
        raise ValueError(
            f"Train/Test split ({100.0 - test_split_pct:.0f}%/{test_split_pct:.0f}%) leaves too few rows "
            f"(dev={len(dev_idx)}, test={len(test_idx)}) for {n_outer_folds}-fold nested CV. Reduce test % or outer folds."
        )

    if has_holdout:
        df_clean = df_full_clean.iloc[dev_idx].reset_index(drop=True)
        y_all = y_all_full[dev_idx]
        t_encoded = t_encoded_full[dev_idx] if t_encoded_full is not None else None
        groups_dev = groups_full[dev_idx] if groups_full is not None else None
        time_order_dev = time_order_full[dev_idx] if time_order_full is not None else None
        df_holdout = df_full_clean.iloc[test_idx].reset_index(drop=True)
        y_holdout = y_all_full[test_idx]
        t_encoded_holdout = t_encoded_full[test_idx] if t_encoded_full is not None else None
        if split_strategy == "group" and groups_full is not None:
            if np.intersect1d(groups_full[dev_idx], groups_full[test_idx]).size > 0:
                raise RuntimeError("Group leakage detected between Development and Holdout Test sets.")
    else:
        df_clean = df_full_clean
        y_all = y_all_full
        t_encoded = t_encoded_full
        groups_dev = groups_full
        time_order_dev = time_order_full
        df_holdout = None
        y_holdout = None
        t_encoded_holdout = None
        test_split_pct = 0.0

    n_obs = len(df_clean)

    # Accumulators across Repeats × Outer Folds
    M = len(learners)
    pred_shape = (n_obs,) if response_type == "quantitative" else (n_obs, n_classes)
    oof_accum: dict[str, np.ndarray] = {lid: np.zeros(pred_shape, dtype=float) for lid in learners}
    oof_sl_accum = np.zeros(pred_shape, dtype=float)
    oof_discrete_accum = np.zeros(pred_shape, dtype=float)
    oof_counts = np.zeros(n_obs, dtype=float)
    repeat_oof_sl: list[np.ndarray] = [np.zeros(pred_shape, dtype=float) for _ in range(n_repeats)]
    repeat_oof_seen: list[np.ndarray] = [np.zeros(n_obs, dtype=int) for _ in range(n_repeats)]
    tuned_hp_history: dict[str, list[dict[str, Any]]] = {lid: [] for lid in learners}

    outer_fold_metrics: list[dict[str, Any]] = []
    weights_history: list[np.ndarray] = []
    kkt_gaps: list[float] = []
    kkt_audits_ok: list[bool] = []
    audit_warnings: list[str] = []
    fold_learner_metrics: dict[str, list[dict[str, float]]] = {lid: [] for lid in learners}
    sl_fold_metrics_list: list[dict[str, float]] = []
    discrete_fold_metrics_list: list[dict[str, float]] = []
    total_missing_imputed = 0

    # Causal accumulators per row (averaged over R repeats)
    cf_accum: dict[str, np.ndarray] = {}
    prop_accum: Optional[np.ndarray] = None
    y_given_w_accum = np.zeros(n_obs, dtype=float)
    a_given_w_accum = np.zeros(n_obs, dtype=float)
    dose_grid: list[float] = []
    dose_accum: dict[int, np.ndarray] = {}

    if do_causal:
        if treatment_type == "qualitative":
            for lvl in t_levels:
                cf_accum[lvl] = np.zeros(n_obs, dtype=float)
            prop_accum = np.zeros((n_obs, len(t_levels)), dtype=float)
        else:
            t_sd = float(np.std(t_encoded)) if np.std(t_encoded) > 1e-9 else 1.0
            cf_accum["obs"] = np.zeros(n_obs, dtype=float)
            cf_accum["plus_1sd"] = np.zeros(n_obs, dtype=float)
            dose_grid = [round(float(np.quantile(t_encoded, q)), 4) for q in (0.10, 0.25, 0.50, 0.75, 0.90)]
            for gi in range(len(dose_grid)):
                dose_accum[gi] = np.zeros(n_obs, dtype=float)

    custom_map = (r_ctx or {}).get("custom_r_learners") or {}

    for r_idx in range(n_repeats):
        outer_splits = _make_cv_splits(
            n_obs,
            n_outer_folds,
            seed=seed + r_idx * 101,
            y=y_all,
            task_type=response_type,
            split_strategy=split_strategy,
            groups=groups_dev,
            time_order=time_order_dev,
            time_gap=time_gap,
        )
        for f_idx, (outer_tr, outer_te) in enumerate(outer_splits):
            if np.intersect1d(outer_tr, outer_te).size > 0:
                raise RuntimeError("Outer split overlap detected.")
            if split_strategy == "group" and groups_dev is not None:
                if np.intersect1d(groups_dev[outer_tr], groups_dev[outer_te]).size > 0:
                    raise RuntimeError("Outer group leakage detected.")
            df_out_tr = df_clean.iloc[outer_tr].reset_index(drop=True)
            df_out_te = df_clean.iloc[outer_te].reset_index(drop=True)
            y_out_tr = y_all[outer_tr]
            y_out_te = y_all[outer_te]

            # --- INNER CV (K_inner folds inside outer training set) ---
            inner_splits = _make_cv_splits(
                len(outer_tr),
                n_inner_folds,
                seed=seed + r_idx * 1000 + f_idx * 17,
                y=y_out_tr,
                task_type=response_type,
                split_strategy=split_strategy,
                groups=groups_dev[outer_tr] if groups_dev is not None else None,
                time_order=time_order_dev[outer_tr] if time_order_dev is not None else None,
                time_gap=time_gap,
            )

            # Precompute fold-isolated imputed matrices once per inner fold
            cached_inner: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            inner_seen = np.zeros(len(outer_tr), dtype=int)
            for in_tr, in_va in inner_splits:
                if np.intersect1d(in_tr, in_va).size > 0:
                    raise RuntimeError("Inner split overlap detected.")
                inner_seen[in_va] += 1
                df_in_tr = df_out_tr.iloc[in_tr].reset_index(drop=True)
                df_in_va = df_out_tr.iloc[in_va].reset_index(drop=True)
                in_prep = FoldPreprocessor(
                    predictor_specs,
                    knn_k=knn_k,
                    knn_weights=knn_weights,
                    imputation_method=imputation_method,
                    add_missing_indicators=add_missing_indicators,
                ).fit(df_in_tr)
                X_in_tr, _, _ = in_prep.transform(df_in_tr, is_train=True)
                X_in_va, _, _ = in_prep.transform(df_in_va, is_train=False)
                cached_inner.append((in_tr, in_va, X_in_tr, X_in_va))

            if split_strategy != "time" and not np.all(inner_seen == 1):
                raise RuntimeError("Inner OOF coverage audit failed (rows not predicted exactly once).")
            inner_elig = inner_seen > 0

            tuned_hps: dict[str, dict[str, Any]] = {}
            inner_oof_preds: list[np.ndarray] = []
            inner_losses_per_learner: list[float] = []
            in_shape = (len(outer_tr),) if response_type == "quantitative" else (len(outer_tr), n_classes)

            for lid in learners:
                grid = get_learner_grid(lid)
                best_hp = grid[0]
                best_loss = np.inf
                best_oof = np.zeros(in_shape, dtype=float)

                for hp in grid:
                    cand_oof = np.zeros(in_shape, dtype=float)
                    for k_i, (in_tr, in_va, X_in_tr, X_in_va) in enumerate(cached_inner):
                        preds_va = fit_and_predict_learner(
                            lid,
                            X_in_tr,
                            y_out_tr[in_tr],
                            X_in_va,
                            response_type,
                            n_classes,
                            classes,
                            hyperparams=hp,
                            r_ctx=r_ctx,
                        )
                        cand_oof[in_va] = preds_va
                    loss = _primary_loss(y_out_tr[inner_elig], cand_oof[inner_elig], response_type, n_classes, meta_loss=meta_loss)
                    if loss < best_loss:
                        best_loss = loss
                        best_hp = hp
                        best_oof = cand_oof

                tuned_hps[lid] = best_hp
                tuned_hp_history[lid].append(best_hp)
                inner_oof_preds.append(best_oof[inner_elig])
                inner_losses_per_learner.append(float(best_loss))

            # Discrete Super Learner: single best learner on inner OOF
            discrete_best_idx = int(np.argmin(inner_losses_per_learner))
            discrete_winner_id = learners[discrete_best_idx]

            # Optimize Super Learner convex weights strictly from inner OOF predictions (with KKT gap audit)
            w_fold, fold_kkt_gap, fold_kkt_ok = optimize_super_learner_weights_audited(
                inner_oof_preds, y_out_tr[inner_elig], response_type, meta_loss=meta_loss
            )
            weights_history.append(w_fold)
            kkt_gaps.append(float(fold_kkt_gap))
            kkt_audits_ok.append(bool(fold_kkt_ok))

            # Optional inner-fold Platt logistic recalibration (binary qualitative only, zero leakage)
            fold_cal_params: Optional[tuple[float, float]] = None
            if apply_recalibration and response_type == "qualitative" and n_classes == 2:
                sl_inner_oof = _weighted_blend(inner_oof_preds, w_fold, response_type)
                fold_cal_params = _fit_platt_recalibration((y_out_tr[inner_elig] == 1).astype(int), sl_inner_oof[:, 1])

            # --- OUTER FIT & TEST EVALUATION ---
            out_prep = FoldPreprocessor(
                predictor_specs,
                knn_k=knn_k,
                knn_weights=knn_weights,
                imputation_method=imputation_method,
                add_missing_indicators=add_missing_indicators,
            ).fit(df_out_tr)
            X_out_tr, _, tr_meta = out_prep.transform(df_out_tr, is_train=True)
            X_out_te, _, te_meta = out_prep.transform(df_out_te, is_train=False)
            total_missing_imputed += tr_meta["n_missing_imputed"] + te_meta["n_missing_imputed"]

            # Stack factual test rows + counterfactual test rows for single-pass inference
            batch_blocks = [X_out_te]
            block_slices: list[tuple[str, int, int]] = []
            cursor = len(X_out_te)
            if do_causal:
                if treatment_type == "qualitative":
                    for lvl in t_levels:
                        df_cf = df_out_te.copy()
                        df_cf[treatment_var] = lvl
                        X_cf, _, _ = out_prep.transform(df_cf, is_train=False)
                        batch_blocks.append(X_cf)
                        block_slices.append((lvl, cursor, cursor + len(X_cf)))
                        cursor += len(X_cf)
                else:
                    t_sd = float(np.std(t_encoded)) if np.std(t_encoded) > 1e-9 else 1.0
                    # Shift +1 SD counterfactual
                    df_cf_plus = df_out_te.copy()
                    t_obs_te = pd.to_numeric(df_cf_plus[treatment_var], errors="coerce").to_numpy(dtype=float)
                    df_cf_plus[treatment_var] = t_obs_te + t_sd
                    X_cf_plus, _, _ = out_prep.transform(df_cf_plus, is_train=False)
                    batch_blocks.append(X_cf_plus)
                    block_slices.append(("plus_1sd", cursor, cursor + len(X_cf_plus)))
                    cursor += len(X_cf_plus)
                    for gi, d_val in enumerate(dose_grid):
                        df_d = df_out_te.copy()
                        df_d[treatment_var] = d_val
                        X_d, _, _ = out_prep.transform(df_d, is_train=False)
                        batch_blocks.append(X_d)
                        block_slices.append((f"dose_{gi}", cursor, cursor + len(X_d)))
                        cursor += len(X_d)

            X_eval_batch = np.vstack(batch_blocks) if len(batch_blocks) > 1 else X_out_te
            n_te = len(X_out_te)

            outer_preds_per_learner: list[np.ndarray] = []
            outer_batch_per_learner: list[np.ndarray] = []
            fold_learner_scores: dict[str, dict[str, float]] = {}

            for lid in learners:
                batch_pred = fit_and_predict_learner(
                    lid,
                    X_out_tr,
                    y_out_tr,
                    X_eval_batch,
                    response_type,
                    n_classes,
                    classes,
                    hyperparams=tuned_hps[lid],
                    r_ctx=r_ctx,
                )
                p_te = batch_pred[:n_te]
                outer_preds_per_learner.append(p_te)
                outer_batch_per_learner.append(batch_pred)
                oof_accum[lid][outer_te] += p_te

                m_lid = compute_metrics(y_out_te, p_te, response_type, n_classes)
                fold_learner_metrics[lid].append(m_lid)
                fold_learner_scores[lid] = m_lid

            sl_batch_pred = _weighted_blend(outer_batch_per_learner, w_fold, response_type)
            if fold_cal_params is not None:
                sl_batch_pred = _apply_platt_recalibration(sl_batch_pred, fold_cal_params[0], fold_cal_params[1])
            sl_te = sl_batch_pred[:n_te]
            discrete_te = outer_preds_per_learner[discrete_best_idx]
            oof_sl_accum[outer_te] += sl_te
            oof_discrete_accum[outer_te] += discrete_te
            repeat_oof_sl[r_idx][outer_te] = sl_te
            repeat_oof_seen[r_idx][outer_te] += 1
            oof_counts[outer_te] += 1.0

            m_sl = compute_metrics(y_out_te, sl_te, response_type, n_classes)
            m_disc = compute_metrics(y_out_te, discrete_te, response_type, n_classes)
            sl_fold_metrics_list.append(m_sl)
            discrete_fold_metrics_list.append(m_disc)

            outer_fold_metrics.append(
                {
                    "split_index": len(outer_fold_metrics) + 1,
                    "repeat": r_idx + 1,
                    "outer_fold": f_idx + 1,
                    "n_train": int(len(outer_tr)),
                    "n_test": int(len(outer_te)),
                    "super_learner_metrics": m_sl,
                    "discrete_sl_winner": discrete_winner_id,
                    "discrete_sl_metrics": m_disc,
                    "kkt_gap": float(fold_kkt_gap),
                    "kkt_audit_ok": bool(fold_kkt_ok),
                    "weights": {learners[i]: round(float(w_fold[i]), 4) for i in range(M)},
                    "learner_metrics": fold_learner_scores,
                }
            )

            # Causal cross-fitted nuisance & counterfactual projections
            if do_causal:
                def _scalar_outcome(pred_arr: np.ndarray) -> np.ndarray:
                    return pred_arr if response_type == "quantitative" else pred_arr[:, 1]

                if treatment_type == "qualitative":
                    for lvl, s_idx, e_idx in block_slices:
                        cf_accum[lvl][outer_te] += _scalar_outcome(sl_batch_pred[s_idx:e_idx])

                    if w_specs:
                        w_prep = FoldPreprocessor(
                            w_specs,
                            knn_k=knn_k,
                            knn_weights=knn_weights,
                            imputation_method=imputation_method,
                            add_missing_indicators=add_missing_indicators,
                        ).fit(df_out_tr)
                        W_tr, _, _ = w_prep.transform(df_out_tr, is_train=True)
                        W_te, _, _ = w_prep.transform(df_out_te, is_train=False)
                        g_te = _fit_propensity_scores(W_tr, t_encoded[outer_tr], W_te, "qualitative", len(t_levels), t_levels)
                    else:
                        counts = np.bincount(t_encoded[outer_tr], minlength=len(t_levels)).astype(float)
                        priors = np.clip(counts / max(1, len(outer_tr)), 0.025, 0.975)
                        g_te = np.tile(priors / np.sum(priors), (n_te, 1))
                    prop_accum[outer_te] += g_te
                else:
                    cf_accum["obs"][outer_te] += _scalar_outcome(sl_te)
                    for key, s_idx, e_idx in block_slices:
                        if key == "plus_1sd":
                            cf_accum["plus_1sd"][outer_te] += _scalar_outcome(sl_batch_pred[s_idx:e_idx])
                        elif key.startswith("dose_"):
                            gi = int(key.split("_")[1])
                            dose_accum[gi][outer_te] += _scalar_outcome(sl_batch_pred[s_idx:e_idx])

                    # DML orthogonal nuisance models E[Y|W] and E[A|W]
                    y_scalar_tr = y_out_tr.astype(float) if response_type == "quantitative" else (y_out_tr == 1).astype(float)
                    if w_specs:
                        w_prep = FoldPreprocessor(
                            w_specs,
                            knn_k=knn_k,
                            knn_weights=knn_weights,
                            imputation_method=imputation_method,
                            add_missing_indicators=add_missing_indicators,
                        ).fit(df_out_tr)
                        W_tr, _, _ = w_prep.transform(df_out_tr, is_train=True)
                        W_te, _, _ = w_prep.transform(df_out_te, is_train=False)
                        a_hat = _fit_propensity_scores(W_tr, t_encoded[outer_tr], W_te, "quantitative", 1, [])
                        y_w_glm = fit_and_predict_learner("ridge", W_tr, y_scalar_tr, W_te, "quantitative", 1, [], {"lam": 1.0})
                        y_w_xgb = fit_and_predict_learner("xgboost_gbdt", W_tr, y_scalar_tr, W_te, "quantitative", 1, [], {"max_depth": 2, "learning_rate": 0.08, "reg_lambda": 2.0, "n_estimators": 25})
                        y_hat_w = 0.5 * y_w_glm + 0.5 * y_w_xgb
                    else:
                        a_hat = np.full(n_te, float(np.mean(t_encoded[outer_tr])))
                        y_hat_w = np.full(n_te, float(np.mean(y_scalar_tr)))
                    a_given_w_accum[outer_te] += a_hat
                    y_given_w_accum[outer_te] += y_hat_w

    # Outer OOF coverage audit (Ch. 4 & 6)
    coverage_audit_ok = True
    if split_strategy != "time":
        for r_i in range(n_repeats):
            if not np.all(repeat_oof_seen[r_i] == 1):
                coverage_audit_ok = False
                audit_warnings.append(f"Repeat {r_i + 1} did not cover all development rows exactly once.")
    outer_elig = oof_counts > 0
    if not np.any(outer_elig):
        raise RuntimeError("No outer test rows were evaluated.")

    # Average repeat-level OOF predictions (restricted to eligible outer rows for time splits)
    denom = np.maximum(1.0, oof_counts)
    oof_sl_final = oof_sl_accum / (denom if response_type == "quantitative" else denom[:, None])
    oof_discrete_final = oof_discrete_accum / (denom if response_type == "quantitative" else denom[:, None])
    oof_learners_final = {
        lid: oof_accum[lid] / (denom if response_type == "quantitative" else denom[:, None])
        for lid in learners
    }

    # Degenerate / constant learner detector (Ch. 10 & 18)
    for lid in learners:
        if lid == "prevalence":
            continue
        p_l = oof_learners_final[lid][outer_elig]
        vals_l = p_l if response_type == "quantitative" else p_l[:, 1]
        if float(np.std(vals_l)) < 1e-6:
            audit_warnings.append(
                f"Candidate '{lid}' produced near-constant outer predictions (std={np.std(vals_l):.2e}); inspect class balance or leaf size."
            )

    w_mat = np.vstack(weights_history)
    mean_weights = np.mean(w_mat, axis=0)
    mean_weights = mean_weights / np.sum(mean_weights) if np.sum(mean_weights) > 1e-9 else np.full(M, 1.0 / M)
    sd_weights = np.std(w_mat, axis=0, ddof=1) if len(weights_history) > 1 else np.zeros(M, dtype=float)
    weights_dict = {learners[i]: round(float(mean_weights[i]), 4) for i in range(M)}
    weights_sd_dict = {learners[i]: round(float(sd_weights[i]), 4) for i in range(M)}

    # Aggregate mean ± SD outer fold metrics
    def _agg_metrics(list_of_dicts: list[dict[str, float]]) -> dict[str, Any]:
        keys = list(list_of_dicts[0].keys())
        agg: dict[str, Any] = {}
        for k in keys:
            vals = [d[k] for d in list_of_dicts]
            agg[k] = round(float(np.mean(vals)), 5)
            agg[f"{k}_sd"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5)
        return agg

    sl_summary = _agg_metrics(sl_fold_metrics_list)
    sl_oof_metrics = compute_metrics(y_all[outer_elig], oof_sl_final[outer_elig], response_type, n_classes)
    for k, v in sl_oof_metrics.items():
        sl_summary[f"oof_{k}"] = v

    discrete_sl_summary = _agg_metrics(discrete_fold_metrics_list)
    disc_oof_metrics = compute_metrics(y_all[outer_elig], oof_discrete_final[outer_elig], response_type, n_classes)
    for k, v in disc_oof_metrics.items():
        discrete_sl_summary[f"oof_{k}"] = v

    base_results: dict[str, Any] = {}
    for idx, lid in enumerate(learners):
        b_agg = _agg_metrics(fold_learner_metrics[lid])
        b_oof = compute_metrics(y_all[outer_elig], oof_learners_final[lid][outer_elig], response_type, n_classes)
        for k, v in b_oof.items():
            b_agg[f"oof_{k}"] = v
        base_results[lid] = {
            "id": lid,
            "name": get_learner_display_name(lid, custom_map),
            "weight": weights_dict[lid],
            "weight_sd": weights_sd_dict[lid],
            "metrics": b_agg,
        }

    # Finalize Causal Super Learner Estimands
    causal_results: Optional[dict[str, Any]] = None
    if do_causal:
        y_scalar = y_all.astype(float) if response_type == "quantitative" else (y_all == 1).astype(float)
        if treatment_type == "qualitative":
            q_avg = {lvl: cf_accum[lvl] / denom for lvl in t_levels}
            g_avg = prop_accum / denom[:, None]
            g_avg = np.clip(g_avg, 0.025, 0.975)
            positivity_clipped_pct = round(float(100.0 * np.mean((g_avg <= 0.026) | (g_avg >= 0.974))), 2)

            # Factual cross-fitted Q_SL(A_i, W_i)
            q_factual = np.zeros(n_obs, dtype=float)
            for lvl_idx, lvl in enumerate(t_levels):
                mask_l = t_encoded == lvl_idx
                q_factual[mask_l] = q_avg[lvl][mask_l]

            contrasts: list[dict[str, Any]] = []
            ref_idx = 0  # t_levels[0] == actual_treat_ref
            q0 = q_avg[actual_treat_ref]
            g0 = g_avg[:, ref_idx]

            for lvl_idx in range(1, len(t_levels)):
                lvl = t_levels[lvl_idx]
                q1 = q_avg[lvl]
                g1 = g_avg[:, lvl_idx]

                # G-Computation ATE
                gcomp_ate = float(np.mean(q1 - q0))

                # Clever covariate H = I(A=a)/g(a|W) - I(A=a0)/g(a0|W)
                i1 = (t_encoded == lvl_idx).astype(float)
                i0 = (t_encoded == ref_idx).astype(float)
                H = i1 / g1 - i0 / g0

                if response_type == "qualitative" and n_classes == 2:
                    q1_c = np.clip(q1, 1e-4, 1.0 - 1e-4)
                    q0_c = np.clip(q0, 1e-4, 1.0 - 1e-4)
                    qf_c = np.clip(q_factual, 1e-4, 1.0 - 1e-4)
                    logit_f = np.log(qf_c / (1.0 - qf_c))

                    def _tmle_nll(eps_arr: np.ndarray) -> float:
                        p = 1.0 / (1.0 + np.exp(-np.clip(logit_f + eps_arr[0] * H, -12.0, 12.0)))
                        return float(-np.mean(y_scalar * np.log(p + 1e-8) + (1.0 - y_scalar) * np.log(1.0 - p + 1e-8)))

                    opt = optimize.minimize(_tmle_nll, np.array([0.0]), method="BFGS")
                    eps_hat = float(np.clip(opt.x[0], -2.0, 2.0))
                    q1_star = 1.0 / (1.0 + np.exp(-np.clip(np.log(q1_c / (1.0 - q1_c)) + eps_hat / g1, -12.0, 12.0)))
                    q0_star = 1.0 / (1.0 + np.exp(-np.clip(np.log(q0_c / (1.0 - q0_c)) - eps_hat / g0, -12.0, 12.0)))
                    qf_star = 1.0 / (1.0 + np.exp(-np.clip(logit_f + eps_hat * H, -12.0, 12.0)))
                else:
                    resid_f = y_scalar - q_factual
                    denom_h = float(np.dot(H, H))
                    eps_hat = float(np.dot(H, resid_f) / denom_h) if denom_h > 1e-9 else 0.0
                    q1_star = q1 + eps_hat / g1
                    q0_star = q0 - eps_hat / g0
                    qf_star = q_factual + eps_hat * H

                tmle_ate = float(np.mean(q1_star - q0_star))
                eif = (q1_star - q0_star - tmle_ate) + H * (y_scalar - qf_star)
                se = float(np.sqrt(max(1e-12, np.var(eif, ddof=1) / max(1, n_obs))))
                ci_low = tmle_ate - 1.96 * se
                ci_high = tmle_ate + 1.96 * se
                z_stat = tmle_ate / max(1e-9, se)
                p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

                entry: dict[str, Any] = {
                    "contrast": f"{lvl} vs {actual_treat_ref}",
                    "level": lvl,
                    "reference": actual_treat_ref,
                    "g_comp_ate": round(gcomp_ate, 4),
                    "tmle_ate": round(tmle_ate, 4),
                    "se": round(se, 4),
                    "ci_low": round(ci_low, 4),
                    "ci_high": round(ci_high, 4),
                    "p_value": round(p_val, 6),
                    "mean_cf_treated": round(float(np.mean(q1_star)), 4),
                    "mean_cf_ref": round(float(np.mean(q0_star)), 4),
                }
                if response_type == "qualitative" and n_classes == 2:
                    p_t = float(np.clip(np.mean(q1_star), 1e-4, 0.9999))
                    p_c = float(np.clip(np.mean(q0_star), 1e-4, 0.9999))
                    entry["risk_ratio"] = round(p_t / p_c, 4)
                    entry["odds_ratio"] = round((p_t / (1.0 - p_t)) / (p_c / (1.0 - p_c)), 4)
                contrasts.append(entry)

            causal_results = {
                "treatment_var": treatment_var,
                "treatment_type": "qualitative",
                "treatment_ref_level": actual_treat_ref,
                "response_var": response_var,
                "response_type": response_type,
                "outcome_target_label": classes[1] if (response_type == "qualitative" and len(classes) >= 2) else response_var,
                "adjustment_set": [s["name"] for s in w_specs],
                "positivity_clipped_pct": positivity_clipped_pct,
                "contrasts": contrasts,
            }
        else:
            q_obs = cf_accum["obs"] / denom
            q_plus = cf_accum["plus_1sd"] / denom
            shift_ate = float(np.mean(q_plus - q_obs))
            t_sd = float(np.std(t_encoded)) if np.std(t_encoded) > 1e-9 else 1.0

            a_tilde = t_encoded - (a_given_w_accum / denom)
            y_tilde = y_scalar - (y_given_w_accum / denom)
            denom_a = float(np.dot(a_tilde, a_tilde))
            theta_dml = float(np.dot(a_tilde, y_tilde) / denom_a) if denom_a > 1e-9 else 0.0
            psi_resid = y_tilde - theta_dml * a_tilde
            se_dml = float(np.sqrt(np.sum((a_tilde * psi_resid) ** 2)) / max(1e-9, denom_a))
            p_dml = float(2.0 * stats.norm.sf(abs(theta_dml / max(1e-9, se_dml))))

            dose_curve = [
                {
                    "quantile": q_lbl,
                    "treatment_value": dose_grid[gi],
                    "counterfactual_mean": round(float(np.mean(dose_accum[gi] / denom)), 4),
                }
                for gi, q_lbl in enumerate(("10%", "25%", "50%", "75%", "90%"))
            ]

            causal_results = {
                "treatment_var": treatment_var,
                "treatment_type": "quantitative",
                "treatment_sd": round(t_sd, 4),
                "response_var": response_var,
                "response_type": response_type,
                "adjustment_set": [s["name"] for s in w_specs],
                "shift_plus_1sd_ate": round(shift_ate, 4),
                "dml_slope": round(theta_dml, 4),
                "dml_se": round(se_dml, 4),
                "dml_ci_low": round(theta_dml - 1.96 * se_dml, 4),
                "dml_ci_high": round(theta_dml + 1.96 * se_dml, 4),
                "dml_p_value": round(p_dml, 6),
                "dose_response_curve": dose_curve,
            }

    glm_coefs = _compute_reference_glm_summary(
        df_clean,
        y_all,
        response_type,
        classes,
        predictor_specs,
        knn_k=knn_k,
        knn_weights=knn_weights,
        imputation_method=imputation_method,
        add_missing_indicators=add_missing_indicators,
    )

    # Per-repeat OOF metrics (Bates et al., 2021: repeat-level variability rather than naive fold SE)
    per_repeat_list: list[dict[str, Any]] = []
    for r_i in range(n_repeats):
        elig_r = repeat_oof_seen[r_i] > 0
        rm = compute_metrics(y_all[elig_r], repeat_oof_sl[r_i][elig_r], response_type, n_classes)
        per_repeat_list.append({"repeat": r_i + 1, **rm})
    repeat_summary = _agg_metrics([{k: v for k, v in d.items() if k != "repeat"} for d in per_repeat_list])
    repeat_metrics = {"per_repeat": per_repeat_list, "summary": repeat_summary}

    # Clinical & calibration evaluation on Development OOF predictions (binary qualitative)
    clinical_eval_dev = (
        compute_clinical_evaluation(
            y_all[outer_elig], oof_sl_final[outer_elig], n_classes=n_classes, custom_threshold=decision_threshold
        )
        if response_type == "qualitative" and n_classes == 2
        else None
    )

    # Pick modal tuned hyperparameter per learner across outer folds for locked Development refit
    locked_hps: dict[str, dict[str, Any]] = {}
    for lid in learners:
        hist = tuned_hp_history.get(lid) or [{}]
        counts_hp: dict[str, tuple[int, dict[str, Any]]] = {}
        for hp in hist:
            key_s = repr(sorted(hp.items()))
            cnt, orig = counts_hp.get(key_s, (0, hp))
            counts_hp[key_s] = (cnt + 1, orig)
        locked_hps[lid] = max(counts_hp.values(), key=lambda t: t[0])[1]

    # --- TRUE FULL-DEVELOPMENT REFIT (Ch. 9: learn final weights on ALL development rows via inner CV) ---
    dev_inner_splits = _make_cv_splits(
        n_obs,
        n_inner_folds,
        seed=seed + 5000,
        y=y_all,
        task_type=response_type,
        split_strategy=split_strategy,
        groups=groups_dev,
        time_order=time_order_dev,
        time_gap=time_gap,
    )
    cached_dev_inner: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    dev_inner_seen = np.zeros(n_obs, dtype=int)
    for in_tr, in_va in dev_inner_splits:
        dev_inner_seen[in_va] += 1
        df_itr = df_clean.iloc[in_tr].reset_index(drop=True)
        df_iva = df_clean.iloc[in_va].reset_index(drop=True)
        ip = FoldPreprocessor(
            predictor_specs,
            knn_k=knn_k,
            knn_weights=knn_weights,
            imputation_method=imputation_method,
            add_missing_indicators=add_missing_indicators,
        ).fit(df_itr)
        X_itr, _, _ = ip.transform(df_itr, is_train=True)
        X_iva, _, _ = ip.transform(df_iva, is_train=False)
        cached_dev_inner.append((in_tr, in_va, X_itr, X_iva))

    dev_inner_elig = dev_inner_seen > 0
    dev_oof_list: list[np.ndarray] = []
    dev_inner_losses: list[float] = []
    for lid in learners:
        cand_dev_oof = np.zeros(pred_shape, dtype=float)
        for in_tr, in_va, X_itr, X_iva in cached_dev_inner:
            cand_dev_oof[in_va] = fit_and_predict_learner(
                lid,
                X_itr,
                y_all[in_tr],
                X_iva,
                response_type,
                n_classes,
                classes,
                hyperparams=locked_hps[lid],
                r_ctx=r_ctx,
            )
        dev_oof_list.append(cand_dev_oof[dev_inner_elig])
        dev_inner_losses.append(
            _primary_loss(y_all[dev_inner_elig], cand_dev_oof[dev_inner_elig], response_type, n_classes, meta_loss=meta_loss)
        )

    final_dev_weights_arr, final_dev_kkt_gap, final_dev_kkt_ok = optimize_super_learner_weights_audited(
        dev_oof_list, y_all[dev_inner_elig], response_type, meta_loss=meta_loss
    )
    final_dev_weights_dict = {learners[i]: round(float(final_dev_weights_arr[i]), 4) for i in range(M)}
    final_discrete_best_idx = int(np.argmin(dev_inner_losses))

    # Locked Development preprocessor & optional Platt recalibration fitted strictly on Dev inner OOF
    locked_prep = FoldPreprocessor(
        predictor_specs,
        knn_k=knn_k,
        knn_weights=knn_weights,
        imputation_method=imputation_method,
        add_missing_indicators=add_missing_indicators,
    ).fit(df_clean)
    X_dev_locked, _, _ = locked_prep.transform(df_clean, is_train=True)
    locked_cal_params: Optional[tuple[float, float]] = None
    if apply_recalibration and response_type == "qualitative" and n_classes == 2:
        sl_dev_inner_oof = _weighted_blend(dev_oof_list, final_dev_weights_arr, response_type)
        locked_cal_params = _fit_platt_recalibration((y_all[dev_inner_elig] == 1).astype(int), sl_dev_inner_oof[:, 1])

    # Build single-pass batch for Untouched Holdout Test evaluation + Grouped Permutation Importance
    holdout_results: Optional[dict[str, Any]] = None
    grouped_importance: list[dict[str, Any]] = []
    grouped_imp_source = "holdout_test" if has_holdout else "dev_refit"

    if has_holdout and df_holdout is not None and y_holdout is not None:
        X_eval_base, _, _ = locked_prep.transform(df_holdout, is_train=False)
        y_eval_base = y_holdout
    else:
        X_eval_base = X_dev_locked
        y_eval_base = y_all

    # Subsample evaluation rows for permutation importance if large so it stays fast
    rng_imp = np.random.default_rng(seed + 4242)
    n_eval_full = len(X_eval_base)
    if n_eval_full > 200:
        imp_idx = np.sort(rng_imp.choice(n_eval_full, size=200, replace=False))
        X_imp_base = X_eval_base[imp_idx]
        y_imp_base = y_eval_base[imp_idx]
    else:
        X_imp_base = X_eval_base
        y_imp_base = y_eval_base

    # Group design-matrix columns by original source variable name
    var_to_cols: dict[str, list[int]] = {}
    for c_idx, src_var in enumerate(locked_prep.feature_to_source_var):
        var_to_cols.setdefault(src_var, []).append(c_idx)

    n_perm = 4
    locked_blocks: list[np.ndarray] = [X_eval_base]
    cursor_l = len(X_eval_base)
    imp_slices: list[tuple[str, int, int, int]] = []  # (var_name, perm_idx, start, end)
    n_imp_rows = len(X_imp_base)
    for var_name, col_indices in var_to_cols.items():
        for p_i in range(n_perm):
            Xp = X_imp_base.copy()
            perm_order = rng_imp.permutation(n_imp_rows)
            Xp[:, col_indices] = Xp[perm_order][:, col_indices]
            locked_blocks.append(Xp)
            imp_slices.append((var_name, p_i, cursor_l, cursor_l + n_imp_rows))
            cursor_l += n_imp_rows

    # Optional holdout causal counterfactuals (G-Comp on untouched test set)
    ho_cf_slices: list[tuple[str, int, int]] = []
    if has_holdout and do_causal and df_holdout is not None and treatment_type == "qualitative":
        for lvl in t_levels:
            df_cf_h = df_holdout.copy()
            df_cf_h[treatment_var] = lvl
            X_cf_h, _, _ = locked_prep.transform(df_cf_h, is_train=False)
            locked_blocks.append(X_cf_h)
            ho_cf_slices.append((lvl, cursor_l, cursor_l + len(X_cf_h)))
            cursor_l += len(X_cf_h)

    X_locked_batch = np.vstack(locked_blocks)
    locked_preds_per_learner: list[np.ndarray] = []
    fitted_native_models: dict[str, Any] = {}
    all_native_python = all(lid in NATIVE_LEARNER_CATALOG for lid in learners)
    ho_base_metrics: dict[str, dict[str, float]] = {}
    ho_base_preds: dict[str, np.ndarray] = {}

    for lid in learners:
        if lid in NATIVE_LEARNER_CATALOG:
            mdl_obj = fit_learner_model(
                lid,
                X_dev_locked,
                y_all,
                response_type,
                n_classes,
                hyperparams=locked_hps[lid],
                seed=seed,
            )
            fitted_native_models[lid] = mdl_obj
            lp = mdl_obj.predict(X_locked_batch)
        else:
            lp = fit_and_predict_learner(
                lid,
                X_dev_locked,
                y_all,
                X_locked_batch,
                response_type,
                n_classes,
                classes,
                hyperparams=locked_hps[lid],
                r_ctx=r_ctx,
            )
        locked_preds_per_learner.append(lp)
        if has_holdout and y_holdout is not None:
            ho_base_preds[lid] = lp[:n_eval_full]
            ho_base_metrics[lid] = compute_metrics(y_holdout, lp[:n_eval_full], response_type, n_classes)

    sl_locked_batch = _weighted_blend(locked_preds_per_learner, final_dev_weights_arr, response_type)
    if locked_cal_params is not None:
        sl_locked_batch = _apply_platt_recalibration(sl_locked_batch, locked_cal_params[0], locked_cal_params[1])

    sl_eval_base_pred = sl_locked_batch[:n_eval_full]

    if has_holdout and y_holdout is not None:
        ho_metrics = compute_metrics(y_holdout, sl_eval_base_pred, response_type, n_classes)
        ho_disc_pred = locked_preds_per_learner[final_discrete_best_idx][:n_eval_full]
        ho_disc_metrics = compute_metrics(y_holdout, ho_disc_pred, response_type, n_classes)
        ho_ci = _bootstrap_holdout_ci(y_holdout, sl_eval_base_pred, response_type, n_classes, n_boot=200, seed=seed)
        ho_paired_ci = _bootstrap_paired_comparison(
            y_holdout,
            sl_eval_base_pred,
            ho_base_preds,
            response_type,
            n_classes,
            n_boot=500,
            seed=seed,
        )
        ho_clinical = (
            compute_clinical_evaluation(y_holdout, sl_eval_base_pred, n_classes=n_classes, custom_threshold=decision_threshold)
            if response_type == "qualitative" and n_classes == 2
            else None
        )
        ho_causal: Optional[list[dict[str, Any]]] = None
        if ho_cf_slices:
            ho_cf_means: dict[str, float] = {}
            for lvl, s_i, e_i in ho_cf_slices:
                p_slice = sl_locked_batch[s_i:e_i]
                vals = p_slice if response_type == "quantitative" else p_slice[:, 1]
                ho_cf_means[lvl] = float(np.mean(vals))
            ref_m = ho_cf_means.get(actual_treat_ref, 0.0)
            ho_causal = [
                {
                    "contrast": f"{lvl} vs {actual_treat_ref}",
                    "g_comp_ate_holdout": round(ho_cf_means[lvl] - ref_m, 4),
                    "mean_cf_treated": round(ho_cf_means[lvl], 4),
                    "mean_cf_ref": round(ref_m, 4),
                }
                for lvl in t_levels
                if lvl != actual_treat_ref
            ]

        holdout_results = {
            "n_train": int(n_obs),
            "n_test": int(len(y_holdout)),
            "train_pct": round(100.0 * n_obs / max(1, n_total_clean), 1),
            "test_pct": round(100.0 * len(y_holdout) / max(1, n_total_clean), 1),
            "metrics": ho_metrics,
            "discrete_sl_winner": learners[final_discrete_best_idx],
            "discrete_sl_metrics": ho_disc_metrics,
            "bootstrap_ci": ho_ci,
            "paired_bootstrap_ci": ho_paired_ci,
            "clinical_evaluation": ho_clinical,
            "base_learner_metrics": ho_base_metrics,
            "holdout_causal_contrasts": ho_causal,
        }

    # Finalize Grouped Variable Permutation Importance
    base_imp_pred = sl_eval_base_pred if n_eval_full <= 200 else sl_eval_base_pred[imp_idx]
    base_imp_loss = _primary_loss(y_imp_base, base_imp_pred, response_type, n_classes, meta_loss=meta_loss)
    base_imp_auc = (
        compute_metrics(y_imp_base, base_imp_pred, response_type, n_classes).get("auc", 0.5)
        if response_type == "qualitative"
        else None
    )
    imp_deltas: dict[str, list[float]] = {v: [] for v in var_to_cols}
    imp_auc_drops: dict[str, list[float]] = {v: [] for v in var_to_cols}
    for var_name, _pi, s_i, e_i in imp_slices:
        p_perm = sl_locked_batch[s_i:e_i]
        perm_loss = _primary_loss(y_imp_base, p_perm, response_type, n_classes, meta_loss=meta_loss)
        imp_deltas[var_name].append(perm_loss - base_imp_loss)
        if base_imp_auc is not None:
            perm_auc = compute_metrics(y_imp_base, p_perm, response_type, n_classes).get("auc", 0.5)
            imp_auc_drops[var_name].append(base_imp_auc - perm_auc)

    for var_name, d_list in imp_deltas.items():
        if not d_list:
            continue
        entry_imp: dict[str, Any] = {
            "variable": var_name,
            "n_encoded_cols": len(var_to_cols[var_name]),
            "delta_loss": round(float(np.mean(d_list)), 5),
            "delta_loss_sd": round(float(np.std(d_list, ddof=1)) if len(d_list) > 1 else 0.0, 5),
            "loss_metric": "rmse" if response_type == "quantitative" else meta_loss,
            "source": grouped_imp_source,
        }
        if imp_auc_drops[var_name]:
            entry_imp["delta_auc"] = round(float(np.mean(imp_auc_drops[var_name])), 5)
        grouped_importance.append(entry_imp)
    grouped_importance.sort(key=lambda r: r["delta_loss"], reverse=True)

    oof_payload: dict[str, Any] = {
        "n_obs": int(n_obs),
        "classes": classes,
        "y_true": y_all.tolist(),
        "super_learner_pred": np.round(oof_sl_final, 6).tolist(),
    }

    run_name = str(config.get("name") or "").strip()
    if not run_name:
        prefix = "Causal SL" if do_causal else "Super Learner"
        split_tag = f" | {100 - int(round(test_split_pct))}/{int(round(test_split_pct))}" if has_holdout else ""
        run_name = f"{prefix}: {response_var} ({n_repeats}×{n_outer_folds}/{n_inner_folds}{split_tag})"

    engine_info = get_python_backend_info()
    audit_report = {
        "python_engine": engine_info,
        "coverage_audit_ok": bool(coverage_audit_ok),
        "all_kkt_audits_ok": bool(all(kkt_audits_ok) and final_dev_kkt_ok),
        "max_outer_kkt_gap": float(max(kkt_gaps)) if kkt_gaps else 0.0,
        "final_dev_kkt_gap": float(final_dev_kkt_gap),
        "n_outer_splits_audited": int(len(kkt_gaps)),
        "warnings": audit_warnings,
    }

    run_id = new_id("mdl")
    result_dict = sanitize_json(
        {
            "id": run_id,
            "name": run_name,
            "dataset_source": str(config.get("dataset_source", "pooled")),
            "mode": "causal_super_learner" if do_causal else "prediction",
            "python_engine": engine_info,
            "response_var": response_var,
            "response_type": response_type,
            "response_ref_level": actual_resp_ref,
            "treatment_var": treatment_var if do_causal else None,
            "treatment_type": treatment_type if do_causal else None,
            "treatment_ref_level": actual_treat_ref if do_causal else None,
            "predictor_specs": predictor_specs,
            "imputation": {
                "method": imputation_method,
                "k": knn_k,
                "weights": knn_weights,
                "add_missing_indicators": add_missing_indicators,
                "total_cells_imputed": int(total_missing_imputed),
            },
            "cv_config": {
                "n_repeats": n_repeats,
                "n_outer_folds": n_outer_folds,
                "n_inner_folds": n_inner_folds,
                "total_outer_splits": len(outer_fold_metrics),
                "split_strategy": split_strategy,
                "group_col": group_col,
                "time_col": time_col,
                "time_gap": time_gap,
                "meta_loss": meta_loss if response_type == "qualitative" else "mse",
                "apply_recalibration": apply_recalibration,
                "decision_threshold": decision_threshold,
            },
            "split_config": {
                "has_holdout": has_holdout,
                "split_strategy": split_strategy,
                "train_pct": round(100.0 - test_split_pct, 1),
                "test_pct": round(test_split_pct, 1),
                "n_total": int(n_total_clean),
                "n_train": int(n_obs),
                "n_test": int(len(y_holdout)) if (has_holdout and y_holdout is not None) else 0,
            },
            "learners": learners,
            "summary_metrics": sl_summary,
            "discrete_sl_metrics": discrete_sl_summary,
            "repeat_metrics": repeat_metrics,
            "outer_fold_metrics": outer_fold_metrics,
            "super_learner_weights": weights_dict,
            "super_learner_weights_sd": weights_sd_dict,
            "final_dev_weights": final_dev_weights_dict,
            "base_learner_results": base_results,
            "clinical_evaluation": clinical_eval_dev,
            "holdout_results": holdout_results,
            "grouped_importance": grouped_importance,
            "audit_report": audit_report,
            "has_deployable_bundle": bool(all_native_python and len(fitted_native_models) == len(learners)),
            "data_audit": data_audit,
            "causal_results": causal_results,
            "glm_coefficients": glm_coefs,
            "oof_predictions": oof_payload,
            "parent_model_ids": [],
            "combine_method": None,
            "notes": str(config.get("notes", "")),
        }
    )

    if all_native_python and len(fitted_native_models) == len(learners):
        result_dict["_serializable_bundle"] = {
            "model_id": run_id,
            "model_name": run_name,
            "response_var": response_var,
            "response_type": response_type,
            "response_ref_level": actual_resp_ref,
            "classes": list(classes),
            "n_classes": int(n_classes),
            "predictor_specs": predictor_specs,
            "learners": list(learners),
            "weights": final_dev_weights_arr.astype(float),
            "cal_params": locked_cal_params,
            "decision_threshold": float(decision_threshold),
            "meta_loss": meta_loss,
            "preprocessor": locked_prep,
            "models": fitted_native_models,
            "engine_info": engine_info,
        }
    return result_dict


def compare_saved_models(models: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare 2 or more saved model runs on outer-CV metrics, paired tests, and causal ATEs."""
    if len(models) < 2:
        raise ValueError("Select at least 2 saved models to compare.")

    rtypes = {m.get("response_type") for m in models}
    if len(rtypes) > 1:
        raise ValueError("Selected models must share the same response_type (quantitative vs qualitative) to compare directly.")
    task_type = next(iter(rtypes))
    primary_key = "rmse" if task_type == "quantitative" else "log_loss"

    rows: list[dict[str, Any]] = []
    for m in models:
        sm = m.get("summary_metrics") or {}
        cv = m.get("cv_config") or {}
        causal_summary = None
        cr = m.get("causal_results")
        if cr:
            if cr.get("treatment_type") == "qualitative" and cr.get("contrasts"):
                c0 = cr["contrasts"][0]
                causal_summary = f"{c0['contrast']}: TMLE ATE={c0['tmle_ate']:+.3f} (p={c0['p_value']:.4g})"
            elif cr.get("treatment_type") == "quantitative":
                causal_summary = f"DML slope={cr['dml_slope']:+.3f} (p={cr['dml_p_value']:.4g})"

        rows.append(
            {
                "id": m["id"],
                "name": m["name"],
                "mode": m.get("mode"),
                "response_var": m.get("response_var"),
                "cv_summary": f"{cv.get('n_repeats', 1)}×{cv.get('n_outer_folds', 1)} / {cv.get('n_inner_folds', 1)}",
                "learners": m.get("learners", []),
                "weights": m.get("super_learner_weights", {}),
                "metrics": sm,
                "primary_loss": sm.get(primary_key, sm.get(f"oof_{primary_key}")),
                "causal_summary": causal_summary,
            }
        )

    rows.sort(key=lambda r: float(r["primary_loss"]) if r["primary_loss"] is not None else np.inf)
    best = models[[m["id"] for m in models].index(rows[0]["id"])]
    best_folds = [fm.get("super_learner_metrics", {}).get(primary_key) for fm in best.get("outer_fold_metrics", [])]

    pairwise_tests: list[dict[str, Any]] = []
    for m in models:
        if m["id"] == best["id"]:
            continue
        cur_folds = [fm.get("super_learner_metrics", {}).get(primary_key) for fm in m.get("outer_fold_metrics", [])]
        if len(best_folds) >= 2 and len(best_folds) == len(cur_folds):
            diffs = np.array(cur_folds, dtype=float) - np.array(best_folds, dtype=float)
            win_rate = float(np.mean(diffs > 0))
            if np.std(diffs) > 1e-12:
                t_stat, p_val = stats.ttest_rel(cur_folds, best_folds)
                p_val = float(p_val)
            else:
                t_stat, p_val = 0.0, 1.0
            pairwise_tests.append(
                {
                    "model_a": best["name"],
                    "model_b": m["name"],
                    "metric": primary_key,
                    "mean_diff_b_minus_a": round(float(np.mean(diffs)), 5),
                    "best_win_rate": round(win_rate, 3),
                    "paired_p_value": round(p_val, 5),
                }
            )

    return sanitize_json(
        {
            "task_type": task_type,
            "primary_metric": primary_key,
            "ranking": rows,
            "pairwise_tests": pairwise_tests,
        }
    )


def combine_saved_models(
    models: list[dict[str, Any]],
    method: str = "super_learner_optimal",
    custom_weights: Optional[dict[str, float]] = None,
    name: str = "",
) -> dict[str, Any]:
    """Combine 2+ compatible saved models using Super Learner convex weights, equal, or inverse-loss weighting."""
    if len(models) < 2:
        raise ValueError("Select at least 2 saved models to combine.")

    base = models[0]
    resp_var = base.get("response_var")
    resp_type = base.get("response_type")
    ds_src = base.get("dataset_source")
    base_oof = base.get("oof_predictions") or {}
    n_obs = base_oof.get("n_obs")
    classes = list(base_oof.get("classes") or [])
    y_true = np.asarray(base_oof.get("y_true") or [])

    if n_obs is None or len(y_true) == 0:
        raise ValueError("Saved models must include OOF predictions to be combined.")

    oof_list: list[np.ndarray] = []
    for m in models:
        if m.get("response_var") != resp_var or m.get("response_type") != resp_type or m.get("dataset_source") != ds_src:
            raise ValueError(
                f"Model '{m.get('name')}' is incompatible (must share response_var='{resp_var}', response_type='{resp_type}', and dataset_source='{ds_src}')."
            )
        mo = m.get("oof_predictions") or {}
        if mo.get("n_obs") != n_obs or list(mo.get("classes") or []) != classes:
            raise ValueError(f"Model '{m.get('name')}' has mismatched OOF sample size or class encoding.")
        oof_list.append(np.asarray(mo["super_learner_pred"], dtype=float))

    M = len(models)
    primary_key = "rmse" if resp_type == "quantitative" else "log_loss"

    if method == "equal_weight":
        w = np.full(M, 1.0 / M, dtype=float)
    elif method == "inverse_loss":
        losses = np.array(
            [max(1e-6, float((m.get("summary_metrics") or {}).get(f"oof_{primary_key}", 1.0))) for m in models],
            dtype=float,
        )
        inv = 1.0 / losses
        w = inv / np.sum(inv)
    elif method == "custom_weights" and custom_weights:
        raw_w = np.array([max(0.0, float(custom_weights.get(m["id"], 0.0))) for m in models], dtype=float)
        w = raw_w / np.sum(raw_w) if np.sum(raw_w) > 1e-9 else np.full(M, 1.0 / M)
    else:
        method = "super_learner_optimal"
        w = optimize_super_learner_weights(oof_list, y_true, resp_type)

    combined_oof = _weighted_blend(oof_list, w, resp_type)
    n_classes = len(classes) if resp_type == "qualitative" else 1
    m_oof = compute_metrics(y_true, combined_oof, resp_type, n_classes=n_classes)

    summary_metrics = dict(m_oof)
    for k, v in m_oof.items():
        summary_metrics[f"oof_{k}"] = v

    weights_map = {models[i]["name"]: round(float(w[i]), 4) for i in range(M)}

    # Combine causal ATE estimates if constituent models share the same causal structure
    combined_causal = None
    causal_models = [m for m in models if m.get("causal_results")]
    if len(causal_models) == M:
        t_vars = {m["causal_results"].get("treatment_var") for m in models}
        t_refs = {m["causal_results"].get("treatment_ref_level") for m in models}
        if len(t_vars) == 1 and len(t_refs) == 1:
            cr0 = models[0]["causal_results"]
            if cr0.get("treatment_type") == "qualitative":
                comb_contrasts = []
                for idx_c, c0 in enumerate(cr0.get("contrasts", [])):
                    ate_vals = [m["causal_results"]["contrasts"][idx_c]["tmle_ate"] for m in models]
                    g_vals = [m["causal_results"]["contrasts"][idx_c]["g_comp_ate"] for m in models]
                    se_vals = [m["causal_results"]["contrasts"][idx_c]["se"] for m in models]
                    tmle_c = float(np.dot(w, ate_vals))
                    g_c = float(np.dot(w, g_vals))
                    se_c = float(np.sqrt(np.sum((w ** 2) * (np.array(se_vals) ** 2))))
                    p_c = float(2.0 * stats.norm.sf(abs(tmle_c / max(1e-9, se_c))))
                    comb_contrasts.append(
                        {
                            "contrast": c0["contrast"],
                            "level": c0["level"],
                            "reference": c0["reference"],
                            "g_comp_ate": round(g_c, 4),
                            "tmle_ate": round(tmle_c, 4),
                            "se": round(se_c, 4),
                            "ci_low": round(tmle_c - 1.96 * se_c, 4),
                            "ci_high": round(tmle_c + 1.96 * se_c, 4),
                            "p_value": round(p_c, 6),
                        }
                    )
                combined_causal = {
                    "treatment_var": cr0["treatment_var"],
                    "treatment_type": "qualitative",
                    "treatment_ref_level": cr0.get("treatment_ref_level"),
                    "response_var": resp_var,
                    "response_type": resp_type,
                    "contrasts": comb_contrasts,
                }
            else:
                dml_vals = [m["causal_results"]["dml_slope"] for m in models]
                se_vals = [m["causal_results"]["dml_se"] for m in models]
                dml_c = float(np.dot(w, dml_vals))
                se_c = float(np.sqrt(np.sum((w ** 2) * (np.array(se_vals) ** 2))))
                p_c = float(2.0 * stats.norm.sf(abs(dml_c / max(1e-9, se_c))))
                combined_causal = {
                    "treatment_var": cr0["treatment_var"],
                    "treatment_type": "quantitative",
                    "dml_slope": round(dml_c, 4),
                    "dml_se": round(se_c, 4),
                    "dml_ci_low": round(dml_c - 1.96 * se_c, 4),
                    "dml_ci_high": round(dml_c + 1.96 * se_c, 4),
                    "dml_p_value": round(p_c, 6),
                }

    comb_name = name.strip() or f"Combined ({method}): " + " + ".join(m["name"][:18] for m in models[:3])
    return sanitize_json(
        {
            "id": new_id("mdl"),
            "name": comb_name,
            "dataset_source": ds_src,
            "mode": "combined_ensemble",
            "response_var": resp_var,
            "response_type": resp_type,
            "response_ref_level": base.get("response_ref_level"),
            "treatment_var": base.get("treatment_var"),
            "treatment_type": base.get("treatment_type"),
            "treatment_ref_level": base.get("treatment_ref_level"),
            "predictor_specs": base.get("predictor_specs", []),
            "imputation": base.get("imputation", {}),
            "cv_config": base.get("cv_config", {}),
            "learners": [m["name"] for m in models],
            "summary_metrics": summary_metrics,
            "outer_fold_metrics": [],
            "super_learner_weights": weights_map,
            "base_learner_results": {
                models[i]["id"]: {
                    "id": models[i]["id"],
                    "name": models[i]["name"],
                    "weight": round(float(w[i]), 4),
                    "metrics": models[i].get("summary_metrics", {}),
                }
                for i in range(M)
            },
            "causal_results": combined_causal,
            "glm_coefficients": [],
            "oof_predictions": {
                "n_obs": int(n_obs),
                "classes": classes,
                "y_true": y_true.tolist(),
                "super_learner_pred": np.round(combined_oof, 6).tolist(),
            },
            "parent_model_ids": [m["id"] for m in models],
            "combine_method": method,
            "notes": f"Combined {M} saved models using {method}.",
        }
    )


def score_external_dataframe(bundle: dict[str, Any], df_ext: pd.DataFrame) -> dict[str, Any]:
    """Score a new external DataFrame with a frozen full-development Super Learner bundle (Ch. 9 & 21)."""
    if df_ext is None or len(df_ext) == 0:
        raise ValueError("External dataset is empty.")

    predictor_specs = list(bundle["predictor_specs"])
    required_cols = [s["name"] for s in predictor_specs]
    missing_cols = [c for c in required_cols if c not in df_ext.columns]
    if missing_cols:
        raise ValueError(f"External dataset is missing required predictor column(s): {', '.join(missing_cols)}")

    prep: FoldPreprocessor = bundle["preprocessor"]
    X_ext, _, meta = prep.transform(df_ext, is_train=False)
    learners: list[str] = list(bundle["learners"])
    models: dict[str, Any] = bundle["models"]
    weights = np.asarray(bundle["weights"], dtype=float)
    response_type: str = bundle["response_type"]
    n_classes: int = int(bundle["n_classes"])
    classes: list[str] = list(bundle.get("classes") or [])
    cal_params = bundle.get("cal_params")

    base_preds_list: list[np.ndarray] = []
    base_preds_map: dict[str, np.ndarray] = {}
    for lid in learners:
        p = models[lid].predict(X_ext)
        base_preds_list.append(p)
        base_preds_map[lid] = p

    sl_pred = _weighted_blend(base_preds_list, weights, response_type)
    if cal_params is not None and response_type == "qualitative" and n_classes == 2:
        sl_pred = _apply_platt_recalibration(sl_pred, cal_params[0], cal_params[1])

    # Build preview rows (up to 50) + summary
    preview_rows: list[dict[str, Any]] = []
    n_ext = len(df_ext)
    for i in range(min(50, n_ext)):
        row: dict[str, Any] = {"row_index": i}
        if response_type == "quantitative":
            row["super_learner_pred"] = round(float(sl_pred[i]), 5)
            for lid in learners:
                row[lid] = round(float(base_preds_map[lid][i]), 5)
        else:
            p1 = float(sl_pred[i, 1]) if n_classes == 2 else float(np.max(sl_pred[i]))
            row["super_learner_prob"] = round(p1, 5)
            row["predicted_class"] = classes[int(np.argmax(sl_pred[i]))] if classes else str(int(np.argmax(sl_pred[i])))
        preview_rows.append(row)

    # Optional external validation if ground-truth response column is present
    response_var = bundle["response_var"]
    ext_eval: Optional[dict[str, Any]] = None
    if response_var in df_ext.columns:
        valid_mask, y_ext, _ = encode_response(
            df_ext[response_var], response_type, ref_level=bundle.get("response_ref_level")
        )
        if int(np.sum(valid_mask)) >= 5:
            sl_v = sl_pred[valid_mask]
            base_v = {lid: base_preds_map[lid][valid_mask] for lid in learners}
            ext_metrics = compute_metrics(y_ext, sl_v, response_type, n_classes=n_classes)
            ext_ci = _bootstrap_holdout_ci(y_ext, sl_v, response_type, n_classes, n_boot=200, seed=42)
            ext_paired = _bootstrap_paired_comparison(y_ext, sl_v, base_v, response_type, n_classes, n_boot=500, seed=42)
            ext_clin = (
                compute_clinical_evaluation(
                    y_ext, sl_v, n_classes=n_classes, custom_threshold=float(bundle.get("decision_threshold", 0.20))
                )
                if response_type == "qualitative" and n_classes == 2
                else None
            )
            ext_eval = {
                "n_valid_outcome": int(len(y_ext)),
                "metrics": ext_metrics,
                "bootstrap_ci": ext_ci,
                "paired_bootstrap_ci": ext_paired,
                "clinical_evaluation": ext_clin,
                "base_learner_metrics": {
                    lid: compute_metrics(y_ext, base_v[lid], response_type, n_classes=n_classes) for lid in learners
                },
            }

    return sanitize_json(
        {
            "model_id": bundle["model_id"],
            "model_name": bundle["model_name"],
            "n_rows_scored": int(n_ext),
            "n_missing_imputed": int(meta.get("n_missing_imputed", 0)),
            "response_var": response_var,
            "response_type": response_type,
            "classes": classes,
            "has_ground_truth_validation": ext_eval is not None,
            "external_validation": ext_eval,
            "preview_predictions": preview_rows,
        }
    )


def export_model_csv(model_run: dict[str, Any], kind: str = "predictions") -> str:
    """Export reproducible CSV tables (predictions, weights, or repeats) per Ch. 7 & 21."""
    buf = io.StringIO()
    writer = csv.writer(buf)

    if kind == "weights":
        learners = list(model_run.get("learners") or [])
        writer.writerow(["split_index", "repeat", "outer_fold", "n_train", "n_test", "kkt_gap", "kkt_audit_ok", "discrete_sl_winner", *learners])
        for fm in model_run.get("outer_fold_metrics") or []:
            wmap = fm.get("weights") or {}
            writer.writerow(
                [
                    fm.get("split_index"),
                    fm.get("repeat"),
                    fm.get("outer_fold"),
                    fm.get("n_train"),
                    fm.get("n_test"),
                    fm.get("kkt_gap", ""),
                    fm.get("kkt_audit_ok", ""),
                    fm.get("discrete_sl_winner", ""),
                    *[wmap.get(lid, "") for lid in learners],
                ]
            )
        return buf.getvalue()

    if kind == "repeats":
        per_rep = (model_run.get("repeat_metrics") or {}).get("per_repeat") or []
        if not per_rep:
            writer.writerow(["repeat"])
            return buf.getvalue()
        cols = list(per_rep[0].keys())
        writer.writerow(cols)
        for row in per_rep:
            writer.writerow([row.get(c, "") for c in cols])
        return buf.getvalue()

    # Default: outer OOF predictions
    oof = model_run.get("oof_predictions") or {}
    y_true = oof.get("y_true") or []
    sl_pred = oof.get("super_learner_pred") or []
    classes = oof.get("classes") or []
    if model_run.get("response_type") == "quantitative":
        writer.writerow(["row_index", "y_true", "super_learner_pred"])
        for i, (yt, yp) in enumerate(zip(y_true, sl_pred)):
            writer.writerow([i, yt, yp])
    else:
        prob_cols = [f"prob_{c}" for c in classes] if classes else ["prob_0", "prob_1"]
        writer.writerow(["row_index", "y_true_index", *prob_cols])
        for i, (yt, yp) in enumerate(zip(y_true, sl_pred)):
            vals = yp if isinstance(yp, list) else [1.0 - float(yp), float(yp)]
            writer.writerow([i, yt, *vals])
    return buf.getvalue()


def generate_tripod_methods_paragraph(model_run: dict[str, Any]) -> str:
    """Auto-generate a reproducible TRIPOD+AI Methods & Audit summary from a saved model run (Ch. 22)."""
    cv = model_run.get("cv_config") or {}
    sp = model_run.get("split_config") or {}
    imp = model_run.get("imputation") or {}
    aud = model_run.get("audit_report") or {}
    sm = model_run.get("summary_metrics") or {}
    eng = model_run.get("python_engine") or {}
    ho = model_run.get("holdout_results")
    learners = model_run.get("learners") or []
    is_quant = model_run.get("response_type") == "quantitative"

    split_desc = (
        f"Data (n={sp.get('n_total')}) were partitioned ({sp.get('train_pct')}% development n={sp.get('n_train')}, "
        f"{sp.get('test_pct')}% untouched holdout test n={sp.get('n_test')}) using {cv.get('split_strategy', 'stratified')} splitting."
        if sp.get("has_holdout")
        else f"All n={sp.get('n_total', (model_run.get('oof_predictions') or {}).get('n_obs'))} eligible observations were evaluated using full-sample {cv.get('split_strategy', 'stratified')} repeated nested cross-validation."
    )
    loss_name = "mean squared error (MSE)" if is_quant else ("Brier score" if cv.get("meta_loss") == "brier" else "binomial/multinomial log-loss")
    metric_str = (
        f"mean outer RMSE={sm.get('rmse')} (SD={sm.get('rmse_sd')}), R²={sm.get('r2')}"
        if is_quant
        else f"mean outer log-loss={sm.get('log_loss')} (SD={sm.get('log_loss_sd')}), AUROC={sm.get('auc')}, Brier={sm.get('brier')}"
    )
    ho_str = ""
    if ho:
        hm = ho.get("metrics") or {}
        if is_quant:
            ho_str = f" On the untouched holdout test set (n={ho.get('n_test')}), the locked full-development Super Learner achieved RMSE={hm.get('rmse')} and R²={hm.get('r2')}."
        else:
            ho_str = f" On the untouched holdout test set (n={ho.get('n_test')}), the locked full-development Super Learner achieved log-loss={hm.get('log_loss')}, AUROC={hm.get('auc')}, Brier={hm.get('brier')}, and Scaled Brier (IPA)={hm.get('scaled_brier')}."

    lines = [
        f"# TRIPOD+AI Methods & Reproducibility Summary — {model_run.get('name')}",
        "",
        f"**Engine:** {eng.get('engine_label', 'Python')} | **Response:** `{model_run.get('response_var')}` ({model_run.get('response_type')}) | **Mode:** `{model_run.get('mode')}`",
        "",
        "## Methods Paragraph",
        (
            f"We developed and validated a convex Super Learner for `{model_run.get('response_var')}` ({model_run.get('response_type')}) "
            f"using {len(learners)} prespecified candidate learners ({', '.join(learners)}). {split_desc} "
            f"Natural outcome prevalence was preserved without artificial oversampling or SMOTE. "
            f"Missing predictor values were handled strictly inside each training fold using outcome-free `{imp.get('method')}` imputation "
            f"({imp.get('total_cells_imputed', 0)} imputed cells across outer splits). "
            f"Model development and internal assessment used {cv.get('n_repeats')}×{cv.get('n_outer_folds')} repeated outer cross-validation "
            f"({cv.get('total_outer_splits')} outer splits) with {cv.get('n_inner_folds')}-fold inner cross-validation for hyperparameter tuning "
            f"and simplex-constrained convex weight optimization minimizing {loss_name} via analytic gradients (SLSQP + KKT gap verification; "
            f"max outer KKT gap = {aud.get('max_outer_kkt_gap', 0):.2e}, coverage audit = {'passed' if aud.get('coverage_audit_ok', True) else 'flagged'}). "
            f"Across outer development splits, the Super Learner achieved {metric_str}.{ho_str} "
            f"A separate full-development refit re-estimated final ensemble weights on all development observations for deployment."
        ),
        "",
        "## Final Full-Development Weights",
        ", ".join(f"`{k}`: {v}" for k, v in (model_run.get("final_dev_weights") or model_run.get("super_learner_weights") or {}).items()),
    ]
    return "\n".join(lines) + "\n"
