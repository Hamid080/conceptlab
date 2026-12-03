"""Stage 4 Multi-Engine Evaluation Suite for Conceptual Frameworks."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from ..data_loader import build_pooled_and_per_dataset_matrices
from ..models import Construct, Edge, FrameworkVersion, sanitize_json
from .stats_utils import (
    VectorizedGBDT,
    build_causal_nx_graph,
    check_dag_acyclic,
    compute_construct_scores,
    distance_correlation,
    linear_cv_r2,
    ols_regression,
    partial_correlation,
    safe_zscore,
)


def _cronbach_alpha_aligned(df: pd.DataFrame, cols: list[str], loadings: dict[str, float]) -> float:
    if len(cols) < 2:
        return 1.0
    mat = np.column_stack([safe_zscore(df[c].to_numpy(dtype=float)) for c in cols])
    for j, c in enumerate(cols):
        if loadings.get(c, 1.0) < 0:
            mat[:, j] *= -1.0
    item_vars = np.var(mat, axis=0, ddof=1)
    total_var = float(np.var(np.sum(mat, axis=1), ddof=1))
    if total_var < 1e-12:
        return 0.0
    k = len(cols)
    return float(np.clip((k / (k - 1.0)) * (1.0 - float(np.sum(item_vars)) / total_var), -1.0, 1.0))


def _evaluate_measurement(
    df_z: pd.DataFrame,
    constructs: list[Construct],
    construct_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Engine 1: Reliability (Alpha, CR, AVE), indicator loadings, and HTMT discriminant validity."""
    construct_reports: list[dict[str, Any]] = []
    multi_item_constructs: list[Construct] = []

    for c in constructs:
        meta = construct_meta.get(c.id, {})
        present = meta.get("present_indicators", [])
        loadings: dict[str, float] = meta.get("loadings", {})
        if not present:
            construct_reports.append(
                {
                    "construct_id": c.id,
                    "name": c.name,
                    "kind": c.kind,
                    "n_indicators": len(c.indicators),
                    "present_indicators": 0,
                    "coverage": 0.0,
                    "alpha": None,
                    "cr": None,
                    "ave": None,
                    "loadings": {},
                    "weak_indicators": [],
                    "status": "missing_data",
                }
            )
            continue

        if len(present) == 1:
            construct_reports.append(
                {
                    "construct_id": c.id,
                    "name": c.name,
                    "kind": c.kind,
                    "n_indicators": len(c.indicators),
                    "present_indicators": 1,
                    "coverage": meta.get("coverage", 1.0),
                    "alpha": None,
                    "cr": None,
                    "ave": None,
                    "loadings": loadings,
                    "weak_indicators": [],
                    "status": "single_indicator",
                }
            )
            continue

        multi_item_constructs.append(c)
        lds = [abs(float(loadings.get(col, 0.0))) for col in present]
        sum_l = sum(lds)
        sum_err = sum(max(0.0, 1.0 - ld ** 2) for ld in lds)
        cr = (sum_l ** 2) / max(1e-12, (sum_l ** 2 + sum_err))
        ave = float(np.mean([ld ** 2 for ld in lds]))
        alpha = _cronbach_alpha_aligned(df_z, present, loadings)

        weak = [
            {"indicator": col, "loading": round(float(loadings.get(col, 0.0)), 3)}
            for col in present
            if abs(float(loadings.get(col, 0.0))) < 0.45
        ]
        status = "reliable"
        if weak or ave < 0.50 or cr < 0.70:
            status = "needs_refinement"

        construct_reports.append(
            {
                "construct_id": c.id,
                "name": c.name,
                "kind": c.kind,
                "n_indicators": len(c.indicators),
                "present_indicators": len(present),
                "coverage": meta.get("coverage", 1.0),
                "alpha": round(alpha, 3),
                "cr": round(cr, 3),
                "ave": round(ave, 3),
                "loadings": loadings,
                "weak_indicators": weak,
                "status": status,
            }
        )

    # Discriminant validity via HTMT across multi-indicator constructs
    htmt_pairs: list[dict[str, Any]] = []
    for i in range(len(multi_item_constructs)):
        for j in range(i + 1, len(multi_item_constructs)):
            ca, cb = multi_item_constructs[i], multi_item_constructs[j]
            inds_a = construct_meta[ca.id]["present_indicators"]
            inds_b = construct_meta[cb.id]["present_indicators"]
            hetero = [
                abs(float(np.corrcoef(df_z[xa], df_z[xb])[0, 1]))
                for xa in inds_a
                for xb in inds_b
            ]
            mono_a = [
                abs(float(np.corrcoef(df_z[inds_a[p]], df_z[inds_a[q]])[0, 1]))
                for p in range(len(inds_a))
                for q in range(p + 1, len(inds_a))
            ]
            mono_b = [
                abs(float(np.corrcoef(df_z[inds_b[p]], df_z[inds_b[q]])[0, 1]))
                for p in range(len(inds_b))
                for q in range(p + 1, len(inds_b))
            ]
            if not hetero or not mono_a or not mono_b:
                continue
            htmt = float(np.mean(hetero)) / float(np.sqrt(max(1e-6, float(np.mean(mono_a)) * float(np.mean(mono_b)))))
            htmt_pairs.append(
                {
                    "construct_a_id": ca.id,
                    "construct_b_id": cb.id,
                    "construct_a": ca.name,
                    "construct_b": cb.name,
                    "htmt": round(htmt, 3),
                    "flagged": bool(htmt > 0.90),
                }
            )

    htmt_pairs.sort(key=lambda d: d["htmt"], reverse=True)
    return {
        "constructs": construct_reports,
        "htmt_pairs": htmt_pairs,
        "n_multi_item": len(multi_item_constructs),
    }


def _evaluate_structural_and_sem(
    scores_df: pd.DataFrame,
    constructs: list[Construct],
    edges: list[Edge],
    n_bootstrap: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Engine 2: Standardized OLS path tests, bootstrap 95% CIs, and global SEM fit indices."""
    c_by_id = {c.id: c for c in constructs}
    active_ids = [c.id for c in constructs if c.id in scores_df.columns]
    active_set = set(active_ids)

    structural_edges = [
        e for e in edges
        if e.relation_type in {"direct", "mediates"}
        and e.source_id in active_set
        and e.target_id in active_set
        and e.source_id != e.target_id
    ]
    mod_edges = [
        e for e in edges
        if e.relation_type == "moderates"
        and e.source_id in active_set
        and e.target_id in active_set
        and e.source_id != e.target_id
    ]
    corr_edges = [
        e for e in edges
        if e.relation_type == "correlates"
        and e.source_id in active_set
        and e.target_id in active_set
        and e.source_id != e.target_id
    ]

    # Group incoming structural & moderation predictors per target
    incoming_struct: dict[str, list[Edge]] = {}
    for e in structural_edges:
        incoming_struct.setdefault(e.target_id, []).append(e)

    incoming_mod: dict[str, list[Edge]] = {}
    for e in mod_edges:
        incoming_mod.setdefault(e.target_id, []).append(e)

    rng = np.random.default_rng(seed)
    n_rows = len(scores_df)

    path_results: list[dict[str, Any]] = []
    endogenous_r2: dict[str, dict[str, Any]] = {}
    beta_matrix_map: dict[tuple[str, str], float] = {}

    for target_id, in_edges in incoming_struct.items():
        # Unique structural parent IDs
        parent_ids = list(dict.fromkeys(e.source_id for e in in_edges))
        X_cols: list[np.ndarray] = [scores_df[pid].to_numpy(dtype=float) for pid in parent_ids]
        feat_names: list[str] = [f"path::{pid}" for pid in parent_ids]

        # Include declared moderation main effects (if not already parent) + interactions
        mod_map: dict[str, tuple[Edge, str, str]] = {}
        for me in incoming_mod.get(target_id, []):
            focal = me.moderated_edge_source_id
            if not focal or focal not in parent_ids:
                focal = parent_ids[0]
            mod_id = me.source_id
            if mod_id not in parent_ids:
                parent_ids.append(mod_id)
                X_cols.append(scores_df[mod_id].to_numpy(dtype=float))
                feat_names.append(f"mod_main::{mod_id}")
            int_key = f"mod_int::{me.id}"
            X_cols.append(
                safe_zscore(scores_df[focal].to_numpy(dtype=float))
                * safe_zscore(scores_df[mod_id].to_numpy(dtype=float))
            )
            feat_names.append(int_key)
            mod_map[int_key] = (me, focal, mod_id)

        X_mat = np.column_stack(X_cols)
        y_vec = scores_df[target_id].to_numpy(dtype=float)
        reg = ols_regression(X_mat, y_vec, feat_names)

        # Bootstrap standardized betas
        boot_betas = np.zeros((max(1, n_bootstrap), len(feat_names)), dtype=float)
        if n_bootstrap > 0 and n_rows >= 20:
            for b_idx in range(n_bootstrap):
                idx = rng.integers(0, n_rows, size=n_rows)
                Xb = X_mat[idx]
                yb = y_vec[idx]
                Xd = np.column_stack([np.ones(n_rows), Xb])
                coef_b, _, _, _ = np.linalg.lstsq(Xd, yb, rcond=None)
                y_sd = float(np.std(yb))
                for j in range(len(feat_names)):
                    x_sd = float(np.std(Xb[:, j]))
                    boot_betas[b_idx, j] = coef_b[j + 1] * (x_sd / y_sd) if y_sd > 1e-12 else 0.0

        feat_lookup = {f["name"]: (j, f) for j, f in enumerate(reg["features"])}

        max_vif = max((f["vif"] for f in reg["features"]), default=1.0)
        endogenous_r2[target_id] = {
            "construct_id": target_id,
            "construct_name": c_by_id[target_id].name,
            "r2": reg["r2"],
            "adj_r2": reg["adj_r2"],
            "rmse": reg["rmse"],
            "residual_var": round(max(0.02, 1.0 - reg["r2"]), 4),
            "max_vif": round(max_vif, 3),
            "n_predictors": len(feat_names),
        }

        for e in in_edges:
            key = f"path::{e.source_id}"
            j_idx, f = feat_lookup[key]
            beta = float(f["beta"])
            beta_matrix_map[(e.source_id, target_id)] = beta
            ci_low = float(np.quantile(boot_betas[:, j_idx], 0.025)) if n_bootstrap > 0 else beta - 1.96 * f["se"]
            ci_high = float(np.quantile(boot_betas[:, j_idx], 0.975)) if n_bootstrap > 0 else beta + 1.96 * f["se"]

            if e.expected_sign == "positive":
                sign_match = beta > 0
            elif e.expected_sign == "negative":
                sign_match = beta < 0
            else:
                sign_match = True

            if f["p_value"] < 0.01 and abs(beta) >= 0.15 and sign_match:
                status = "strong"
            elif f["p_value"] < 0.05 and abs(beta) >= 0.08 and sign_match:
                status = "moderate"
            elif f["p_value"] < 0.05:
                status = "weak"
            else:
                status = "unsupported"

            path_results.append(
                {
                    "edge_id": e.id,
                    "source_id": e.source_id,
                    "target_id": e.target_id,
                    "source_name": c_by_id[e.source_id].name,
                    "target_name": c_by_id[target_id].name,
                    "relation_type": e.relation_type,
                    "expected_sign": e.expected_sign,
                    "beta": round(beta, 4),
                    "se": round(f["se"], 4),
                    "t_stat": round(f["t_stat"], 3),
                    "p_value": round(f["p_value"], 6),
                    "ci_low": round(ci_low, 4),
                    "ci_high": round(ci_high, 4),
                    "f2": round(f["f2"], 4),
                    "vif": round(f["vif"], 3),
                    "sign_match": bool(sign_match),
                    "support_status": status,
                }
            )

    # Global Covariance-Structure SEM Fit (over constructs involved in structural or correlation edges)
    connected_ids = sorted(
        {e.source_id for e in structural_edges + corr_edges}
        | {e.target_id for e in structural_edges + corr_edges}
    )
    sem_fit = {
        "n_constructs": len(connected_ids),
        "srmr": None,
        "cfi": None,
        "rmsea": None,
        "chi2": None,
        "df": 0,
        "aic": None,
        "bic": None,
        "status": "not_applicable",
    }

    if len(connected_ids) >= 2 and structural_edges:
        is_acyc, _ = check_dag_acyclic([c for c in constructs if c.id in connected_ids], structural_edges)
        if is_acyc:
            m = len(connected_ids)
            idx_map = {cid: idx for idx, cid in enumerate(connected_ids)}
            Z = scores_df[connected_ids].to_numpy(dtype=float)
            S = np.corrcoef(Z, rowvar=False)
            S = np.nan_to_num(S, nan=0.0)
            np.fill_diagonal(S, 1.0)

            B = np.zeros((m, m), dtype=float)
            for (src, dst), beta in beta_matrix_map.items():
                if src in idx_map and dst in idx_map:
                    B[idx_map[dst], idx_map[src]] = beta

            exo_ids = [cid for cid in connected_ids if cid not in endogenous_r2]
            Psi = np.eye(m, dtype=float)
            for cid in connected_ids:
                if cid in endogenous_r2:
                    Psi[idx_map[cid], idx_map[cid]] = max(0.02, endogenous_r2[cid]["residual_var"])
            for i in range(len(exo_ids)):
                for j in range(i + 1, len(exo_ids)):
                    ui, uj = idx_map[exo_ids[i]], idx_map[exo_ids[j]]
                    Psi[ui, uj] = Psi[uj, ui] = float(S[ui, uj])
            for ce in corr_edges:
                if ce.source_id in idx_map and ce.target_id in idx_map:
                    ui, uj = idx_map[ce.source_id], idx_map[ce.target_id]
                    Psi[ui, uj] = Psi[uj, ui] = float(S[ui, uj]) * 0.5

            try:
                M_inv = np.linalg.inv(np.eye(m) - B)
                Sigma_hat = M_inv @ Psi @ M_inv.T
                # Normalize implied matrix to correlation scale for SRMR comparability
                diag_sqrt = np.sqrt(np.maximum(1e-8, np.diag(Sigma_hat)))
                Sigma_corr = Sigma_hat / np.outer(diag_sqrt, diag_sqrt)
                Sigma_corr = 0.5 * (Sigma_corr + Sigma_corr.T)

                tril_idx = np.tril_indices(m, k=-1)
                diffs = S[tril_idx] - Sigma_corr[tril_idx]
                srmr = float(np.sqrt(np.mean(diffs ** 2))) if len(diffs) > 0 else 0.0

                S_reg = S + 1e-5 * np.eye(m)
                Sig_reg = Sigma_corr + 1e-5 * np.eye(m)
                sign_s, logdet_s = np.linalg.slogdet(S_reg)
                sign_sig, logdet_sig = np.linalg.slogdet(Sig_reg)
                if sign_s > 0 and sign_sig > 0:
                    f_ml = max(0.0, float(logdet_sig + np.trace(S_reg @ np.linalg.inv(Sig_reg)) - logdet_s - m))
                else:
                    f_ml = 0.0
                chi2 = max(0.0, (n_rows - 1) * f_ml)

                free_params = (
                    len(exo_ids) * (len(exo_ids) + 1) // 2
                    + len(structural_edges)
                    + len(endogenous_r2)
                    + len(corr_edges)
                )
                df_sem = m * (m + 1) // 2 - free_params

                if df_sem > 0:
                    rmsea = float(np.sqrt(max(0.0, (chi2 - df_sem) / (df_sem * max(1, n_rows - 1)))))
                    chi2_null = max(1e-6, -(n_rows - 1) * float(logdet_s))
                    df_null = max(1, m * (m - 1) // 2)
                    cfi = float(np.clip(1.0 - max(0.0, chi2 - df_sem) / max(1e-6, chi2_null - df_null), 0.0, 1.0))
                else:
                    rmsea = 0.0
                    cfi = 1.0

                aic = float(chi2 + 2.0 * free_params)
                bic = float(chi2 + np.log(max(2, n_rows)) * free_params)
                sem_fit = {
                    "n_constructs": m,
                    "srmr": round(srmr, 4),
                    "cfi": round(cfi, 4),
                    "rmsea": round(rmsea, 4),
                    "chi2": round(chi2, 2),
                    "df": int(df_sem),
                    "aic": round(aic, 2),
                    "bic": round(bic, 2),
                    "status": "good" if srmr <= 0.08 and cfi >= 0.90 else ("acceptable" if srmr <= 0.11 else "poor"),
                }
            except np.linalg.LinAlgError:
                sem_fit["status"] = "singular_covariance"
        else:
            sem_fit["status"] = "cyclic_graph"

    return {
        "paths": path_results,
        "endogenous": list(endogenous_r2.values()),
        "sem_fit": sem_fit,
    }


def _evaluate_causal_falsification(
    scores_df: pd.DataFrame,
    constructs: list[Construct],
    edges: list[Edge],
    path_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Engine 3: Shipley d-separation basis-set tests + residual independence directionality."""
    c_by_id = {c.id: c for c in constructs}
    active_constructs = [c for c in constructs if c.id in scores_df.columns]
    active_edges = [
        e for e in edges
        if e.relation_type in {"direct", "mediates"}
        and e.source_id in scores_df.columns
        and e.target_id in scores_df.columns
    ]

    g = build_causal_nx_graph(active_constructs, active_edges)
    if not nx.is_directed_acyclic_graph(g):
        return {
            "is_acyclic": False,
            "claims": [],
            "violated_claims": [],
            "pass_rate": 0.0,
            "shipley_c": None,
            "shipley_df": 0,
            "shipley_p": None,
            "directionality_flags": [],
        }

    topo = list(nx.topological_sort(g))
    # Only test d-separation over connected constructs + all constructs in framework
    claims: list[dict[str, Any]] = []
    violated: list[dict[str, Any]] = []
    p_vals_for_fisher: list[float] = []

    for i in range(len(topo)):
        for j in range(i + 1, len(topo)):
            u, v = topo[i], topo[j]
            if g.has_edge(u, v) or g.has_edge(v, u):
                continue
            # Also skip if both u and v are isolated nodes with 0 degree (unconnected distractors)
            if g.degree(u) == 0 and g.degree(v) == 0:
                continue
            pa_u = set(g.predecessors(u))
            pa_v = set(g.predecessors(v))
            cond = sorted((pa_u | pa_v) - {u, v})
            res = partial_correlation(scores_df, u, v, cond)
            passed = bool(res["p_value"] >= 0.05 or abs(res["r"]) < 0.08)
            claim = {
                "u_id": u,
                "v_id": v,
                "u_name": c_by_id[u].name,
                "v_name": c_by_id[v].name,
                "conditioning_ids": cond,
                "conditioning_names": [c_by_id[cid].name for cid in cond],
                "partial_r": res["r"],
                "p_value": round(res["p_value"], 6),
                "passed": passed,
            }
            claims.append(claim)
            p_vals_for_fisher.append(max(1e-12, float(res["p_value"])))
            if not passed:
                violated.append(claim)

    violated.sort(key=lambda d: abs(d["partial_r"]), reverse=True)
    pass_rate = (
        sum(1 for c in claims if c["passed"]) / len(claims)
        if claims
        else 1.0
    )

    if p_vals_for_fisher:
        fisher_c = float(-2.0 * sum(np.log(p) for p in p_vals_for_fisher))
        df_c = 2 * len(p_vals_for_fisher)
        shipley_p = float(stats.chi2.sf(fisher_c, df=df_c))
    else:
        fisher_c = 0.0
        df_c = 0
        shipley_p = 1.0

    # Residual-predictor directionality check on supported edges
    directionality_flags: list[dict[str, Any]] = []
    for p_item in path_results:
        if p_item["p_value"] >= 0.05 or abs(p_item["beta"]) < 0.12:
            continue
        src, dst = p_item["source_id"], p_item["target_id"]
        xu = scores_df[src].to_numpy(dtype=float)
        yv = scores_df[dst].to_numpy(dtype=float)
        b_uv = float(np.dot(xu, yv) / max(1e-12, np.dot(xu, xu)))
        b_vu = float(np.dot(yv, xu) / max(1e-12, np.dot(yv, yv)))
        dcor_fwd = distance_correlation(xu, yv - b_uv * xu)
        dcor_rev = distance_correlation(yv, xu - b_vu * yv)
        # Check if reversing edge keeps DAG acyclic
        g_rev = g.copy()
        if g_rev.has_edge(src, dst):
            g_rev.remove_edge(src, dst)
        g_rev.add_edge(dst, src)
        rev_acyclic = nx.is_directed_acyclic_graph(g_rev)
        asymmetry = dcor_fwd - dcor_rev  # > 0 means reverse residual is MORE independent
        if asymmetry > 0.035 and rev_acyclic:
            directionality_flags.append(
                {
                    "edge_id": p_item["edge_id"],
                    "source_id": src,
                    "target_id": dst,
                    "source_name": c_by_id[src].name,
                    "target_name": c_by_id[dst].name,
                    "dcor_forward_residual": round(dcor_fwd, 4),
                    "dcor_reverse_residual": round(dcor_rev, 4),
                    "asymmetry": round(asymmetry, 4),
                }
            )

    return {
        "is_acyclic": True,
        "n_claims": len(claims),
        "n_violated": len(violated),
        "pass_rate": round(pass_rate, 4),
        "shipley_c": round(fisher_c, 3),
        "shipley_df": int(df_c),
        "shipley_p": round(shipley_p, 6),
        "claims": claims[:40],
        "violated_claims": violated,
        "directionality_flags": directionality_flags,
    }


def _evaluate_predictive_oracle(
    scores_df: pd.DataFrame,
    constructs: list[Construct],
    edges: list[Edge],
    cv_folds: int = 5,
) -> dict[str, Any]:
    """Engine 4: Out-of-fold predictive R^2 vs GBDT parents vs All-non-descendants oracle."""
    c_by_id = {c.id: c for c in constructs}
    active_ids = [c.id for c in constructs if c.id in scores_df.columns]
    active_edges = [
        e for e in edges
        if e.relation_type in {"direct", "mediates"}
        and e.source_id in scores_df.columns
        and e.target_id in scores_df.columns
    ]
    mod_edges = [
        e for e in edges
        if e.relation_type == "moderates"
        and e.source_id in scores_df.columns
        and e.target_id in scores_df.columns
    ]

    g = build_causal_nx_graph([c for c in constructs if c.id in scores_df.columns], active_edges)
    targets = [cid for cid in active_ids if g.in_degree(cid) > 0]
    if not targets:
        return {"targets": []}

    results: list[dict[str, Any]] = []
    for target_id in targets:
        parents = list(dict.fromkeys(g.predecessors(target_id)))
        y = scores_df[target_id].to_numpy(dtype=float)

        # Declared linear matrix includes parents + declared moderation main/interaction terms
        lin_cols = [scores_df[p].to_numpy(dtype=float) for p in parents]
        base_parents_for_gbdt = list(parents)
        for me in mod_edges:
            if me.target_id == target_id:
                focal = me.moderated_edge_source_id if me.moderated_edge_source_id in parents else parents[0]
                if me.source_id not in base_parents_for_gbdt:
                    base_parents_for_gbdt.append(me.source_id)
                    lin_cols.append(scores_df[me.source_id].to_numpy(dtype=float))
                lin_cols.append(
                    safe_zscore(scores_df[focal].to_numpy(dtype=float))
                    * safe_zscore(scores_df[me.source_id].to_numpy(dtype=float))
                )

        X_lin = np.column_stack(lin_cols)
        X_par = scores_df[base_parents_for_gbdt].to_numpy(dtype=float)

        lin_r2 = linear_cv_r2(X_lin, y, k=cv_folds)
        gbdt_par = VectorizedGBDT(n_estimators=30, learning_rate=0.1, max_depth=3, min_samples_leaf=10)
        nl_par_r2 = gbdt_par.cross_val_r2(X_par, y, k=cv_folds)

        descendants = nx.descendants(g, target_id) if nx.is_directed_acyclic_graph(g) else set()
        oracle_pool = [cid for cid in active_ids if cid != target_id and cid not in descendants]
        if not oracle_pool:
            oracle_pool = base_parents_for_gbdt

        X_oracle = scores_df[oracle_pool].to_numpy(dtype=float)
        gbdt_oracle = VectorizedGBDT(n_estimators=30, learning_rate=0.1, max_depth=3, min_samples_leaf=10)
        oracle_r2 = gbdt_oracle.cross_val_r2(X_oracle, y, k=cv_folds)

        best_framework_r2 = max(lin_r2, nl_par_r2)
        nonlinearity_gap = max(0.0, nl_par_r2 - lin_r2)
        omitted_gap = max(0.0, oracle_r2 - best_framework_r2)

        top_omitted: list[dict[str, Any]] = []
        non_parent_pool = [cid for cid in oracle_pool if cid not in set(base_parents_for_gbdt)]
        if omitted_gap > 0.04 and non_parent_pool:
            imps = gbdt_oracle.permutation_importance(X_oracle, y, k=3, n_repeats=3)
            for idx in np.argsort(imps)[::-1]:
                cid = oracle_pool[idx]
                if cid in non_parent_pool and imps[idx] >= 0.03:
                    # Also check linear/nonlinear correlation with residuals of linear model
                    top_omitted.append(
                        {
                            "construct_id": cid,
                            "construct_name": c_by_id[cid].name,
                            "importance": round(float(imps[idx]), 4),
                        }
                    )

        interaction_candidates: list[dict[str, Any]] = []
        if nonlinearity_gap > 0.03 and len(base_parents_for_gbdt) >= 2:
            declared_mods = {
                tuple(sorted([me.source_id, me.moderated_edge_source_id or ""]))
                for me in mod_edges
                if me.target_id == target_id
            }
            X_base_cols = [scores_df[p].to_numpy(dtype=float) for p in base_parents_for_gbdt]
            base_reg = ols_regression(np.column_stack(X_base_cols), y, base_parents_for_gbdt)
            for ia in range(len(base_parents_for_gbdt)):
                for ib in range(ia + 1, len(base_parents_for_gbdt)):
                    pa, pb = base_parents_for_gbdt[ia], base_parents_for_gbdt[ib]
                    if tuple(sorted([pa, pb])) in declared_mods:
                        continue
                    xw = safe_zscore(scores_df[pa].to_numpy(dtype=float)) * safe_zscore(scores_df[pb].to_numpy(dtype=float))
                    full_reg = ols_regression(np.column_stack(X_base_cols + [xw]), y, base_parents_for_gbdt + ["int"])
                    fint = full_reg["features"][-1]
                    delta_r2 = max(0.0, full_reg["r2"] - base_reg["r2"])
                    if fint["p_value"] < 0.02 and abs(fint["beta"]) >= 0.08 and delta_r2 >= 0.012:
                        ba = abs(base_reg["features"][ia]["beta"])
                        bb = abs(base_reg["features"][ib]["beta"])
                        focal, mod = (pa, pb) if ba >= bb else (pb, pa)
                        interaction_candidates.append(
                            {
                                "moderator_id": mod,
                                "focal_id": focal,
                                "moderator_name": c_by_id[mod].name,
                                "focal_name": c_by_id[focal].name,
                                "beta_int": fint["beta"],
                                "p_value": fint["p_value"],
                                "delta_r2": round(delta_r2, 4),
                            }
                        )

        results.append(
            {
                "target_id": target_id,
                "target_name": c_by_id[target_id].name,
                "parents": [c_by_id[p].name for p in base_parents_for_gbdt],
                "linear_cv_r2": round(lin_r2, 4),
                "nonlinear_parents_cv_r2": round(nl_par_r2, 4),
                "oracle_all_cv_r2": round(oracle_r2, 4),
                "nonlinearity_gap": round(nonlinearity_gap, 4),
                "omitted_variable_gap": round(omitted_gap, 4),
                "top_omitted_predictors": top_omitted[:3],
                "interaction_candidates": interaction_candidates[:2],
            }
        )

    return {"targets": results}


def _evaluate_mediation_moderation(
    scores_df: pd.DataFrame,
    constructs: list[Construct],
    edges: list[Edge],
    n_bootstrap: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Engine 5: Verify 2-hop mediation indirect effects and interaction moderation slopes."""
    c_by_id = {c.id: c for c in constructs}
    struct_edges = [
        e for e in edges
        if e.relation_type in {"direct", "mediates"}
        and e.source_id in scores_df.columns
        and e.target_id in scores_df.columns
    ]
    mod_edges = [
        e for e in edges
        if e.relation_type == "moderates"
        and e.source_id in scores_df.columns
        and e.target_id in scores_df.columns
    ]

    parents_map: dict[str, list[str]] = {}
    for e in struct_edges:
        parents_map.setdefault(e.target_id, []).append(e.source_id)

    rng = np.random.default_rng(seed)
    n = len(scores_df)

    # Mediation chains X -> M -> Y
    mediations: list[dict[str, Any]] = []
    seen_chains: set[tuple[str, str, str]] = set()
    for e1 in struct_edges:
        for e2 in struct_edges:
            if e1.target_id != e2.source_id or e1.source_id == e2.target_id:
                continue
            x, m, y = e1.source_id, e1.target_id, e2.target_id
            if (x, m, y) in seen_chains:
                continue
            seen_chains.add((x, m, y))

            m_preds = list(dict.fromkeys([x] + [p for p in parents_map.get(m, []) if p != m]))
            y_preds = list(dict.fromkeys([x, m] + [p for p in parents_map.get(y, []) if p not in {x, m, y}]))

            reg_m = ols_regression(scores_df[m_preds].to_numpy(dtype=float), scores_df[m].to_numpy(dtype=float), m_preds)
            reg_y = ols_regression(scores_df[y_preds].to_numpy(dtype=float), scores_df[y].to_numpy(dtype=float), y_preds)

            fa = next(f for f in reg_m["features"] if f["name"] == x)
            fb = next(f for f in reg_y["features"] if f["name"] == m)
            fc = next(f for f in reg_y["features"] if f["name"] == x)
            a, se_a = fa["beta"], max(1e-6, fa["se"])
            b, se_b = fb["beta"], max(1e-6, fb["se"])
            c_prime = fc["beta"]
            indirect = a * b
            sobel_se = float(np.sqrt((b ** 2) * (se_a ** 2) + (a ** 2) * (se_b ** 2)))
            z_sobel = indirect / sobel_se if sobel_se > 1e-12 else 0.0
            sobel_p = float(2.0 * stats.norm.sf(abs(z_sobel)))

            # Fast bootstrap for indirect effect
            Xm = scores_df[m_preds].to_numpy(dtype=float)
            ym = scores_df[m].to_numpy(dtype=float)
            Xy = scores_df[y_preds].to_numpy(dtype=float)
            yy = scores_df[y].to_numpy(dtype=float)
            a_col = m_preds.index(x) + 1
            b_col = y_preds.index(m) + 1
            boot_ind = np.zeros(max(1, n_bootstrap), dtype=float)
            if n_bootstrap > 0 and n >= 20:
                for bi in range(n_bootstrap):
                    idx = rng.integers(0, n, size=n)
                    ca, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(n), Xm[idx]]), ym[idx], rcond=None)
                    cb, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(n), Xy[idx]]), yy[idx], rcond=None)
                    boot_ind[bi] = ca[a_col] * cb[b_col]
                ci_low = float(np.quantile(boot_ind, 0.025))
                ci_high = float(np.quantile(boot_ind, 0.975))
            else:
                ci_low, ci_high = indirect - 1.96 * sobel_se, indirect + 1.96 * sobel_se

            total_abs = abs(indirect) + abs(c_prime)
            vaf = abs(indirect) / total_abs if total_abs > 1e-12 else 0.0
            ind_sig = (ci_low > 0 or ci_high < 0) and sobel_p < 0.05
            dir_sig = fc["p_value"] < 0.05

            if ind_sig and not dir_sig:
                verdict = "full_mediation"
            elif ind_sig and dir_sig:
                verdict = "inconsistent_mediation" if (indirect * c_prime < 0) else "partial_mediation"
            else:
                verdict = "no_mediation"

            mediations.append(
                {
                    "source_id": x,
                    "mediator_id": m,
                    "target_id": y,
                    "source_name": c_by_id[x].name,
                    "mediator_name": c_by_id[m].name,
                    "target_name": c_by_id[y].name,
                    "a_beta": round(a, 4),
                    "b_beta": round(b, 4),
                    "direct_c_prime": round(c_prime, 4),
                    "indirect_effect": round(indirect, 4),
                    "ci_low": round(ci_low, 4),
                    "ci_high": round(ci_high, 4),
                    "sobel_p": round(sobel_p, 6),
                    "vaf": round(vaf, 3),
                    "verdict": verdict,
                }
            )

    # Declared Moderation Edges
    moderations: list[dict[str, Any]] = []
    for me in mod_edges:
        w, y = me.source_id, me.target_id
        y_parents = parents_map.get(y, [])
        x = me.moderated_edge_source_id if me.moderated_edge_source_id in scores_df.columns else (y_parents[0] if y_parents else None)
        if not x or x == w or x == y:
            continue

        controls = [p for p in y_parents if p not in {x, w, y}]
        x_arr = safe_zscore(scores_df[x].to_numpy(dtype=float))
        w_arr = safe_zscore(scores_df[w].to_numpy(dtype=float))
        xw_arr = x_arr * w_arr
        y_arr = scores_df[y].to_numpy(dtype=float)

        base_cols = [x_arr, w_arr] + [scores_df[c].to_numpy(dtype=float) for c in controls]
        base_names = [x, w] + controls
        full_cols = base_cols + [xw_arr]
        full_names = base_names + ["interaction"]

        reg_base = ols_regression(np.column_stack(base_cols), y_arr, base_names)
        reg_full = ols_regression(np.column_stack(full_cols), y_arr, full_names)

        fx = next(f for f in reg_full["features"] if f["name"] == x)
        fint = next(f for f in reg_full["features"] if f["name"] == "interaction")
        delta_r2 = max(0.0, reg_full["r2"] - reg_base["r2"])
        b_x = fx["beta"]
        b_int = fint["beta"]

        moderations.append(
            {
                "edge_id": me.id,
                "moderator_id": w,
                "focal_id": x,
                "target_id": y,
                "moderator_name": c_by_id[w].name,
                "focal_name": c_by_id[x].name,
                "target_name": c_by_id[y].name,
                "beta_focal": round(b_x, 4),
                "beta_int": round(b_int, 4),
                "p_value": round(fint["p_value"], 6),
                "delta_r2": round(delta_r2, 4),
                "simple_slopes": {
                    "low_minus_1sd": round(b_x - b_int, 4),
                    "mean_0sd": round(b_x, 4),
                    "high_plus_1sd": round(b_x + b_int, 4),
                },
                "supported": bool(fint["p_value"] < 0.05 and abs(b_int) >= 0.06),
            }
        )

    return {
        "mediations": mediations,
        "moderations": moderations,
    }


def _evaluate_cross_dataset(
    matrices: dict[str, Any],
    pooled_scores: pd.DataFrame,
    constructs: list[Construct],
    edges: list[Edge],
    path_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Engine 6: Cross-dataset replication of path coefficients and target R^2."""
    c_by_id = {c.id: c for c in constructs}
    ds_ids = matrices["dataset_ids"]
    ds_names = matrices["dataset_names"]
    struct_edges = [e for e in edges if e.relation_type in {"direct", "mediates"}]

    ds_score_frames: list[tuple[str, str, pd.DataFrame]] = []
    split_fallback = False
    if len(ds_ids) >= 2:
        for ds_id in ds_ids:
            sc_ds, _ = compute_construct_scores(matrices["per_dataset_z"][ds_id], constructs)
            ds_score_frames.append((ds_id, ds_names[ds_id], sc_ds))
    else:
        split_fallback = True
        mid = len(pooled_scores) // 2
        ds_score_frames = [
            ("split_1", "Split Half A", pooled_scores.iloc[:mid].reset_index(drop=True)),
            ("split_2", "Split Half B", pooled_scores.iloc[mid:].reset_index(drop=True)),
        ]

    parents_map: dict[str, list[str]] = {}
    for e in struct_edges:
        parents_map.setdefault(e.target_id, []).append(e.source_id)

    # Compute per-dataset OLS per target
    per_ds_path_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    dataset_r2: list[dict[str, Any]] = []

    for ds_id, ds_name, sc_ds in ds_score_frames:
        r2_entry: dict[str, Any] = {"dataset_id": ds_id, "dataset_name": ds_name, "n_rows": len(sc_ds), "targets": {}}
        for target_id, parents in parents_map.items():
            if target_id not in sc_ds.columns:
                continue
            valid_parents = list(dict.fromkeys([p for p in parents if p in sc_ds.columns]))
            if not valid_parents:
                continue
            reg = ols_regression(sc_ds[valid_parents].to_numpy(dtype=float), sc_ds[target_id].to_numpy(dtype=float), valid_parents)
            r2_entry["targets"][c_by_id[target_id].name] = round(reg["r2"], 4)
            for f in reg["features"]:
                per_ds_path_lookup[(ds_id, f["name"], target_id)] = f
        dataset_r2.append(r2_entry)

    edge_robustness: list[dict[str, Any]] = []
    for pr in path_results:
        src, dst = pr["source_id"], pr["target_id"]
        pooled_sign = 1 if pr["beta"] >= 0 else -1
        per_ds: list[dict[str, Any]] = []
        betas: list[float] = []
        sig_count = 0

        for ds_id, ds_name, _ in ds_score_frames:
            f = per_ds_path_lookup.get((ds_id, src, dst))
            if f:
                betas.append(f["beta"])
                if f["p_value"] < 0.05:
                    sig_count += 1
                per_ds.append(
                    {
                        "dataset_id": ds_id,
                        "dataset_name": ds_name,
                        "beta": round(f["beta"], 4),
                        "p_value": round(f["p_value"], 6),
                        "significant": bool(f["p_value"] < 0.05),
                    }
                )
            else:
                per_ds.append(
                    {
                        "dataset_id": ds_id,
                        "dataset_name": ds_name,
                        "beta": None,
                        "p_value": None,
                        "significant": False,
                    }
                )

        if betas:
            sign_cons = sum(1 for b in betas if (1 if b >= 0 else -1) == pooled_sign) / len(betas)
            sig_ratio = sig_count / len(betas)
            beta_std = float(np.std(betas))
            has_pos_sig = any(d["beta"] is not None and d["beta"] > 0.10 and d["significant"] for d in per_ds)
            has_neg_sig = any(d["beta"] is not None and d["beta"] < -0.10 and d["significant"] for d in per_ds)
        else:
            sign_cons = 0.0
            sig_ratio = 0.0
            beta_std = 0.0
            has_pos_sig = has_neg_sig = False

        if has_pos_sig and has_neg_sig:
            status = "sign_flip"
        elif sig_count == 0 and pr["support_status"] == "unsupported":
            status = "unsupported"
        elif sign_cons == 1.0 and sig_ratio >= 0.66:
            status = "universal"
        elif sign_cons >= 0.66 and sig_ratio >= 0.34:
            status = "mostly_consistent"
        else:
            status = "context_dependent"

        edge_robustness.append(
            {
                "edge_id": pr["edge_id"],
                "source_id": src,
                "target_id": dst,
                "source_name": pr["source_name"],
                "target_name": pr["target_name"],
                "pooled_beta": pr["beta"],
                "sign_consistency": round(sign_cons, 3),
                "significant_ratio": round(sig_ratio, 3),
                "beta_std": round(beta_std, 4),
                "status": status,
                "per_dataset": per_ds,
            }
        )

    return {
        "split_half_fallback": split_fallback,
        "datasets": [{"id": d[0], "name": d[1], "n_rows": len(d[2])} for d in ds_score_frames],
        "edge_robustness": edge_robustness,
        "dataset_r2": dataset_r2,
    }


def evaluate_framework(
    framework: FrameworkVersion,
    named_dfs: list[tuple[str, str, pd.DataFrame]],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all 6 Stage 4 evaluation engines against a conceptual framework version."""
    options = options or {}
    n_bootstrap = int(options.get("n_bootstrap", 120))
    cv_folds = int(options.get("cv_folds", 5))

    matrices = build_pooled_and_per_dataset_matrices(named_dfs)
    pooled_z: pd.DataFrame = matrices["pooled_standardized"]
    scores_df, construct_meta = compute_construct_scores(pooled_z, framework.constructs)

    measurement = _evaluate_measurement(pooled_z, framework.constructs, construct_meta)
    structural = _evaluate_structural_and_sem(
        scores_df,
        framework.constructs,
        framework.edges,
        n_bootstrap=n_bootstrap,
    )
    causal = _evaluate_causal_falsification(
        scores_df,
        framework.constructs,
        framework.edges,
        structural["paths"],
    )
    predictive = _evaluate_predictive_oracle(
        scores_df,
        framework.constructs,
        framework.edges,
        cv_folds=cv_folds,
    )
    med_mod = _evaluate_mediation_moderation(
        scores_df,
        framework.constructs,
        framework.edges,
        n_bootstrap=min(100, n_bootstrap),
    )
    cross_ds = _evaluate_cross_dataset(
        matrices,
        scores_df,
        framework.constructs,
        framework.edges,
        structural["paths"],
    )

    return sanitize_json(
        {
            "version_id": framework.version_id,
            "n_rows_total": int(len(pooled_z)),
            "n_datasets": len(named_dfs),
            "measurement": measurement,
            "structural": structural,
            "causal_falsification": causal,
            "predictive": predictive,
            "mediation_moderation": med_mod,
            "cross_dataset": cross_ds,
        }
    )
