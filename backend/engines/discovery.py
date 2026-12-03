"""Stage 2 Multi-Machine Conceptual Framework Discovery Engine."""

from __future__ import annotations

import re
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from ..data_loader import build_pooled_and_per_dataset_matrices
from ..models import Construct, Edge, FrameworkVersion, new_id, sanitize_json
from .stats_utils import (
    VectorizedGBDT,
    assign_layered_positions,
    benjamini_hochberg,
    compute_construct_scores,
    distance_correlation,
    linear_cv_r2,
    ols_regression,
    partial_correlation,
    promax_rotation,
    safe_zscore,
    varimax_rotation,
)


ALL_MACHINES = [
    "factor_efa",
    "graphical_partial",
    "causal_dag",
    "nonlinear_gbdt",
    "mediation_moderation",
    "cross_dataset_consensus",
]

_TOKEN_EXPANSIONS = {
    "auto": "Autonomy",
    "work": "Workload",
    "lead": "Leadership Support",
    "burn": "Burnout",
    "prod": "Productivity",
    "course": "Course Quality",
    "eff": "Self Efficacy",
    "efficacy": "Self Efficacy",
    "engage": "Engagement",
    "retain": "Retention",
    "sat": "Satisfaction",
    "perf": "Performance",
    "mot": "Motivation",
    "stress": "Stress",
    "trust": "Trust",
}


def _prettify_name(raw: str) -> str:
    low = raw.lower().strip()
    if low in _TOKEN_EXPANSIONS:
        return _TOKEN_EXPANSIONS[low]
    parts = [p for p in re.split(r"[_\-\s]+", raw) if p]
    if not parts:
        return "Construct"
    if len(parts) == 1 and parts[0].lower() in _TOKEN_EXPANSIONS:
        return _TOKEN_EXPANSIONS[parts[0].lower()]
    return " ".join(p.capitalize() for p in parts)


def _unique_name(candidate: str, used: set[str]) -> str:
    if candidate not in used:
        used.add(candidate)
        return candidate
    idx = 2
    while f"{candidate} ({idx})" in used:
        idx += 1
    unique = f"{candidate} ({idx})"
    used.add(unique)
    return unique


def _smc_reduced_matrix(corr_mat: np.ndarray) -> np.ndarray:
    """Replace correlation matrix diagonal with Squared Multiple Correlations (SMC) for common-factor EFA."""
    p = corr_mat.shape[0]
    try:
        inv_r = np.linalg.inv(corr_mat + 1e-5 * np.eye(p))
        smc = np.clip(1.0 - 1.0 / np.maximum(1e-6, np.diag(inv_r)), 0.0, 1.0)
    except np.linalg.LinAlgError:
        smc = np.full(p, 0.5, dtype=float)
    r_smc = corr_mat.copy()
    np.fill_diagonal(r_smc, smc)
    return 0.5 * (r_smc + r_smc.T)


def _parallel_analysis_k(n_rows: int, corr_mat: np.ndarray, seed: int = 42) -> int:
    p = corr_mat.shape[0]
    if p <= 2:
        return 1
    r_smc = _smc_reduced_matrix(corr_mat)
    eigvals = np.linalg.eigvalsh(r_smc)[::-1]
    rng = np.random.default_rng(seed)
    n_sim = 15
    sim_eigs = np.zeros((n_sim, p), dtype=float)
    sample_n = max(p + 10, min(n_rows, 500))
    for i in range(n_sim):
        Z = rng.normal(0.0, 1.0, size=(sample_n, p))
        R_sim = np.corrcoef(Z, rowvar=False)
        R_sim = 0.5 * (R_sim + R_sim.T)
        np.fill_diagonal(R_sim, 1.0)
        sim_eigs[i] = np.linalg.eigvalsh(_smc_reduced_matrix(R_sim))[::-1]
    thresholds = np.maximum(0.15, np.quantile(sim_eigs, 0.95, axis=0))
    k = int(np.sum(eigvals > thresholds))
    if k == 0:
        pca_eigs = np.linalg.eigvalsh(corr_mat)[::-1]
        k = int(np.sum(pca_eigs > 1.0))
    return max(1, min(k, max(1, p // 2)))


def _cronbach_alpha(mat: np.ndarray) -> float:
    k = mat.shape[1]
    if k < 2:
        return 1.0
    item_vars = np.var(mat, axis=0, ddof=1)
    total_var = float(np.var(np.sum(mat, axis=1), ddof=1))
    if total_var < 1e-12:
        return 0.0
    alpha = (k / (k - 1.0)) * (1.0 - float(np.sum(item_vars)) / total_var)
    return float(np.clip(alpha, -1.0, 1.0))


def _run_factor_efa(df_z: pd.DataFrame) -> dict[str, Any]:
    """Machine 1: Common-Factor EFA (SMC + Parallel Analysis + Varimax + Promax oblique)."""
    cols = list(df_z.columns)
    n, p = df_z.shape
    used_names: set[str] = set()
    constructs: list[Construct] = []
    factor_summaries: list[dict[str, Any]] = []
    weak_items: list[dict[str, Any]] = []

    if p < 3 or n < 15:
        for col in cols:
            constructs.append(
                Construct(
                    id=new_id("c"),
                    name=_unique_name(_prettify_name(col), used_names),
                    kind="observed",
                    role="exogenous",
                    indicators=[col],
                    source="discovered",
                    machine_evidence={"factor_efa": "single_indicator"},
                )
            )
        return {
            "constructs": constructs,
            "factors": [],
            "weak_items": [],
            "n_factors": 0,
            "variance_explained": 0.0,
        }

    X = df_z.to_numpy(dtype=float)
    R = np.corrcoef(X, rowvar=False)
    R = np.nan_to_num(R, nan=0.0)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)

    r_smc = _smc_reduced_matrix(R)
    eigvals_smc, eigvecs_smc = np.linalg.eigh(r_smc)
    order = np.argsort(eigvals_smc)[::-1]
    eigvals_smc = eigvals_smc[order]
    eigvecs_smc = eigvecs_smc[:, order]

    pca_eigs = np.linalg.eigvalsh(R)[::-1]
    k = _parallel_analysis_k(n, R)
    raw_loadings = eigvecs_smc[:, :k] * np.sqrt(np.maximum(0.0, eigvals_smc[:k]))
    orth_loadings = varimax_rotation(raw_loadings)
    rot_loadings = promax_rotation(orth_loadings, power=4.0)

    # Ensure each factor column points positively on its dominant items
    for f_idx in range(k):
        dom = [rot_loadings[r, f_idx] for r in range(p) if abs(rot_loadings[r, f_idx]) == np.max(np.abs(rot_loadings[r]))]
        if dom and float(np.mean(dom)) < 0:
            rot_loadings[:, f_idx] *= -1.0

    # Assign variables to factors if pattern loading is strong and clean
    factor_members: dict[int, list[tuple[int, float]]] = {f_idx: [] for f_idx in range(k)}
    assigned: set[int] = set()

    for row_idx, col in enumerate(cols):
        abs_lds = np.abs(rot_loadings[row_idx])
        best_f = int(np.argmax(abs_lds))
        best_val = float(abs_lds[best_f])
        sorted_lds = np.sort(abs_lds)[::-1]
        gap = float(sorted_lds[0] - sorted_lds[1]) if len(sorted_lds) > 1 else best_val
        if best_val >= 0.45 and (gap >= 0.10 or best_val >= 0.55):
            factor_members[best_f].append((row_idx, float(rot_loadings[row_idx, best_f])))
            assigned.add(row_idx)
        else:
            weak_items.append(
                {
                    "column": col,
                    "max_loading": round(best_val, 3),
                    "best_factor": best_f + 1,
                    "reason": "low_primary_loading" if best_val < 0.48 else "cross_loading",
                }
            )

    for f_idx, members in factor_members.items():
        if len(members) < 2:
            # Release singletons back to observed constructs
            for row_idx, _ in members:
                assigned.discard(row_idx)
            continue

        ind_cols = [cols[r] for r, _ in members]
        # Name via shared prefix token if >=60% share one, else top indicator
        prefixes = [c.split("_")[0].lower() for c in ind_cols if "_" in c]
        label = ""
        if prefixes:
            top_pref = max(set(prefixes), key=prefixes.count)
            if prefixes.count(top_pref) >= max(2, int(0.6 * len(ind_cols))):
                label = _prettify_name(top_pref)
        if not label:
            best_member_idx = max(members, key=lambda pair: abs(pair[1]))[0]
            label = _prettify_name(cols[best_member_idx])

        cname = _unique_name(label, used_names)
        mat = np.column_stack([df_z[c].to_numpy(dtype=float) for c in ind_cols])
        # Align signs for alpha if any negative loading
        for j, (_, ld) in enumerate(members):
            if ld < 0:
                mat[:, j] *= -1.0
        alpha = _cronbach_alpha(mat)
        lds = [min(1.0, abs(ld)) for _, ld in members]
        ave = float(np.mean([v ** 2 for v in lds]))

        constructs.append(
            Construct(
                id=new_id("c"),
                name=cname,
                kind="latent",
                role="exogenous",
                indicators=ind_cols,
                description=f"Latent factor discovered by EFA ({len(ind_cols)} indicators, α={alpha:.2f}, AVE={ave:.2f}).",
                source="discovered",
                machine_evidence={
                    "factor_efa": {
                        "factor_index": f_idx + 1,
                        "alpha": round(alpha, 3),
                        "ave": round(ave, 3),
                        "loadings": {cols[r]: round(ld, 3) for r, ld in members},
                    }
                },
            )
        )
        factor_summaries.append(
            {
                "construct_name": cname,
                "indicators": ind_cols,
                "alpha": round(alpha, 3),
                "ave": round(ave, 3),
                "loadings": {cols[r]: round(ld, 3) for r, ld in members},
            }
        )

    # Add remaining columns as observed constructs
    for row_idx, col in enumerate(cols):
        if row_idx in assigned:
            continue
        cname = _unique_name(_prettify_name(col), used_names)
        constructs.append(
            Construct(
                id=new_id("c"),
                name=cname,
                kind="observed",
                role="exogenous",
                indicators=[col],
                description=f"Observed variable ({col}).",
                source="discovered",
                machine_evidence={"factor_efa": {"role": "observed_unassigned"}},
            )
        )

    var_exp = float(np.sum(np.maximum(0.0, pca_eigs[:k])) / max(1, p))
    return {
        "constructs": constructs,
        "factors": factor_summaries,
        "weak_items": weak_items,
        "n_factors": len(factor_summaries),
        "k_parallel": k,
        "variance_explained": round(var_exp, 3),
    }


def _run_graphical_partial(scores_df: pd.DataFrame) -> dict[str, Any]:
    """Machine 2: Ridge-regularized precision matrix & full partial correlation skeleton."""
    cols = list(scores_df.columns)
    n, m = scores_df.shape
    if m < 2 or n < m + 4:
        return {"edges": [], "confounded_pairs": [], "precision_pairs": []}

    Z = scores_df.to_numpy(dtype=float)
    corr = np.corrcoef(Z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    prec = np.linalg.inv(corr + 0.04 * np.eye(m))

    raw_pairs: list[dict[str, Any]] = []
    p_vals: list[float] = []
    confounded: list[dict[str, Any]] = []

    for i in range(m):
        for j in range(i + 1, m):
            r_marg = float(corr[i, j])
            denom = float(np.sqrt(max(1e-12, prec[i, i] * prec[j, j])))
            pcorr = float(-prec[i, j] / denom)
            p_clip = float(np.clip(pcorr, -0.99999, 0.99999))
            z_val = 0.5 * float(np.log((1.0 + p_clip) / (1.0 - p_clip)))
            se = 1.0 / np.sqrt(max(1, n - m - 1))
            p_val = float(2.0 * stats.norm.sf(abs(z_val) / se))

            raw_pairs.append(
                {
                    "u": cols[i],
                    "v": cols[j],
                    "marginal_r": round(r_marg, 4),
                    "partial_r": round(pcorr, 4),
                    "p_value": p_val,
                }
            )
            p_vals.append(p_val)
            if abs(r_marg) >= 0.22 and abs(pcorr) < 0.08:
                confounded.append(
                    {
                        "u": cols[i],
                        "v": cols[j],
                        "marginal_r": round(r_marg, 3),
                        "partial_r": round(pcorr, 3),
                    }
                )

    q_vals = benjamini_hochberg(p_vals)
    selected_edges: list[dict[str, Any]] = []
    for pair, q in zip(raw_pairs, q_vals):
        pair["q_value"] = round(q, 6)
        if q < 0.05 and abs(pair["partial_r"]) >= 0.10:
            selected_edges.append(pair)

    selected_edges.sort(key=lambda d: abs(d["partial_r"]), reverse=True)
    return {
        "edges": selected_edges,
        "confounded_pairs": confounded,
        "all_pairs_count": len(raw_pairs),
    }


def _outcome_hint_score(name: str) -> int:
    low = name.lower()
    if any(tok in low for tok in ("outcome", "productivity", "retention", "performance", "satisfaction", "output", "score")):
        return 2
    if any(tok in low for tok in ("burnout", "engagement", "mediator", "stress", "exhaustion")):
        return 1
    if any(tok in low for tok in ("autonomy", "workload", "leadership", "course", "efficacy", "study_mode", "program")):
        return -1
    return 0


def _run_causal_dag(
    scores_df: pd.DataFrame,
    constructs: list[Construct],
    alpha: float = 0.02,
) -> dict[str, Any]:
    """Machine 3: PC skeleton + v-structures + Meek rules + residual nonlinear asymmetry DAG."""
    cols = list(scores_df.columns)
    m = len(cols)
    c_by_id = {c.id: c for c in constructs}
    if m < 2:
        return {"directed_edges": [], "v_structures": [], "skeleton_edges": 0}

    adj: dict[str, set[str]] = {c: set(cols) - {c} for c in cols}
    sepset: dict[tuple[str, str], set[str]] = {}

    # Skeleton pruning up to conditioning set size 2
    from itertools import combinations

    for k_size in (0, 1, 2):
        pairs = [(cols[i], cols[j]) for i in range(m) for j in range(i + 1, m)]
        for u, v in pairs:
            if v not in adj[u]:
                continue
            neighbors = sorted((adj[u] | adj[v]) - {u, v})
            if len(neighbors) < k_size:
                continue
            removed = False
            for cond in combinations(neighbors, k_size):
                res = partial_correlation(scores_df, u, v, list(cond))
                if res["p_value"] >= alpha or abs(res["r"]) < 0.08:
                    adj[u].discard(v)
                    adj[v].discard(u)
                    sepset[(u, v)] = set(cond)
                    sepset[(v, u)] = set(cond)
                    removed = True
                    break
            if removed:
                continue

    undirected_pairs = [(cols[i], cols[j]) for i in range(m) for j in range(i + 1, m) if cols[j] in adj[cols[i]]]
    directed: set[tuple[str, str]] = set()
    undirected: set[tuple[str, str]] = {(min(u, v), max(u, v)) for u, v in undirected_pairs}
    v_structures: list[dict[str, str]] = []

    def _orient(src: str, dst: str) -> None:
        if src == dst or (dst, src) in directed:
            return
        pair = (min(src, dst), max(src, dst))
        undirected.discard(pair)
        directed.add((src, dst))

    # Step 2: V-structures A -> C <- B
    for c_node in cols:
        nbrs = sorted(adj[c_node])
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                a, b = nbrs[i], nbrs[j]
                if b in adj[a]:
                    continue
                sep = sepset.get((a, b), set())
                if c_node not in sep:
                    _orient(a, c_node)
                    _orient(b, c_node)
                    v_structures.append(
                        {
                            "a": c_by_id[a].name,
                            "collider": c_by_id[c_node].name,
                            "b": c_by_id[b].name,
                        }
                    )

    # Step 3: Meek rules R1 & R2
    changed = True
    while changed:
        changed = False
        for u, v in list(undirected):
            # R1: if w -> u and w not adj v => u -> v (and symmetric)
            for w in cols:
                if (w, u) in directed and w not in adj[v] and w != v:
                    _orient(u, v)
                    changed = True
                    break
                if (w, v) in directed and w not in adj[u] and w != u:
                    _orient(v, u)
                    changed = True
                    break
            if (min(u, v), max(u, v)) not in undirected:
                continue
            # R2: if u -> w -> v => u -> v
            for w in cols:
                if (u, w) in directed and (w, v) in directed:
                    _orient(u, v)
                    changed = True
                    break
                if (v, w) in directed and (w, u) in directed:
                    _orient(v, u)
                    changed = True
                    break

    # Step 4: Residual-predictor nonlinear independence asymmetry for remaining undirected edges
    for u, v in sorted(undirected):
        xu = scores_df[u].to_numpy(dtype=float)
        yv = scores_df[v].to_numpy(dtype=float)
        # Regress v ~ u and u ~ v
        b_uv = float(np.dot(xu, yv) / max(1e-12, np.dot(xu, xu)))
        res_v_on_u = yv - b_uv * xu
        b_vu = float(np.dot(yv, xu) / max(1e-12, np.dot(yv, yv)))
        res_u_on_v = xu - b_vu * yv

        dcor_u_res = distance_correlation(xu, res_v_on_u)
        dcor_v_res = distance_correlation(yv, res_u_on_v)
        diff = dcor_v_res - dcor_u_res  # positive => u -> v has more independent residual

        if abs(diff) >= 0.015:
            src, dst = (u, v) if diff > 0 else (v, u)
        else:
            # Near-tie: use topological hint / degree flow
            hu = _outcome_hint_score(c_by_id[u].name)
            hv = _outcome_hint_score(c_by_id[v].name)
            if hu != hv:
                src, dst = (u, v) if hu < hv else (v, u)
            else:
                src, dst = (u, v)

        directed.add((src, dst))

    # Enforce DAG acyclicity strictly, dropping weakest correlation edge in any cycle
    g = nx.DiGraph()
    for c_id in cols:
        g.add_node(c_id)
    for src, dst in directed:
        r_val = abs(float(np.corrcoef(scores_df[src], scores_df[dst])[0, 1]))
        g.add_edge(src, dst, weight=r_val)

    while not nx.is_directed_acyclic_graph(g):
        cyc = nx.find_cycle(g)
        weakest = min(cyc, key=lambda edge_uv: g[edge_uv[0]][edge_uv[1]]["weight"])
        g.remove_edge(*weakest[:2])

    edges_out: list[dict[str, Any]] = []
    for src, dst in g.edges():
        pc = partial_correlation(scores_df, src, dst, [c for c in cols if c not in {src, dst}])
        edges_out.append(
            {
                "source_id": src,
                "target_id": dst,
                "partial_r": pc["r"],
                "p_value": pc["p_value"],
            }
        )

    return {
        "directed_edges": edges_out,
        "v_structures": v_structures,
        "skeleton_edges": len(undirected_pairs),
    }


def _run_nonlinear_gbdt(scores_df: pd.DataFrame, constructs: list[Construct]) -> dict[str, Any]:
    """Machine 4: GBDT nonlinear predictive drivers & distance-correlation excess."""
    cols = list(scores_df.columns)
    c_by_id = {c.id: c for c in constructs}
    if len(cols) < 2 or len(scores_df) < 25:
        return {"target_models": [], "nonlinear_pairs": []}

    target_models: list[dict[str, Any]] = []
    nonlinear_pairs: list[dict[str, Any]] = []

    # Pairwise distance correlation excess over linear |r|
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            x = scores_df[cols[i]].to_numpy(dtype=float)
            y = scores_df[cols[j]].to_numpy(dtype=float)
            lin_r = abs(float(np.corrcoef(x, y)[0, 1]))
            dcor = distance_correlation(x, y, max_n=220)
            excess = dcor - lin_r
            if excess >= 0.065:
                nonlinear_pairs.append(
                    {
                        "u_id": cols[i],
                        "v_id": cols[j],
                        "u_name": c_by_id[cols[i]].name,
                        "v_name": c_by_id[cols[j]].name,
                        "abs_pearson_r": round(lin_r, 3),
                        "distance_corr": round(dcor, 3),
                        "nonlinear_excess": round(excess, 3),
                    }
                )

    for target in cols:
        feats = [c for c in cols if c != target]
        X = scores_df[feats].to_numpy(dtype=float)
        y = scores_df[target].to_numpy(dtype=float)
        lin_r2 = linear_cv_r2(X, y, k=3)
        gbdt = VectorizedGBDT(n_estimators=16, learning_rate=0.1, max_depth=3, min_samples_leaf=10, n_bins=10)
        gbdt_r2, imps = gbdt.cross_val_r2_and_importance(X, y, k=3, n_repeats=2)
        top_drivers = [
            {
                "source_id": feats[idx],
                "target_id": target,
                "source_name": c_by_id[feats[idx]].name,
                "importance": round(float(imps[idx]), 4),
            }
            for idx in np.argsort(imps)[::-1]
            if imps[idx] >= 0.035
        ]
        target_models.append(
            {
                "target_id": target,
                "target_name": c_by_id[target].name,
                "linear_cv_r2": round(lin_r2, 4),
                "gbdt_cv_r2": round(gbdt_r2, 4),
                "nonlinear_gain": round(gbdt_r2 - lin_r2, 4),
                "top_drivers": top_drivers,
            }
        )

    return {
        "target_models": target_models,
        "nonlinear_pairs": nonlinear_pairs,
    }


def _run_mediation_moderation(
    scores_df: pd.DataFrame,
    constructs: list[Construct],
    candidate_directed: list[tuple[str, str]],
) -> dict[str, Any]:
    """Machine 5: Scans 2-hop mediation chains and interaction moderation terms."""
    cols = list(scores_df.columns)
    c_by_id = {c.id: c for c in constructs}
    directed_set = set(candidate_directed)

    mediations: list[dict[str, Any]] = []
    for x, m in candidate_directed:
        for m2, y in candidate_directed:
            if m2 != m or x == y:
                continue
            # Path a: M ~ X
            reg_a = ols_regression(scores_df[[x]].to_numpy(dtype=float), scores_df[m].to_numpy(dtype=float), [x])
            # Path b + c': Y ~ X + M
            reg_b = ols_regression(scores_df[[x, m]].to_numpy(dtype=float), scores_df[y].to_numpy(dtype=float), [x, m])
            if not reg_a["features"] or len(reg_b["features"]) < 2:
                continue
            fa = reg_a["features"][0]
            fb = reg_b["features"][1]
            fc_prime = reg_b["features"][0]
            a, se_a = fa["beta"], max(1e-6, fa["se"])
            b, se_b = fb["beta"], max(1e-6, fb["se"])
            indirect = a * b
            sobel_se = float(np.sqrt((b ** 2) * (se_a ** 2) + (a ** 2) * (se_b ** 2)))
            z_sobel = indirect / sobel_se if sobel_se > 1e-12 else 0.0
            p_sobel = float(2.0 * stats.norm.sf(abs(z_sobel)))
            if p_sobel < 0.01 and abs(indirect) >= 0.05:
                mediations.append(
                    {
                        "source_id": x,
                        "mediator_id": m,
                        "target_id": y,
                        "source_name": c_by_id[x].name,
                        "mediator_name": c_by_id[m].name,
                        "target_name": c_by_id[y].name,
                        "indirect_effect": round(indirect, 4),
                        "direct_effect": round(fc_prime["beta"], 4),
                        "sobel_p": round(p_sobel, 6),
                    }
                )

    # Moderation scan across pairs (X, W) predicting Y
    candidate_mod_tests: list[dict[str, Any]] = []
    mod_p_vals: list[float] = []
    for y in cols:
        # Incoming drivers to Y from candidate_directed, or top correlated variables
        drivers = [u for u, v in directed_set if v == y]
        if len(drivers) < 2:
            corrs = [
                (abs(float(np.corrcoef(scores_df[c], scores_df[y])[0, 1])), c)
                for c in cols
                if c != y
            ]
            corrs.sort(reverse=True)
            drivers = [c for r, c in corrs[:4] if r >= 0.15]
        if len(drivers) < 2:
            continue
        y_arr = scores_df[y].to_numpy(dtype=float)
        for i in range(len(drivers)):
            for j in range(i + 1, len(drivers)):
                x, w = drivers[i], drivers[j]
                x_arr = safe_zscore(scores_df[x].to_numpy(dtype=float))
                w_arr = safe_zscore(scores_df[w].to_numpy(dtype=float))
                xw_arr = x_arr * w_arr
                base_reg = ols_regression(np.column_stack([x_arr, w_arr]), y_arr, [x, w])
                full_reg = ols_regression(np.column_stack([x_arr, w_arr, xw_arr]), y_arr, [x, w, "int"])
                int_feat = full_reg["features"][2]
                delta_r2 = full_reg["r2"] - base_reg["r2"]
                # Decide which is focal predictor vs moderator by stronger main effect
                b_x = abs(base_reg["features"][0]["beta"])
                b_w = abs(base_reg["features"][1]["beta"])
                focal, moderator = (x, w) if b_x >= b_w else (w, x)
                candidate_mod_tests.append(
                    {
                        "moderator_id": moderator,
                        "focal_id": focal,
                        "target_id": y,
                        "moderator_name": c_by_id[moderator].name,
                        "focal_name": c_by_id[focal].name,
                        "target_name": c_by_id[y].name,
                        "beta_int": int_feat["beta"],
                        "p_value": int_feat["p_value"],
                        "delta_r2": round(delta_r2, 4),
                    }
                )
                mod_p_vals.append(int_feat["p_value"])

    q_vals = benjamini_hochberg(mod_p_vals)
    moderations: list[dict[str, Any]] = []
    for item, q in zip(candidate_mod_tests, q_vals):
        item["q_value"] = round(q, 6)
        if q < 0.02 and abs(item["beta_int"]) >= 0.09 and item["delta_r2"] >= 0.012:
            moderations.append(item)

    moderations.sort(key=lambda d: abs(d["beta_int"]), reverse=True)
    return {
        "mediations": mediations,
        "moderations": moderations,
    }


def run_discovery(
    named_dfs: list[tuple[str, str, pd.DataFrame]],
    options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], FrameworkVersion]:
    """Run all selected discovery machines across the dataset series and synthesize v1."""
    options = options or {}
    enabled = set(options.get("machines") or ALL_MACHINES)
    if not enabled:
        enabled = set(ALL_MACHINES)

    matrices = build_pooled_and_per_dataset_matrices(named_dfs)
    pooled_z: pd.DataFrame = matrices["pooled_standardized"]
    active_cols: list[str] = matrices["active_numeric_cols"]

    if pooled_z.shape[1] < 2:
        raise ValueError("Need at least 2 shared numeric/encoded columns across datasets to discover a framework.")

    # 1. Factor / EFA Machine
    if "factor_efa" in enabled:
        efa_res = _run_factor_efa(pooled_z[active_cols])
        constructs: list[Construct] = efa_res["constructs"]
    else:
        used_names: set[str] = set()
        constructs = [
            Construct(
                id=new_id("c"),
                name=_unique_name(_prettify_name(col), used_names),
                kind="observed",
                role="exogenous",
                indicators=[col],
                source="discovered",
            )
            for col in active_cols
        ]
        efa_res = {"factors": [], "weak_items": [], "n_factors": 0, "k_parallel": 0, "variance_explained": 0.0}

    scores_df, _ = compute_construct_scores(pooled_z, constructs)
    c_by_id = {c.id: c for c in constructs}

    # 2. Graphical Partial Correlation Machine
    if "graphical_partial" in enabled:
        graph_res = _run_graphical_partial(scores_df)
    else:
        graph_res = {"edges": [], "confounded_pairs": [], "all_pairs_count": 0}

    # 3. Causal DAG Machine
    if "causal_dag" in enabled:
        causal_res = _run_causal_dag(scores_df, constructs)
    else:
        causal_res = {"directed_edges": [], "v_structures": [], "skeleton_edges": 0}

    # 4. Nonlinear GBDT Machine
    if "nonlinear_gbdt" in enabled:
        nl_res = _run_nonlinear_gbdt(scores_df, constructs)
    else:
        nl_res = {"target_models": [], "nonlinear_pairs": []}

    # Gather machine votes per unordered and directed pair
    pair_votes: dict[tuple[str, str], set[str]] = {}
    directed_votes: dict[tuple[str, str], set[str]] = {}

    for e in graph_res["edges"]:
        u, v = e["u"], e["v"]
        pair_votes.setdefault((min(u, v), max(u, v)), set()).add("graphical_partial")

    for e in causal_res["directed_edges"]:
        u, v = e["source_id"], e["target_id"]
        directed_votes.setdefault((u, v), set()).add("causal_dag")
        pair_votes.setdefault((min(u, v), max(u, v)), set()).add("causal_dag")

    for tm in nl_res["target_models"]:
        for drv in tm["top_drivers"]:
            u, v = drv["source_id"], drv["target_id"]
            pair_votes.setdefault((min(u, v), max(u, v)), set()).add("nonlinear_gbdt")
            directed_votes.setdefault((u, v), set()).add("nonlinear_gbdt")

    # Build consensus directed skeleton before mediation/moderation scan
    candidate_directed: list[tuple[str, str]] = []
    # Start with causal_dag directions, then add high-support partial pairs oriented by asymmetry/outcome hints
    seen_pairs: set[tuple[str, str]] = set()
    for e in causal_res["directed_edges"]:
        u, v = e["source_id"], e["target_id"]
        candidate_directed.append((u, v))
        seen_pairs.add((min(u, v), max(u, v)))

    for e in graph_res["edges"]:
        pair = (min(e["u"], e["v"]), max(e["u"], e["v"]))
        if pair in seen_pairs:
            continue
        u, v = e["u"], e["v"]
        if (v, u) in directed_votes and (u, v) not in directed_votes:
            src, dst = v, u
        elif (u, v) in directed_votes and (v, u) not in directed_votes:
            src, dst = u, v
        else:
            hu, hv = _outcome_hint_score(c_by_id[u].name), _outcome_hint_score(c_by_id[v].name)
            src, dst = (u, v) if hu <= hv else (v, u)
        candidate_directed.append((src, dst))
        seen_pairs.add(pair)

    # 5. Mediation & Moderation Machine
    if "mediation_moderation" in enabled:
        mm_res = _run_mediation_moderation(scores_df, constructs, candidate_directed)
        for med in mm_res["mediations"]:
            directed_votes.setdefault((med["source_id"], med["mediator_id"]), set()).add("mediation_moderation")
            directed_votes.setdefault((med["mediator_id"], med["target_id"]), set()).add("mediation_moderation")
    else:
        mm_res = {"mediations": [], "moderations": []}

    # 6. Cross-Dataset Consistency Machine
    ds_ids = matrices["dataset_ids"]
    ds_frames: list[tuple[str, pd.DataFrame]] = []
    if len(ds_ids) >= 2:
        for ds_id in ds_ids:
            sc_ds, _ = compute_construct_scores(matrices["per_dataset_z"][ds_id], constructs)
            ds_frames.append((ds_id, sc_ds))
    else:
        # Stratified 2-half split consistency when only 1 dataset is provided
        mid = len(scores_df) // 2
        ds_frames = [("split_1", scores_df.iloc[:mid].reset_index(drop=True)), ("split_2", scores_df.iloc[mid:].reset_index(drop=True))]

    # Evaluate each candidate directed edge in full regression & per-dataset
    edge_records: list[dict[str, Any]] = []
    parents_map: dict[str, list[str]] = {}
    for src, dst in candidate_directed:
        parents_map.setdefault(dst, []).append(src)

    # Compute pooled parent regression per target to check conditional beta & p
    pooled_path_stats: dict[tuple[str, str], dict[str, Any]] = {}
    for dst, srcs in parents_map.items():
        valid_srcs = [s for s in srcs if s in scores_df.columns and s != dst]
        if not valid_srcs or dst not in scores_df.columns:
            continue
        reg = ols_regression(scores_df[valid_srcs].to_numpy(dtype=float), scores_df[dst].to_numpy(dtype=float), valid_srcs)
        for feat in reg["features"]:
            pooled_path_stats[(feat["name"], dst)] = feat

    consensus_edges: list[Edge] = []
    # Sort candidates by vote count + pooled |beta| so DAG pruning prefers strongest edges
    ranked_candidates = []
    for src, dst in candidate_directed:
        stat = pooled_path_stats.get((src, dst), {"beta": 0.0, "p_value": 1.0})
        votes = set(directed_votes.get((src, dst), set())) | set(pair_votes.get((min(src, dst), max(src, dst)), set()))
        ranked_candidates.append((len(votes), abs(stat["beta"]), src, dst, stat, votes))
    ranked_candidates.sort(reverse=True)

    g_final = nx.DiGraph()
    for c in constructs:
        g_final.add_node(c.id)

    for n_votes, abs_b, src, dst, stat, votes in ranked_candidates:
        if stat["p_value"] >= 0.05 and abs_b < 0.10:
            continue
        # Check cross-dataset sign consistency
        per_ds_betas: list[float] = []
        per_ds_sig = 0
        for _, ds_sc in ds_frames:
            if src not in ds_sc.columns or dst not in ds_sc.columns:
                continue
            ds_srcs = [s for s in parents_map.get(dst, []) if s in ds_sc.columns]
            if src not in ds_srcs:
                ds_srcs.append(src)
            r_ds = ols_regression(ds_sc[ds_srcs].to_numpy(dtype=float), ds_sc[dst].to_numpy(dtype=float), ds_srcs)
            f_ds = next((f for f in r_ds["features"] if f["name"] == src), None)
            if f_ds:
                per_ds_betas.append(f_ds["beta"])
                if f_ds["p_value"] < 0.05:
                    per_ds_sig += 1

        pooled_sign = 1 if stat["beta"] >= 0 else -1
        sign_cons = (
            sum(1 for b in per_ds_betas if (1 if b >= 0 else -1) == pooled_sign) / max(1, len(per_ds_betas))
            if per_ds_betas
            else 0.0
        )
        if "cross_dataset_consensus" in enabled and sign_cons >= 0.66 and per_ds_sig >= 1:
            votes.add("cross_dataset_consensus")

        # Keep edge if >=2 machines agree or strong single-machine path with consistent sign
        if len(votes) < 2 and not (abs_b >= 0.15 and stat["p_value"] < 0.01 and sign_cons >= 0.66):
            continue

        # Check acyclicity
        g_final.add_edge(src, dst)
        if not nx.is_directed_acyclic_graph(g_final):
            g_final.remove_edge(src, dst)
            continue

        exp_sign = "positive" if stat["beta"] >= 0 else "negative"
        # Check if nonlinear excess applies
        for nl_pair in nl_res["nonlinear_pairs"]:
            if {nl_pair["u_id"], nl_pair["v_id"]} == {src, dst}:
                votes.add("nonlinear_gbdt")
                break

        confidence = float(np.clip(0.35 + 0.12 * len(votes) + 0.25 * min(1.0, abs_b) + 0.15 * sign_cons, 0.1, 0.99))
        edge_obj = Edge(
            id=new_id("e"),
            source_id=src,
            target_id=dst,
            relation_type="direct",
            expected_sign=exp_sign,
            rationale=f"Supported by {len(votes)} machine(s) (pooled β={stat['beta']:+.2f}, sign consistency {int(sign_cons * 100)}%).",
            confidence=round(confidence, 3),
            machine_votes=sorted(votes),
            source="discovered",
        )
        consensus_edges.append(edge_obj)
        edge_records.append(
            {
                "source": c_by_id[src].name,
                "target": c_by_id[dst].name,
                "beta": round(stat["beta"], 3),
                "p_value": round(stat["p_value"], 6),
                "sign_consistency": round(sign_cons, 3),
                "votes": sorted(votes),
            }
        )

    # Add discovered moderation edges
    for mod in mm_res["moderations"]:
        mod_id = mod["moderator_id"]
        focal_id = mod["focal_id"]
        tgt_id = mod["target_id"]
        # Only add moderation if focal -> target exists in consensus graph
        if not g_final.has_edge(focal_id, tgt_id):
            continue
        exp_sign = "positive" if mod["beta_int"] >= 0 else "negative"
        consensus_edges.append(
            Edge(
                id=new_id("e"),
                source_id=mod_id,
                target_id=tgt_id,
                relation_type="moderates",
                expected_sign=exp_sign,
                moderated_edge_source_id=focal_id,
                rationale=f"Interaction {c_by_id[mod_id].name} × {c_by_id[focal_id].name} → {c_by_id[tgt_id].name} (β_int={mod['beta_int']:+.2f}, ΔR²={mod['delta_r2']:.3f}).",
                confidence=round(float(np.clip(0.65 + min(0.3, abs(mod["beta_int"])), 0.5, 0.96)), 3),
                machine_votes=["mediation_moderation"],
                source="discovered",
            )
        )

    # Assign semantic construct roles from consensus graph topology
    for c in constructs:
        in_deg = g_final.in_degree(c.id)
        out_deg = g_final.out_degree(c.id)
        has_mod_out = any(e.source_id == c.id and e.relation_type == "moderates" for e in consensus_edges)
        if in_deg > 0 and out_deg > 0:
            c.role = "mediator"
        elif in_deg > 0 and out_deg == 0:
            c.role = "outcome"
        elif in_deg == 0 and out_deg == 0 and has_mod_out:
            c.role = "moderator"
        elif in_deg == 0 and out_deg > 0:
            c.role = "exogenous"
        else:
            c.role = "control"

    assign_layered_positions(constructs, consensus_edges)

    framework_v1 = FrameworkVersion(
        version_id="v1",
        parent_version_id=None,
        label="Initial Multi-Machine Framework",
        change_summary=(
            f"Discovered {len(constructs)} constructs ({sum(1 for c in constructs if c.kind == 'latent')} latent) "
            f"and {len(consensus_edges)} relationships across {len(named_dfs)} dataset(s)."
        ),
        constructs=constructs,
        edges=consensus_edges,
        notes="Generated automatically by ConceptLab multi-machine discovery. Review, edit, and add domain knowledge before Stage 4 evaluation.",
    )

    discovery_report = sanitize_json(
        {
            "machines_run": sorted(enabled),
            "n_datasets": len(named_dfs),
            "total_rows": int(len(pooled_z)),
            "active_columns": active_cols,
            "machines": {
                "factor_efa": {
                    "title": "Latent Construct & Factor Machine (EFA + Parallel Analysis)",
                    "n_factors": efa_res["n_factors"],
                    "variance_explained": efa_res["variance_explained"],
                    "factors": efa_res["factors"],
                    "weak_items": efa_res["weak_items"],
                },
                "graphical_partial": {
                    "title": "Partial-Correlation Graphical Machine",
                    "n_direct_links": len(graph_res["edges"]),
                    "top_links": [
                        {
                            "u": c_by_id[e["u"]].name if e["u"] in c_by_id else e["u"],
                            "v": c_by_id[e["v"]].name if e["v"] in c_by_id else e["v"],
                            "marginal_r": e["marginal_r"],
                            "partial_r": e["partial_r"],
                            "q_value": e["q_value"],
                        }
                        for e in graph_res["edges"][:10]
                    ],
                    "confounded_pairs": [
                        {
                            "u": c_by_id[e["u"]].name if e["u"] in c_by_id else e["u"],
                            "v": c_by_id[e["v"]].name if e["v"] in c_by_id else e["v"],
                            "marginal_r": e["marginal_r"],
                            "partial_r": e["partial_r"],
                        }
                        for e in graph_res["confounded_pairs"]
                    ],
                },
                "causal_dag": {
                    "title": "Causal Directionality Machine (PC + Non-Gaussian Residual Asymmetry)",
                    "skeleton_edges": causal_res["skeleton_edges"],
                    "directed_edges": len(causal_res["directed_edges"]),
                    "v_structures": causal_res["v_structures"],
                },
                "nonlinear_gbdt": {
                    "title": "Nonlinear & Tree-Ensemble Discovery Machine (GBDT + Distance Corr)",
                    "target_models": nl_res["target_models"],
                    "nonlinear_pairs": nl_res["nonlinear_pairs"],
                },
                "mediation_moderation": {
                    "title": "Mediation & Moderation Scanner",
                    "mediations": mm_res["mediations"],
                    "moderations": mm_res["moderations"],
                },
                "cross_dataset_consensus": {
                    "title": "Cross-Dataset Consensus Synthesizer",
                    "consensus_edges": edge_records,
                },
            },
        }
    )

    return discovery_report, framework_v1
