"""Diagnostics synthesis, Usefulness Scorecard, Guided Fix Proposals, Version Diff & Markdown Export."""

from __future__ import annotations

import copy
from typing import Any, Optional

import networkx as nx

from ..models import (
    Construct,
    Edge,
    FixProposal,
    FrameworkVersion,
    Project,
    new_id,
    sanitize_json,
)
from .stats_utils import assign_layered_positions, build_causal_nx_graph


def _compute_scores(framework: FrameworkVersion, eval_report: dict[str, Any]) -> dict[str, Any]:
    meas = eval_report.get("measurement", {})
    struct = eval_report.get("structural", {})
    causal = eval_report.get("causal_falsification", {})
    pred = eval_report.get("predictive", {})
    cross = eval_report.get("cross_dataset", {})

    # 1. Measurement Validity (0..100)
    multi = [c for c in meas.get("constructs", []) if (c.get("present_indicators") or 0) >= 2]
    htmt_flagged = sum(1 for h in meas.get("htmt_pairs", []) if h.get("flagged"))
    if multi:
        aves = [float(c["ave"]) for c in multi if c.get("ave") is not None]
        crs = [float(c["cr"]) for c in multi if c.get("cr") is not None]
        weak_cnt = sum(len(c.get("weak_indicators", [])) for c in multi)
        avg_ave = sum(aves) / len(aves) if aves else 0.5
        avg_cr = sum(crs) / len(crs) if crs else 0.7
        meas_score = (
            min(100.0, (avg_ave / 0.55) * 55.0)
            + min(45.0, (avg_cr / 0.80) * 45.0)
            - 12.0 * weak_cnt
            - 12.0 * htmt_flagged
        )
        meas_score = max(0.0, min(100.0, meas_score))
        has_meas = True
    else:
        meas_score = None
        has_meas = False

    # 2. Explanatory Power (0..100)
    endo = struct.get("endogenous", [])
    paths = struct.get("paths", [])
    if endo:
        mean_r2 = sum(float(e.get("r2", 0.0)) for e in endo) / len(endo)
        r2_pts = min(100.0, (mean_r2 / 0.55) * 100.0)
    else:
        r2_pts = 0.0
    if paths:
        status_weights = {"strong": 1.0, "moderate": 0.82, "weak": 0.45, "unsupported": 0.0}
        support_ratio = sum(status_weights.get(p.get("support_status", "unsupported"), 0.0) for p in paths) / len(paths)
        exp_score = 0.55 * r2_pts + 0.45 * (support_ratio * 100.0)
    else:
        exp_score = 0.0
    exp_score = max(0.0, min(100.0, exp_score))

    # 3. Predictive Generalization (0..100)
    pred_targets = pred.get("targets", [])
    if pred_targets:
        ratios = []
        gaps = []
        for t in pred_targets:
            best_fw = max(float(t.get("linear_cv_r2", 0.0)), float(t.get("nonlinear_parents_cv_r2", 0.0)))
            oracle = float(t.get("oracle_all_cv_r2", 0.0))
            if oracle > 0.05:
                ratios.append(max(0.0, min(1.05, best_fw / oracle)))
            else:
                ratios.append(1.0 if best_fw >= 0.0 else 0.5)
            gaps.append(float(t.get("omitted_variable_gap", 0.0)) + 0.5 * float(t.get("nonlinearity_gap", 0.0)))
        mean_ratio = sum(ratios) / len(ratios)
        mean_gap = sum(gaps) / len(gaps)
        pred_score = max(0.0, min(100.0, mean_ratio * 100.0 - mean_gap * 110.0))
    else:
        pred_score = 0.0

    # 4. Causal & Structural Fit (0..100)
    if not causal.get("is_acyclic", True):
        causal_score = 10.0
    else:
        pass_rate = float(causal.get("pass_rate", 1.0))
        sem_fit = struct.get("sem_fit", {})
        srmr = sem_fit.get("srmr")
        cfi = sem_fit.get("cfi")
        if srmr is not None and cfi is not None:
            srmr_pts = max(0.0, min(100.0, 100.0 * (1.0 - max(0.0, float(srmr) - 0.035) / 0.14)))
            cfi_pts = max(0.0, min(100.0, float(cfi) * 100.0))
            causal_score = 0.55 * (pass_rate * 100.0) + 0.25 * srmr_pts + 0.20 * cfi_pts
        else:
            causal_score = pass_rate * 100.0
    causal_score = max(0.0, min(100.0, causal_score))

    # 5. Cross-Dataset Robustness (0..100)
    edge_rob = cross.get("edge_robustness", [])
    if edge_rob:
        cons_scores = []
        flip_cnt = 0
        for er in edge_rob:
            st = er.get("status", "context_dependent")
            if st == "sign_flip":
                flip_cnt += 1
                cons_scores.append(0.15)
            elif st == "unsupported":
                cons_scores.append(0.0)
            elif st == "universal":
                cons_scores.append(1.0)
            elif st == "mostly_consistent":
                cons_scores.append(0.78)
            else:
                cons_scores.append(0.48)
        cross_score = max(0.0, min(100.0, (sum(cons_scores) / len(cons_scores)) * 100.0 - 8.0 * flip_cnt))
    else:
        cross_score = 0.0

    # 6. Parsimony & Efficiency (0..100)
    unsupported_cnt = sum(1 for p in paths if p.get("support_status") == "unsupported")
    high_vif_cnt = sum(1 for p in paths if float(p.get("vif", 1.0)) > 5.0)
    n_edges = max(1, len(paths))
    parsimony_score = 100.0 - (unsupported_cnt / n_edges) * 55.0 - 12.0 * high_vif_cnt
    if not causal.get("is_acyclic", True):
        parsimony_score -= 35.0
    parsimony_score = max(0.0, min(100.0, parsimony_score))

    weights = {
        "measurement_validity": 0.15 if has_meas else 0.0,
        "explanatory_power": 0.20,
        "predictive_generalization": 0.20,
        "causal_structural_fit": 0.20,
        "cross_dataset_robustness": 0.15,
        "parsimony_efficiency": 0.10,
    }
    total_w = sum(weights.values())
    subscores = {
        "measurement_validity": round(meas_score, 1) if meas_score is not None else None,
        "explanatory_power": round(exp_score, 1),
        "predictive_generalization": round(pred_score, 1),
        "causal_structural_fit": round(causal_score, 1),
        "cross_dataset_robustness": round(cross_score, 1),
        "parsimony_efficiency": round(parsimony_score, 1),
    }

    weighted_sum = 0.0
    for key, w in weights.items():
        if w > 0 and subscores[key] is not None:
            weighted_sum += (w / total_w) * float(subscores[key])

    overall = round(max(0.0, min(100.0, weighted_sum)), 1)
    if overall >= 82:
        grade = "Strong"
    elif overall >= 65:
        grade = "Promising — Minor Refinements Needed"
    elif overall >= 45:
        grade = "Mixed — Significant Weaknesses Found"
    else:
        grade = "Weak — Major Revision Recommended"

    return {
        "usefulness_score": overall,
        "grade": grade,
        "subscores": subscores,
    }


def synthesize_diagnostics(framework: FrameworkVersion, eval_report: dict[str, Any]) -> dict[str, Any]:
    """Synthesize Usefulness Scorecard, Strengths, Weaknesses, and executable Fix Proposals."""
    scorecard = _compute_scores(framework, eval_report)
    c_by_id = {c.id: c for c in framework.constructs}
    e_by_id = {e.id: e for e in framework.edges}

    meas = eval_report.get("measurement", {})
    struct = eval_report.get("structural", {})
    causal = eval_report.get("causal_falsification", {})
    pred = eval_report.get("predictive", {})
    med_mod = eval_report.get("mediation_moderation", {})
    cross = eval_report.get("cross_dataset", {})

    strengths: list[dict[str, Any]] = []
    weaknesses: list[dict[str, Any]] = []
    fix_proposals: list[FixProposal] = []

    # --- Strengths ---
    for mc in meas.get("constructs", []):
        if mc.get("status") == "reliable" and (mc.get("present_indicators") or 0) >= 2:
            strengths.append(
                {
                    "category": "measurement",
                    "engine": "Measurement Model",
                    "title": f"Reliable latent construct: {mc['name']}",
                    "detail": f"Internal consistency α={mc['alpha']}, CR={mc['cr']}, AVE={mc['ave']} across {mc['present_indicators']} indicators.",
                    "metric": f"CR={mc['cr']} / AVE={mc['ave']}",
                }
            )

    rob_by_edge = {r["edge_id"]: r for r in cross.get("edge_robustness", [])}
    for pr in struct.get("paths", []):
        if pr.get("support_status") == "strong":
            rob = rob_by_edge.get(pr["edge_id"], {})
            rob_note = f" ({rob['status'].replace('_', ' ')})" if rob else ""
            strengths.append(
                {
                    "category": "structural",
                    "engine": "Structural & Cross-Dataset",
                    "title": f"Confirmed path: {pr['source_name']} → {pr['target_name']}{rob_note}",
                    "detail": f"Standardized β={pr['beta']:+.2f} (95% CI [{pr['ci_low']:+.2f}, {pr['ci_high']:+.2f}], p={pr['p_value']:.4g}, f²={pr['f2']:.2f}).",
                    "metric": f"β={pr['beta']:+.2f}",
                }
            )

    for m_item in med_mod.get("mediations", []):
        if m_item.get("verdict") in {"full_mediation", "partial_mediation"}:
            strengths.append(
                {
                    "category": "mechanism",
                    "engine": "Mediation & Moderation",
                    "title": f"Verified mediation: {m_item['source_name']} → {m_item['mediator_name']} → {m_item['target_name']}",
                    "detail": f"{m_item['verdict'].replace('_', ' ').title()} with indirect effect={m_item['indirect_effect']:+.3f} (VAF={int(m_item['vaf']*100)}%).",
                    "metric": f"VAF {int(m_item['vaf']*100)}%",
                }
            )

    for mod_item in med_mod.get("moderations", []):
        if mod_item.get("supported"):
            strengths.append(
                {
                    "category": "mechanism",
                    "engine": "Mediation & Moderation",
                    "title": f"Verified moderation: {mod_item['moderator_name']} on {mod_item['focal_name']} → {mod_item['target_name']}",
                    "detail": f"Interaction β={mod_item['beta_int']:+.3f} (p={mod_item['p_value']:.4g}, ΔR²={mod_item['delta_r2']:.3f}).",
                    "metric": f"ΔR²={mod_item['delta_r2']:.3f}",
                }
            )

    sem_fit = struct.get("sem_fit", {})
    if sem_fit.get("status") == "good":
        strengths.append(
            {
                "category": "global_fit",
                "engine": "Global SEM Fit",
                "title": "Strong global covariance-structure fit",
                "detail": f"SRMR={sem_fit['srmr']} (≤0.08), CFI={sem_fit['cfi']} (≥0.90), RMSEA={sem_fit['rmsea']}.",
                "metric": f"SRMR={sem_fit['srmr']} / CFI={sem_fit['cfi']}",
            }
        )

    if causal.get("is_acyclic") and (causal.get("n_claims") or 0) > 0 and causal.get("pass_rate", 0) >= 0.85:
        strengths.append(
            {
                "category": "causal",
                "engine": "Causal d-Separation",
                "title": "High causal conditional-independence alignment",
                "detail": f"{int(causal['pass_rate'] * 100)}% of {causal['n_claims']} d-separation claims passed.",
                "metric": f"{int(causal['pass_rate'] * 100)}% pass",
            }
        )

    # --- Weaknesses & Fix Proposals ---
    # Track DAG edges to avoid proposing cycle-creating edges
    g_curr = build_causal_nx_graph(framework.constructs, framework.edges)

    # 1. Measurement weak indicators
    for mc in meas.get("constructs", []):
        n_present = mc.get("present_indicators") or 0
        for wk in mc.get("weak_indicators", []):
            weaknesses.append(
                {
                    "severity": "moderate",
                    "category": "measurement",
                    "engine": "Measurement Model",
                    "title": f"Weak indicator '{wk['indicator']}' in {mc['name']}",
                    "detail": f"Factor loading is only {wk['loading']:+.2f} (<0.45), degrading construct AVE ({mc.get('ave')}) and reliability.",
                    "metric": f"λ={wk['loading']:+.2f}",
                }
            )
            if n_present >= 3:
                fix_proposals.append(
                    FixProposal(
                        id=new_id("fix"),
                        severity="moderate",
                        category="measurement",
                        title=f"Drop weak indicator '{wk['indicator']}' from {mc['name']}",
                        explanation=f"Loading λ={wk['loading']:+.2f} is below 0.45; removing it leaves {n_present - 1} strong indicators and raises AVE/CR.",
                        expected_impact="Improves construct AVE, Cronbach's α, and measurement validity score.",
                        patch_type="drop_indicator",
                        patch_payload={"construct_id": mc["construct_id"], "indicator": wk["indicator"]},
                        selected_by_default=True,
                    )
                )

    # 2. HTMT discriminant validity overlap
    for pair in meas.get("htmt_pairs", []):
        if pair.get("flagged"):
            sev = "critical" if pair["htmt"] > 0.94 else "moderate"
            weaknesses.append(
                {
                    "severity": sev,
                    "category": "measurement",
                    "engine": "Measurement Model",
                    "title": f"Discriminant overlap: {pair['construct_a']} & {pair['construct_b']}",
                    "detail": f"HTMT={pair['htmt']:.2f} (>0.90), indicating these constructs may measure the same underlying concept.",
                    "metric": f"HTMT={pair['htmt']:.2f}",
                }
            )
            if pair["htmt"] > 0.92:
                fix_proposals.append(
                    FixProposal(
                        id=new_id("fix"),
                        severity=sev,
                        category="measurement",
                        title=f"Merge overlapping constructs {pair['construct_a']} + {pair['construct_b']}",
                        explanation=f"HTMT={pair['htmt']:.2f} indicates severe empirical redundancy between these constructs.",
                        expected_impact="Eliminates discriminant overlap and reduces structural collinearity.",
                        patch_type="merge_constructs",
                        patch_payload={
                            "keep_id": pair["construct_a_id"],
                            "merge_id": pair["construct_b_id"],
                        },
                        selected_by_default=False,
                    )
                )

    # 3. Unsupported or sign-reversed structural edges
    for pr in struct.get("paths", []):
        st = pr.get("support_status")
        if st == "unsupported":
            weaknesses.append(
                {
                    "severity": "critical" if abs(pr["beta"]) < 0.06 else "moderate",
                    "category": "structural",
                    "engine": "Structural Path & Bootstrap",
                    "title": f"Unsupported edge: {pr['source_name']} → {pr['target_name']}",
                    "detail": f"Path is statistically non-significant (β={pr['beta']:+.2f}, 95% CI [{pr['ci_low']:+.2f}, {pr['ci_high']:+.2f}], p={pr['p_value']:.3f}).",
                    "metric": f"β={pr['beta']:+.2f}, p={pr['p_value']:.3f}",
                }
            )
            fix_proposals.append(
                FixProposal(
                    id=new_id("fix"),
                    severity="critical" if abs(pr["beta"]) < 0.06 else "moderate",
                    category="structural",
                    title=f"Remove unsupported edge {pr['source_name']} → {pr['target_name']}",
                    explanation=f"Pooled standardized β={pr['beta']:+.2f} (p={pr['p_value']:.3f}) is indistinguishable from noise.",
                    expected_impact="Improves parsimony, global SEM fit, and removes spurious noise from model.",
                    patch_type="remove_edge",
                    patch_payload={"edge_id": pr["edge_id"]},
                    selected_by_default=True,
                )
            )
        elif st == "weak" and not pr.get("sign_match", True):
            weaknesses.append(
                {
                    "severity": "moderate",
                    "category": "structural",
                    "engine": "Structural Path",
                    "title": f"Sign mismatch on {pr['source_name']} → {pr['target_name']}",
                    "detail": f"Expected {pr['expected_sign']} effect, but observed β={pr['beta']:+.2f} (p={pr['p_value']:.4g}).",
                    "metric": f"β={pr['beta']:+.2f}",
                }
            )

        if float(pr.get("vif", 1.0)) > 5.0:
            weaknesses.append(
                {
                    "severity": "moderate",
                    "category": "collinearity",
                    "engine": "Structural Path",
                    "title": f"Multicollinearity on predictor {pr['source_name']} → {pr['target_name']}",
                    "detail": f"VIF={pr['vif']:.2f} (>5.0) inflates standard errors and destabilizes β estimates.",
                    "metric": f"VIF={pr['vif']:.2f}",
                }
            )

    # Unsupported moderation edges
    for mod in med_mod.get("moderations", []):
        if not mod.get("supported"):
            weaknesses.append(
                {
                    "severity": "minor",
                    "category": "mechanism",
                    "engine": "Mediation & Moderation",
                    "title": f"Unsupported moderation: {mod['moderator_name']} on {mod['focal_name']} → {mod['target_name']}",
                    "detail": f"Interaction β={mod['beta_int']:+.3f} (p={mod['p_value']:.3f}, ΔR²={mod['delta_r2']:.4f}) is not statistically significant.",
                    "metric": f"p={mod['p_value']:.3f}",
                }
            )
            fix_proposals.append(
                FixProposal(
                    id=new_id("fix"),
                    severity="minor",
                    category="mechanism",
                    title=f"Remove unsupported moderation {mod['moderator_name']} × {mod['focal_name']} → {mod['target_name']}",
                    explanation="Interaction term adds complexity without significant ΔR².",
                    expected_impact="Improves parsimony without losing explanatory power.",
                    patch_type="remove_edge",
                    patch_payload={"edge_id": mod["edge_id"]},
                    selected_by_default=mod["p_value"] >= 0.15,
                )
            )

    # 4. Violated d-separation claims -> suggest adding missing direct edge
    proposed_pairs: set[tuple[str, str]] = set()
    for vc in causal.get("violated_claims", [])[:5]:
        u, v = vc["u_id"], vc["v_id"]
        pr_abs = abs(float(vc["partial_r"]))
        sev = "critical" if (vc["p_value"] < 0.005 and pr_abs >= 0.16) else "moderate"
        weaknesses.append(
            {
                "severity": sev,
                "category": "causal_omission",
                "engine": "Causal d-Separation",
                "title": f"Missing relationship: {vc['u_name']} ⟂̸ {vc['v_name']}",
                "detail": f"d-Separation claim violated: partial r={vc['partial_r']:+.3f} (p={vc['p_value']:.4g}) even after conditioning on parents.",
                "metric": f"partial r={vc['partial_r']:+.2f}",
            }
        )
        # Pick direction that preserves DAG acyclicity (topo order in g_curr puts ancestors before descendants)
        g_test = g_curr.copy()
        g_test.add_edge(u, v)
        if nx.is_directed_acyclic_graph(g_test):
            src, dst = u, v
        else:
            src, dst = v, u
        pair_key = (min(src, dst), max(src, dst))
        if pair_key not in proposed_pairs:
            proposed_pairs.add(pair_key)
            sign = "positive" if vc["partial_r"] > 0 else "negative"
            fix_proposals.append(
                FixProposal(
                    id=new_id("fix"),
                    severity=sev,
                    category="causal_omission",
                    title=f"Add missing edge {c_by_id[src].name} → {c_by_id[dst].name}",
                    explanation=f"d-Separation is violated (partial r={vc['partial_r']:+.3f}, p={vc['p_value']:.4g}), indicating an omitted direct causal link.",
                    expected_impact="Resolves causal falsification violation and improves SRMR / explanatory R².",
                    patch_type="add_edge",
                    patch_payload={"source_id": src, "target_id": dst, "expected_sign": sign, "relation_type": "direct"},
                    selected_by_default=(vc["p_value"] < 0.01 and pr_abs >= 0.14),
                )
            )

    # 5. Predictive gaps (omitted variables & nonlinearity / missing moderation)
    for pt in pred.get("targets", []):
        omitted_gap = float(pt.get("omitted_variable_gap", 0.0))
        nl_gap = float(pt.get("nonlinearity_gap", 0.0))

        if omitted_gap > 0.045 and pt.get("top_omitted_predictors"):
            top_om = pt["top_omitted_predictors"][0]
            src, dst = top_om["construct_id"], pt["target_id"]
            weaknesses.append(
                {
                    "severity": "critical" if omitted_gap >= 0.08 else "moderate",
                    "category": "predictive_gap",
                    "engine": "Predictive Oracle (GBDT)",
                    "title": f"Omitted predictor for {pt['target_name']}: {top_om['construct_name']}",
                    "detail": f"All-feature oracle achieves CV R²={pt['oracle_all_cv_r2']:.2f} vs framework R²={max(pt['linear_cv_r2'], pt['nonlinear_parents_cv_r2']):.2f} (gap {omitted_gap:.2f}); {top_om['construct_name']} shows importance {top_om['importance']:.3f}.",
                    "metric": f"ΔCV-R²={omitted_gap:+.2f}",
                }
            )
            pair_key = (min(src, dst), max(src, dst))
            g_test = g_curr.copy()
            g_test.add_edge(src, dst)
            if pair_key not in proposed_pairs and nx.is_directed_acyclic_graph(g_test):
                proposed_pairs.add(pair_key)
                fix_proposals.append(
                    FixProposal(
                        id=new_id("fix"),
                        severity="critical" if omitted_gap >= 0.08 else "moderate",
                        category="predictive_gap",
                        title=f"Add omitted predictor {top_om['construct_name']} → {pt['target_name']}",
                        explanation=f"GBDT oracle gains +{omitted_gap:.2f} CV R² primarily from {top_om['construct_name']}.",
                        expected_impact="Closes predictive generalization gap and captures nonlinear or direct variance.",
                        patch_type="add_edge",
                        patch_payload={"source_id": src, "target_id": dst, "expected_sign": "any", "relation_type": "direct"},
                        selected_by_default=(omitted_gap >= 0.06 and top_om["importance"] >= 0.05),
                    )
                )

        if nl_gap > 0.04:
            icands = pt.get("interaction_candidates", [])
            weaknesses.append(
                {
                    "severity": "moderate",
                    "category": "nonlinearity",
                    "engine": "Predictive Oracle (GBDT)",
                    "title": f"Unmodeled nonlinearity or interaction on {pt['target_name']}",
                    "detail": f"Nonlinear GBDT on current parents reaches CV R²={pt['nonlinear_parents_cv_r2']:.2f} vs linear CV R²={pt['linear_cv_r2']:.2f} (gap {nl_gap:.2f}).",
                    "metric": f"+{nl_gap:.2f} NL gain",
                }
            )
            if icands:
                ic = icands[0]
                fix_proposals.append(
                    FixProposal(
                        id=new_id("fix"),
                        severity="moderate",
                        category="nonlinearity",
                        title=f"Add moderation: {ic['moderator_name']} × {ic['focal_name']} → {pt['target_name']}",
                        explanation=f"Interaction explains ΔR²={ic['delta_r2']:.3f} (β_int={ic['beta_int']:+.2f}, p={ic['p_value']:.4g}), accounting for linear vs nonlinear gap.",
                        expected_impact="Captures interaction effect cleanly in linear structural equations.",
                        patch_type="add_moderation",
                        patch_payload={
                            "moderator_id": ic["moderator_id"],
                            "focal_id": ic["focal_id"],
                            "target_id": pt["target_id"],
                            "expected_sign": "positive" if ic["beta_int"] > 0 else "negative",
                        },
                        selected_by_default=True,
                    )
                )
            else:
                fix_proposals.append(
                    FixProposal(
                        id=new_id("fix"),
                        severity="minor",
                        category="nonlinearity",
                        title=f"Flag nonlinear functional form on parents of {pt['target_name']}",
                        explanation=f"Nonlinear tree ensemble outperforms linear model by +{nl_gap:.2f} CV R² without a single dominant interaction.",
                        expected_impact="Annotates incoming edges as nonlinear so quadratic/spline terms are considered.",
                        patch_type="flag_nonlinear",
                        patch_payload={"target_id": pt["target_id"]},
                        selected_by_default=False,
                    )
                )

    # 6. Directionality reversals
    for df_flag in causal.get("directionality_flags", []):
        weaknesses.append(
            {
                "severity": "minor",
                "category": "directionality",
                "engine": "Causal Residual Asymmetry",
                "title": f"Potential reversed arrow: {df_flag['source_name']} → {df_flag['target_name']}",
                "detail": f"Residual independence favors {df_flag['target_name']} → {df_flag['source_name']} (asymmetry ΔdCor={df_flag['asymmetry']:.3f}).",
                "metric": f"ΔdCor={df_flag['asymmetry']:.3f}",
            }
        )
        fix_proposals.append(
            FixProposal(
                id=new_id("fix"),
                severity="minor",
                category="directionality",
                title=f"Reverse edge {df_flag['source_name']} → {df_flag['target_name']}",
                explanation="Non-Gaussian/nonlinear residual test indicates reverse orientation fits causal asymmetry better.",
                expected_impact="May improve causal directionality alignment if theoretically plausible.",
                patch_type="reverse_edge",
                patch_payload={"edge_id": df_flag["edge_id"]},
                selected_by_default=False,
            )
        )

    # 7. Cross-dataset sign flips or high heterogeneity
    for er in cross.get("edge_robustness", []):
        st = er.get("status")
        if st == "sign_flip":
            weaknesses.append(
                {
                    "severity": "critical",
                    "category": "cross_dataset",
                    "engine": "Cross-Dataset Robustness",
                    "title": f"Cross-dataset sign flip on {er['source_name']} → {er['target_name']}",
                    "detail": "Effect changes sign significantly across datasets, indicating context-specific mechanism or Simpson-like heterogeneity.",
                    "metric": f"std(β)={er['beta_std']:.2f}",
                }
            )
            fix_proposals.append(
                FixProposal(
                    id=new_id("fix"),
                    severity="moderate",
                    category="cross_dataset",
                    title=f"Annotate {er['source_name']} → {er['target_name']} as context-dependent",
                    explanation="Documents cohort-level boundary condition in edge rationale.",
                    expected_impact="Improves framework interpretability across cohorts.",
                    patch_type="annotate_context_edge",
                    patch_payload={"edge_id": er["edge_id"], "note": "Context-dependent sign flip across datasets."},
                    selected_by_default=False,
                )
            )
        elif st == "context_dependent" and er.get("beta_std", 0.0) >= 0.14:
            weaknesses.append(
                {
                    "severity": "minor",
                    "category": "cross_dataset",
                    "engine": "Cross-Dataset Robustness",
                    "title": f"Heterogeneous effect across cohorts: {er['source_name']} → {er['target_name']}",
                    "detail": f"Path strength varies across datasets (std(β)={er['beta_std']:.2f}, sig in {int(er['significant_ratio']*100)}% of cohorts).",
                    "metric": f"std(β)={er['beta_std']:.2f}",
                }
            )

    # Sort weaknesses by severity
    sev_order = {"critical": 0, "moderate": 1, "minor": 2}
    weaknesses.sort(key=lambda w: sev_order.get(w["severity"], 3))
    fix_proposals.sort(key=lambda f: (sev_order.get(f.severity, 3), not f.selected_by_default))

    return sanitize_json(
        {
            "scorecard": scorecard,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "fix_proposals": [fp.to_dict() for fp in fix_proposals],
        }
    )


def apply_fixes_to_framework(
    framework: FrameworkVersion,
    fix_proposals: list[dict[str, Any]],
    selected_fix_ids: list[str],
    new_version_id: str,
    label: str = "",
) -> tuple[FrameworkVersion, list[str]]:
    """Apply selected FixProposals to a framework copy, returning (new_version, changelog)."""
    selected_set = set(selected_fix_ids)
    chosen = [fp for fp in fix_proposals if fp.get("id") in selected_set]

    order_map = {
        "drop_indicator": 0,
        "remove_edge": 1,
        "reverse_edge": 2,
        "add_edge": 3,
        "add_moderation": 4,
        "flag_nonlinear": 5,
        "merge_constructs": 6,
        "annotate_context_edge": 7,
    }
    chosen.sort(key=lambda fp: order_map.get(fp.get("patch_type", ""), 99))

    constructs = [Construct.from_dict(c.to_dict()) for c in framework.constructs]
    edges = [Edge.from_dict(e.to_dict()) for e in framework.edges]
    changelog: list[str] = []

    def _c_map() -> dict[str, Construct]:
        return {c.id: c for c in constructs}

    def _e_map() -> dict[str, Edge]:
        return {e.id: e for e in edges}

    for fp in chosen:
        ptype = fp.get("patch_type")
        payload = fp.get("patch_payload", {})
        cm = _c_map()
        em = _e_map()

        if ptype == "drop_indicator":
            cid = payload.get("construct_id")
            ind = payload.get("indicator")
            if cid in cm and ind in cm[cid].indicators and len(cm[cid].indicators) >= 2:
                cm[cid].indicators = [x for x in cm[cid].indicators if x != ind]
                changelog.append(f"Dropped weak indicator '{ind}' from {cm[cid].name}.")

        elif ptype == "remove_edge":
            eid = payload.get("edge_id")
            if eid in em:
                e_rem = em[eid]
                src_n = cm[e_rem.source_id].name if e_rem.source_id in cm else e_rem.source_id
                dst_n = cm[e_rem.target_id].name if e_rem.target_id in cm else e_rem.target_id
                edges = [e for e in edges if e.id != eid]
                changelog.append(f"Removed unsupported edge {src_n} → {dst_n} ({e_rem.relation_type}).")

        elif ptype == "reverse_edge":
            eid = payload.get("edge_id")
            if eid in em:
                e_rev = em[eid]
                old_src, old_dst = e_rev.source_id, e_rev.target_id
                e_rev.source_id, e_rev.target_id = old_dst, old_src
                g = build_causal_nx_graph(constructs, edges)
                if nx.is_directed_acyclic_graph(g):
                    e_rev.source = "advisor"
                    e_rev.rationale = (e_rev.rationale + " [Reversed via causal asymmetry]").strip()
                    changelog.append(f"Reversed edge to {cm[e_rev.source_id].name} → {cm[e_rev.target_id].name}.")
                else:
                    e_rev.source_id, e_rev.target_id = old_src, old_dst

        elif ptype == "add_edge":
            src = payload.get("source_id")
            dst = payload.get("target_id")
            if src in cm and dst in cm and src != dst:
                exists = any(
                    e.source_id == src and e.target_id == dst and e.relation_type in {"direct", "mediates"}
                    for e in edges
                )
                if not exists:
                    new_edge = Edge(
                        id=new_id("e"),
                        source_id=src,
                        target_id=dst,
                        relation_type=payload.get("relation_type", "direct"),
                        expected_sign=payload.get("expected_sign", "any"),
                        rationale=fp.get("explanation", "Added via diagnostic remediation."),
                        confidence=0.8,
                        machine_votes=["diagnostics"],
                        source="advisor",
                    )
                    edges.append(new_edge)
                    g = build_causal_nx_graph(constructs, edges)
                    if nx.is_directed_acyclic_graph(g):
                        changelog.append(f"Added edge {cm[src].name} → {cm[dst].name}.")
                    else:
                        edges.pop()

        elif ptype == "add_moderation":
            mod_id = payload.get("moderator_id")
            focal_id = payload.get("focal_id")
            tgt_id = payload.get("target_id")
            if mod_id in cm and focal_id in cm and tgt_id in cm:
                exists = any(
                    e.relation_type == "moderates"
                    and e.source_id == mod_id
                    and e.target_id == tgt_id
                    and e.moderated_edge_source_id == focal_id
                    for e in edges
                )
                if not exists:
                    edges.append(
                        Edge(
                            id=new_id("e"),
                            source_id=mod_id,
                            target_id=tgt_id,
                            relation_type="moderates",
                            expected_sign=payload.get("expected_sign", "any"),
                            moderated_edge_source_id=focal_id,
                            rationale=fp.get("explanation", "Added interaction moderation."),
                            confidence=0.85,
                            machine_votes=["diagnostics"],
                            source="advisor",
                        )
                    )
                    changelog.append(f"Added moderation {cm[mod_id].name} × {cm[focal_id].name} → {cm[tgt_id].name}.")

        elif ptype == "flag_nonlinear":
            tgt_id = payload.get("target_id")
            changed_cnt = 0
            for e in edges:
                if e.target_id == tgt_id and e.relation_type in {"direct", "mediates"}:
                    e.expected_sign = "nonlinear"
                    changed_cnt += 1
            if changed_cnt and tgt_id in cm:
                changelog.append(f"Flagged incoming paths to {cm[tgt_id].name} as nonlinear.")

        elif ptype == "merge_constructs":
            keep_id = payload.get("keep_id")
            merge_id = payload.get("merge_id")
            if keep_id in cm and merge_id in cm and keep_id != merge_id:
                keep_c, merge_c = cm[keep_id], cm[merge_id]
                for ind in merge_c.indicators:
                    if ind not in keep_c.indicators:
                        keep_c.indicators.append(ind)
                keep_c.kind = "latent" if len(keep_c.indicators) >= 2 else keep_c.kind
                keep_c.name = f"{keep_c.name} / {merge_c.name}"
                # Redirect edges safely
                new_edges: list[Edge] = []
                for e in edges:
                    if e.source_id == merge_id:
                        e.source_id = keep_id
                    if e.target_id == merge_id:
                        e.target_id = keep_id
                    if e.moderated_edge_source_id == merge_id:
                        e.moderated_edge_source_id = keep_id
                    if e.source_id == e.target_id:
                        continue
                    dup = any(
                        ne.source_id == e.source_id and ne.target_id == e.target_id and ne.relation_type == e.relation_type
                        for ne in new_edges
                    )
                    if not dup:
                        new_edges.append(e)
                        g = build_causal_nx_graph(constructs, new_edges)
                        if not nx.is_directed_acyclic_graph(g):
                            new_edges.pop()
                edges = new_edges
                constructs = [c for c in constructs if c.id != merge_id]
                changelog.append(f"Merged overlapping constructs into '{keep_c.name}'.")

        elif ptype == "annotate_context_edge":
            eid = payload.get("edge_id")
            note = payload.get("note", "Context-dependent across datasets.")
            if eid in em:
                e_ann = em[eid]
                if note not in e_ann.rationale:
                    e_ann.rationale = (e_ann.rationale + f" [{note}]").strip()
                changelog.append(f"Annotated {cm[e_ann.source_id].name} → {cm[e_ann.target_id].name} as context-dependent.")

    # Refresh roles & clean layered positions
    g_final = build_causal_nx_graph(constructs, edges)
    for c in constructs:
        in_d = g_final.in_degree(c.id) if c.id in g_final else 0
        out_d = g_final.out_degree(c.id) if c.id in g_final else 0
        has_mod = any(e.source_id == c.id and e.relation_type == "moderates" for e in edges)
        if in_d > 0 and out_d > 0:
            c.role = "mediator"
        elif in_d > 0 and out_d == 0:
            c.role = "outcome"
        elif in_d == 0 and out_d == 0 and has_mod:
            c.role = "moderator"
        elif in_d == 0 and out_d > 0:
            c.role = "exogenous"
        else:
            c.role = "control"

    assign_layered_positions(constructs, edges)

    summary = "; ".join(changelog) if changelog else "No structural changes applied."
    new_fw = FrameworkVersion(
        version_id=new_version_id,
        parent_version_id=framework.version_id,
        label=label or f"Refined from {framework.version_id}",
        change_summary=summary,
        constructs=constructs,
        edges=edges,
        notes=framework.notes,
    )
    return new_fw, changelog


def compare_versions(
    v1: FrameworkVersion,
    v2: FrameworkVersion,
    eval1: Optional[dict[str, Any]],
    eval2: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Compare structural differences and evaluation metrics between two framework versions."""
    c1 = {c.id: c for c in v1.constructs}
    c2 = {c.id: c for c in v2.constructs}

    added_constructs = [c2[cid].name for cid in c2 if cid not in c1]
    removed_constructs = [c1[cid].name for cid in c1 if cid not in c2]
    modified_constructs = []
    for cid in c1:
        if cid in c2:
            if set(c1[cid].indicators) != set(c2[cid].indicators) or c1[cid].name != c2[cid].name:
                modified_constructs.append(
                    {
                        "name": c2[cid].name,
                        "old_indicators": c1[cid].indicators,
                        "new_indicators": c2[cid].indicators,
                    }
                )

    def _edge_sig(e: Edge, cmap: dict[str, Construct]) -> str:
        s = cmap[e.source_id].name if e.source_id in cmap else e.source_id
        t = cmap[e.target_id].name if e.target_id in cmap else e.target_id
        if e.relation_type == "moderates" and e.moderated_edge_source_id in cmap:
            f = cmap[e.moderated_edge_source_id].name
            return f"{s} × {f} → {t} (moderates)"
        return f"{s} → {t} ({e.relation_type})"

    e1_sigs = {_edge_sig(e, c1) for e in v1.edges}
    e2_sigs = {_edge_sig(e, c2) for e in v2.edges}

    metric_diff: dict[str, Any] = {}
    if eval1 and eval2:
        sc1 = eval1.get("diagnostics", {}).get("scorecard", {})
        sc2 = eval2.get("diagnostics", {}).get("scorecard", {})
        u1 = sc1.get("usefulness_score")
        u2 = sc2.get("usefulness_score")
        metric_diff["usefulness_v1"] = u1
        metric_diff["usefulness_v2"] = u2
        metric_diff["usefulness_delta"] = round(u2 - u1, 2) if (u1 is not None and u2 is not None) else None

        sub_deltas = {}
        for k, val2 in (sc2.get("subscores") or {}).items():
            val1 = (sc1.get("subscores") or {}).get(k)
            if val1 is not None and val2 is not None:
                sub_deltas[k] = round(float(val2) - float(val1), 1)
        metric_diff["subscore_deltas"] = sub_deltas

        srmr1 = eval1.get("structural", {}).get("sem_fit", {}).get("srmr")
        srmr2 = eval2.get("structural", {}).get("sem_fit", {}).get("srmr")
        if srmr1 is not None and srmr2 is not None:
            metric_diff["srmr_delta"] = round(float(srmr2) - float(srmr1), 4)

        pr1 = eval1.get("causal_falsification", {}).get("pass_rate")
        pr2 = eval2.get("causal_falsification", {}).get("pass_rate")
        if pr1 is not None and pr2 is not None:
            metric_diff["dsep_pass_rate_delta"] = round(float(pr2) - float(pr1), 4)

        w1 = len(eval1.get("diagnostics", {}).get("weaknesses", []))
        w2 = len(eval2.get("diagnostics", {}).get("weaknesses", []))
        metric_diff["weakness_count_delta"] = w2 - w1

    return sanitize_json(
        {
            "v1_id": v1.version_id,
            "v2_id": v2.version_id,
            "added_constructs": added_constructs,
            "removed_constructs": removed_constructs,
            "modified_constructs": modified_constructs,
            "added_edges": sorted(e2_sigs - e1_sigs),
            "removed_edges": sorted(e1_sigs - e2_sigs),
            "metrics": metric_diff,
        }
    )


def render_markdown_report(
    project: Project,
    version: FrameworkVersion,
    evaluation: Optional[dict[str, Any]],
) -> str:
    """Render a comprehensive Markdown scientific evaluation report for a framework version."""
    c_by_id = {c.id: c for c in version.constructs}
    lines: list[str] = [
        f"# ConceptLab Report — {project.name} ({version.version_id}: {version.label})",
        "",
        f"- **Generated:** {version.created_at}",
        f"- **Datasets ({len(project.datasets)}):** " + ", ".join(f"{d.name} (n={d.n_rows})" for d in project.datasets),
        f"- **Framework Size:** {len(version.constructs)} constructs, {len(version.edges)} relationships",
        f"- **Change Summary:** {version.change_summary or 'N/A'}",
        "",
        "## 1. Conceptual Framework Specification",
        "",
        "### Constructs",
        "| Construct | Kind | Role | Indicators |",
        "|---|---|---|---|",
    ]
    for c in version.constructs:
        lines.append(f"| {c.name} | {c.kind} | {c.role} | {', '.join(c.indicators)} |")

    lines.extend(["", "### Relationships", "| Source | Target | Type | Expected Sign | Rationale |", "|---|---|---|---|---|"])
    for e in version.edges:
        s = c_by_id[e.source_id].name if e.source_id in c_by_id else e.source_id
        t = c_by_id[e.target_id].name if e.target_id in c_by_id else e.target_id
        rel = e.relation_type
        if rel == "moderates" and e.moderated_edge_source_id in c_by_id:
            rel = f"moderates ({c_by_id[e.moderated_edge_source_id].name} → {t})"
        lines.append(f"| {s} | {t} | {rel} | {e.expected_sign} | {e.rationale} |")

    if not evaluation:
        lines.extend(["", "_Stage 4 evaluation has not been run on this version yet._"])
        return "\n".join(lines)

    diag = evaluation.get("diagnostics", {})
    sc = diag.get("scorecard", {})
    lines.extend(
        [
            "",
            f"## 2. Usefulness Scorecard: {sc.get('usefulness_score', 'N/A')} / 100 ({sc.get('grade', '')})",
            "",
            "| Dimension | Score |",
            "|---|---|",
        ]
    )
    for k, val in (sc.get("subscores") or {}).items():
        lines.append(f"| {k.replace('_', ' ').title()} | {val if val is not None else 'N/A'} |")

    lines.extend(["", "## 3. Strengths"])
    for st in diag.get("strengths", []):
        lines.append(f"- **[{st['engine']}] {st['title']}** ({st['metric']}): {st['detail']}")
    if not diag.get("strengths"):
        lines.append("- None highlighted yet.")

    lines.extend(["", "## 4. Weaknesses"])
    for wk in diag.get("weaknesses", []):
        lines.append(f"- **[{wk['severity'].upper()} / {wk['engine']}] {wk['title']}** ({wk['metric']}): {wk['detail']}")
    if not diag.get("weaknesses"):
        lines.append("- No major weaknesses detected.")

    sem_fit = evaluation.get("structural", {}).get("sem_fit", {})
    lines.extend(
        [
            "",
            "## 5. Structural Path & Global SEM Fit",
            f"- **Global Fit:** SRMR={sem_fit.get('srmr')}, CFI={sem_fit.get('cfi')}, RMSEA={sem_fit.get('rmsea')}, AIC={sem_fit.get('aic')}, BIC={sem_fit.get('bic')}",
            "",
            "| Path | β | 95% CI | p-value | f² | VIF | Status |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for p in evaluation.get("structural", {}).get("paths", []):
        lines.append(
            f"| {p['source_name']} → {p['target_name']} | {p['beta']:+.3f} | [{p['ci_low']:+.2f}, {p['ci_high']:+.2f}] | {p['p_value']:.4g} | {p['f2']:.3f} | {p['vif']:.2f} | {p['support_status']} |"
        )

    lines.extend(["", "## 6. Recommended Fixes"])
    for fp in diag.get("fix_proposals", []):
        mark = "x" if fp.get("selected_by_default") else " "
        lines.append(f"- [{mark}] **[{fp['severity'].upper()}] {fp['title']}** — {fp['explanation']} _(Impact: {fp['expected_impact']})_")

    return "\n".join(lines)
