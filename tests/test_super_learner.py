"""Comprehensive tests for Stage 4 Causal Super Learner, k-NN imputation, Repeated Nested CV, R Bridge & Model Combine/Compare."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.demo_datasets import generate_demo_scenario
from backend.engines.preprocessing import FoldPreprocessor, audit_missingness_and_sample_size, encode_response, summarize_columns_for_modeling
from backend.engines.super_learner import (
    combine_saved_models,
    compare_saved_models,
    compute_backdoor_guidance,
    export_model_csv,
    generate_tripod_methods_paragraph,
    optimize_super_learner_weights_audited,
    run_repeated_nested_super_learner,
    score_external_dataframe,
)
from backend.models import Construct, Edge, FrameworkVersion
from backend.r_runtime import find_rscript, get_r_status, run_r_package_code


class TestCausalSuperLearnerAndR(unittest.TestCase):
    def setUp(self) -> None:
        dfs = generate_demo_scenario("clinical_causal_sl")
        self.df = pd.concat([d[2] for d in dfs], ignore_index=True)

    def test_clinical_demo_knn_and_reference_switching(self) -> None:
        self.assertEqual(len(self.df), 540)
        self.assertGreater(int(self.df["baseline_severity"].isna().sum()), 5)
        self.assertGreater(int(self.df["comorbidity_level"].isna().sum()), 5)

        summaries = summarize_columns_for_modeling(self.df)
        by_col = {s["name"]: s for s in summaries}
        self.assertEqual(by_col["treatment_arm"]["suggested_type"], "qualitative")
        self.assertEqual(by_col["recovery_score"]["suggested_type"], "quantitative")
        self.assertEqual(by_col["remission_status"]["suggested_type"], "qualitative")

        train_df = self.df.iloc[:400].reset_index(drop=True)
        test_df = self.df.iloc[400:].reset_index(drop=True)

        specs_ref_std = [
            {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "standard_care"},
            {"name": "comorbidity_level", "var_type": "qualitative", "ref_level": "low"},
            {"name": "baseline_severity", "var_type": "quantitative"},
            {"name": "age_years", "var_type": "quantitative"},
            {"name": "biomarker_index", "var_type": "quantitative"},
        ]
        prep1 = FoldPreprocessor(specs_ref_std, knn_k=5, knn_weights="distance").fit(train_df)
        X_tr1, imp_tr1, meta_tr1 = prep1.transform(train_df, is_train=True)
        X_te1, imp_te1, meta_te1 = prep1.transform(test_df, is_train=False)

        self.assertTrue(np.all(np.isfinite(X_tr1)))
        self.assertTrue(np.all(np.isfinite(X_te1)))
        self.assertEqual(int(imp_te1.isna().sum().sum()), 0)
        self.assertGreater(meta_tr1["n_missing_imputed"] + meta_te1["n_missing_imputed"], 10)
        self.assertIn("treatment_arm[combined_protocol vs standard_care]", prep1.feature_names)
        self.assertNotIn("treatment_arm[standard_care vs standard_care]", prep1.feature_names)

        # Switch reference level -> combined_protocol
        specs_ref_comb = [
            {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "combined_protocol"},
            {"name": "comorbidity_level", "var_type": "qualitative", "ref_level": "high"},
            {"name": "baseline_severity", "var_type": "quantitative"},
            {"name": "age_years", "var_type": "quantitative"},
            {"name": "biomarker_index", "var_type": "quantitative"},
        ]
        prep2 = FoldPreprocessor(specs_ref_comb, knn_k=5).fit(train_df)
        self.assertIn("treatment_arm[standard_care vs combined_protocol]", prep2.feature_names)
        self.assertIn("comorbidity_level[low vs high]", prep2.feature_names)

    def test_backdoor_guidance_and_nested_cv_quantitative_and_qualitative(self) -> None:
        # Build conceptual DAG matching clinical_causal_sl
        c_treat = Construct(id="c_t", name="Treatment", kind="observed", role="exogenous", indicators=["treatment_arm"])
        c_sev = Construct(id="c_s", name="Severity", kind="observed", role="exogenous", indicators=["baseline_severity", "age_years", "biomarker_index", "comorbidity_level"])
        c_med = Construct(id="c_m", name="Adherence", kind="observed", role="mediator", indicators=["adherence_rate"])
        c_out = Construct(id="c_y", name="Recovery", kind="observed", role="outcome", indicators=["recovery_score", "remission_status"])
        fw = FrameworkVersion(
            version_id="v1",
            constructs=[c_treat, c_sev, c_med, c_out],
            edges=[
                Edge(id="e1", source_id="c_s", target_id="c_t"),
                Edge(id="e2", source_id="c_s", target_id="c_y"),
                Edge(id="e3", source_id="c_t", target_id="c_m"),
                Edge(id="e4", source_id="c_m", target_id="c_y"),
                Edge(id="e5", source_id="c_t", target_id="c_y"),
            ],
        )
        guidance = compute_backdoor_guidance(fw, "treatment_arm", "recovery_score", list(self.df.columns))
        self.assertIn("adherence_rate", guidance["mediators_warning"])
        self.assertNotIn("adherence_rate", guidance["recommended_confounders"])
        self.assertIn("baseline_severity", guidance["recommended_confounders"])

        # 1. Quantitative Response + Qualitative Treatment (2 repeats * 3 outer folds = 6 splits; 3 inner folds)
        t0 = time.perf_counter()
        res_quant = run_repeated_nested_super_learner(
            self.df,
            {
                "name": "Quant SL",
                "mode": "causal_super_learner",
                "response_var": "recovery_score",
                "response_type": "quantitative",
                "treatment_var": "treatment_arm",
                "treatment_type": "qualitative",
                "treatment_ref_level": "standard_care",
                "predictor_specs": [
                    {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "standard_care"},
                    {"name": "comorbidity_level", "var_type": "qualitative", "ref_level": "low"},
                    {"name": "baseline_severity", "var_type": "quantitative"},
                    {"name": "age_years", "var_type": "quantitative"},
                    {"name": "biomarker_index", "var_type": "quantitative"},
                ],
                "knn_k": 5,
                "n_repeats": 2,
                "n_outer_folds": 3,
                "n_inner_folds": 3,
                "learners": ["prevalence", "glm", "ridge", "lasso", "elastic_net", "gam", "random_forest", "xgboost_gbdt"],
            },
            framework=fw,
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 20.0, f"Repeated Nested CV took too long: {elapsed:.2f}s")
        self.assertEqual(res_quant["cv_config"]["total_outer_splits"], 6)
        self.assertEqual(len(res_quant["outer_fold_metrics"]), 6)

        weights = list(res_quant["super_learner_weights"].values())
        self.assertTrue(all(w >= 0.0 for w in weights))
        self.assertAlmostEqual(sum(weights), 1.0, places=3)

        # Verify combined_protocol vs standard_care positive causal ATE
        comb_contrast = next(
            c for c in res_quant["causal_results"]["contrasts"] if c["level"] == "combined_protocol"
        )
        self.assertGreater(comb_contrast["tmle_ate"], 8.0)
        self.assertLess(comb_contrast["p_value"], 0.01)

        # Verify reference-level switching flips contrast sign
        res_flipped = run_repeated_nested_super_learner(
            self.df,
            {
                "mode": "causal_super_learner",
                "response_var": "recovery_score",
                "response_type": "quantitative",
                "treatment_var": "treatment_arm",
                "treatment_type": "qualitative",
                "treatment_ref_level": "combined_protocol",
                "predictor_specs": [
                    {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "combined_protocol"},
                    {"name": "comorbidity_level", "var_type": "qualitative", "ref_level": "low"},
                    {"name": "baseline_severity", "var_type": "quantitative"},
                ],
                "n_repeats": 1,
                "n_outer_folds": 3,
                "n_inner_folds": 3,
                "learners": ["glm", "ridge"],
            },
        )
        std_vs_comb = next(c for c in res_flipped["causal_results"]["contrasts"] if c["level"] == "standard_care")
        self.assertLess(std_vs_comb["tmle_ate"], -8.0)

        # 2. Quantitative Treatment (baseline_severity -> recovery_score) DML + Dose-Response
        res_cont_t = run_repeated_nested_super_learner(
            self.df,
            {
                "mode": "causal_super_learner",
                "response_var": "recovery_score",
                "response_type": "quantitative",
                "treatment_var": "baseline_severity",
                "treatment_type": "quantitative",
                "predictor_specs": [
                    {"name": "baseline_severity", "var_type": "quantitative"},
                    {"name": "age_years", "var_type": "quantitative"},
                    {"name": "comorbidity_level", "var_type": "qualitative", "ref_level": "low"},
                ],
                "n_repeats": 1,
                "n_outer_folds": 3,
                "n_inner_folds": 3,
                "learners": ["glm", "xgboost_gbdt"],
            },
        )
        self.assertLess(res_cont_t["causal_results"]["dml_slope"], -0.3)
        self.assertEqual(len(res_cont_t["causal_results"]["dose_response_curve"]), 5)

        # 3. Qualitative Binary Response (remission_status)
        res_qual = run_repeated_nested_super_learner(
            self.df,
            {
                "mode": "causal_super_learner",
                "response_var": "remission_status",
                "response_type": "qualitative",
                "response_ref_level": "no_remission",
                "treatment_var": "treatment_arm",
                "treatment_type": "qualitative",
                "treatment_ref_level": "standard_care",
                "predictor_specs": [
                    {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "standard_care"},
                    {"name": "comorbidity_level", "var_type": "qualitative", "ref_level": "low"},
                    {"name": "baseline_severity", "var_type": "quantitative"},
                    {"name": "age_years", "var_type": "quantitative"},
                ],
                "n_repeats": 2,
                "n_outer_folds": 3,
                "n_inner_folds": 3,
                "learners": ["prevalence", "glm", "ridge", "lasso", "elastic_net", "gam", "random_forest", "xgboost_gbdt"],
            },
        )
        self.assertGreater(res_qual["summary_metrics"]["auc"], 0.68)
        self.assertLess(res_qual["summary_metrics"]["log_loss"], 0.65)
        self.assertIn("prevalence", res_qual["super_learner_weights"])
        self.assertIn("gam", res_qual["super_learner_weights"])
        # Verify GAM outperforms prevalence baseline on binary outcome
        self.assertGreater(
            res_qual["base_learner_results"]["gam"]["metrics"]["auc"],
            res_qual["base_learner_results"]["prevalence"]["metrics"]["auc"] + 0.12,
        )
        comb_rem = next(c for c in res_qual["causal_results"]["contrasts"] if c["level"] == "combined_protocol")
        self.assertGreater(comb_rem["tmle_ate"], 0.10)
        self.assertGreater(comb_rem["risk_ratio"], 1.15)

    def test_saved_models_compare_and_combine(self) -> None:
        base_cfg = {
            "mode": "causal_super_learner",
            "response_var": "recovery_score",
            "response_type": "quantitative",
            "treatment_var": "treatment_arm",
            "treatment_type": "qualitative",
            "treatment_ref_level": "standard_care",
            "predictor_specs": [
                {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "standard_care"},
                {"name": "baseline_severity", "var_type": "quantitative"},
                {"name": "age_years", "var_type": "quantitative"},
            ],
            "n_repeats": 1,
            "n_outer_folds": 3,
            "n_inner_folds": 3,
        }
        m_lin = run_repeated_nested_super_learner(self.df, {**base_cfg, "name": "Linear Family", "learners": ["glm", "lasso"]})
        m_tree = run_repeated_nested_super_learner(self.df, {**base_cfg, "name": "Tree Family", "learners": ["random_forest", "xgboost_gbdt"]})

        cmp_res = compare_saved_models([m_lin, m_tree])
        self.assertEqual(len(cmp_res["ranking"]), 2)
        self.assertEqual(len(cmp_res["pairwise_tests"]), 1)

        comb = combine_saved_models([m_lin, m_tree], method="super_learner_optimal", name="Combined Linear + Trees")
        self.assertEqual(comb["mode"], "combined_ensemble")
        self.assertEqual(len(comb["parent_model_ids"]), 2)
        self.assertIsNotNone(comb["causal_results"])
        self.assertLessEqual(
            comb["summary_metrics"]["oof_rmse"],
            max(m_lin["summary_metrics"]["oof_rmse"], m_tree["summary_metrics"]["oof_rmse"]) + 0.05,
        )

    def test_r_runtime_and_live_r_learners(self) -> None:
        r_bin = find_rscript()
        st = get_r_status(ROOT_DIR)
        if not r_bin or not st["available"]:
            self.skipTest("Rscript not installed in this environment")

        exec_res = run_r_package_code('cat("R_BRIDGE_OK\\n")', ROOT_DIR)
        self.assertTrue(exec_res["ok"], f"R script execution failed: {exec_res}")
        self.assertIn("R_BRIDGE_OK", exec_res["stdout"])

        # Run real R learners (r_glm & r_rpart) inside Repeated Nested CV!
        r_ctx = {"root_dir": str(ROOT_DIR), "rscript_path": r_bin, "custom_r_learners": {}}
        res_r = run_repeated_nested_super_learner(
            self.df.head(180),
            {
                "name": "Real R Learners SL",
                "mode": "prediction",
                "response_var": "recovery_score",
                "response_type": "quantitative",
                "predictor_specs": [
                    {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "standard_care"},
                    {"name": "baseline_severity", "var_type": "quantitative"},
                    {"name": "age_years", "var_type": "quantitative"},
                ],
                "n_repeats": 1,
                "n_outer_folds": 2,
                "n_inner_folds": 2,
                "learners": ["r_glm", "r_rpart"],
            },
            r_ctx=r_ctx,
        )
        self.assertGreater(res_r["summary_metrics"]["r2"], 0.15)
        self.assertIn("r_glm", res_r["super_learner_weights"])
        self.assertIn("r_rpart", res_r["super_learner_weights"])

        # Verify mgcv::gam is registered in Stage 4 R learners and runs on binary (0/1) outcome with binomial(link="logit")
        gam_entry = next((rl for rl in st["r_learners"] if rl["id"] == "r_mgcv_gam"), None)
        self.assertIsNotNone(gam_entry)
        self.assertEqual(gam_entry["package"], "mgcv")
        if gam_entry["installed"]:
            res_gam_bin = run_repeated_nested_super_learner(
                self.df.head(220),
                {
                    "name": "Real R mgcv::gam Binary Causal SL",
                    "mode": "causal_super_learner",
                    "response_var": "remission_status",
                    "response_type": "qualitative",
                    "response_ref_level": "no_remission",
                    "treatment_var": "treatment_arm",
                    "treatment_type": "qualitative",
                    "treatment_ref_level": "standard_care",
                    "predictor_specs": [
                        {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "standard_care"},
                        {"name": "comorbidity_level", "var_type": "qualitative", "ref_level": "low"},
                        {"name": "baseline_severity", "var_type": "quantitative"},
                        {"name": "age_years", "var_type": "quantitative"},
                    ],
                    "n_repeats": 1,
                    "n_outer_folds": 2,
                    "n_inner_folds": 2,
                    "learners": ["r_mgcv_gam", "r_glm"],
                },
                r_ctx=r_ctx,
            )
            self.assertIn("r_mgcv_gam", res_gam_bin["super_learner_weights"])
            self.assertGreater(res_gam_bin["summary_metrics"]["auc"], 0.60)
            self.assertIsNotNone(res_gam_bin["causal_results"])

    def test_v23_audit_imputers_split_calibration_dca_and_importance(self) -> None:
        specs = [
            {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "standard_care"},
            {"name": "comorbidity_level", "var_type": "qualitative", "ref_level": "low"},
            {"name": "baseline_severity", "var_type": "quantitative"},
            {"name": "age_years", "var_type": "quantitative"},
        ]
        # 1. Missingness & Riley (2018) sample-size audit
        audit = audit_missingness_and_sample_size(
            self.df,
            response_var="remission_status",
            response_type="qualitative",
            response_ref_level="no_remission",
            predictor_specs=specs,
        )
        self.assertIn("sample_audit", audit)
        self.assertIn("riley_min_n", audit["sample_audit"])
        self.assertGreater(audit["sample_audit"]["riley_min_n"], 20)
        self.assertEqual(audit["sample_audit"]["adequacy_status"], "adequate")
        self.assertEqual(len(audit["variable_audits"]), 5)

        # 2. All outcome-free imputation methods + optional binary missingness indicators
        for imp_method in ("knn_gower", "mice_chained", "rf_impute", "median_mode"):
            prep = FoldPreprocessor(specs, knn_k=5, imputation_method=imp_method, add_missing_indicators=True).fit(self.df.iloc[:300])
            X_tr, _, m_tr = prep.transform(self.df.iloc[:300], is_train=True)
            X_te, _, m_te = prep.transform(self.df.iloc[300:], is_train=False)
            self.assertFalse(np.isnan(X_tr).any(), f"NaN in train for {imp_method}")
            self.assertFalse(np.isnan(X_te).any(), f"NaN in test for {imp_method}")
            self.assertEqual(X_tr.shape[1], len(prep.feature_names))
            self.assertEqual(len(prep.feature_to_source_var), len(prep.feature_names))
            self.assertEqual(prep.imputation_method, imp_method)
            self.assertGreaterEqual(m_te["n_missing_imputed"], 0)

        # 3. Train/Test split (80/20) + Brier meta-loss + Platt recalibration + Clinical Evaluation + DCA + Grouped Importance
        res = run_repeated_nested_super_learner(
            self.df,
            {
                "name": "v2.3 80/20 Binary Causal SL",
                "mode": "causal_super_learner",
                "response_var": "remission_status",
                "response_type": "qualitative",
                "response_ref_level": "no_remission",
                "treatment_var": "treatment_arm",
                "treatment_type": "qualitative",
                "treatment_ref_level": "standard_care",
                "predictor_specs": specs,
                "test_split_pct": 20.0,
                "imputation_method": "knn_gower",
                "add_missing_indicators": True,
                "meta_loss": "brier",
                "apply_recalibration": True,
                "decision_threshold": 0.25,
                "n_repeats": 2,
                "n_outer_folds": 3,
                "n_inner_folds": 3,
                "learners": ["prevalence", "glm", "ridge", "gam", "xgboost_gbdt"],
            },
        )
        self.assertTrue(res["split_config"]["has_holdout"])
        self.assertAlmostEqual(res["split_config"]["test_pct"], 20.0, delta=1.0)
        ho = res["holdout_results"]
        self.assertIsNotNone(ho)
        self.assertGreater(ho["n_test"], 80)
        self.assertGreater(ho["metrics"]["auc"], 0.65)
        self.assertIn("scaled_brier", ho["metrics"])
        self.assertIn("auprc", ho["metrics"])
        self.assertIn("auc", ho["bootstrap_ci"])
        self.assertLessEqual(ho["bootstrap_ci"]["auc"]["ci_low"], ho["bootstrap_ci"]["auc"]["ci_high"])
        clin = ho["clinical_evaluation"]
        self.assertIsNotNone(clin)
        self.assertGreaterEqual(len(clin["calibration_bins"]), 3)
        self.assertEqual(len(clin["dca_curve"]), 10)
        self.assertTrue(any(r["is_custom"] and abs(r["threshold"] - 0.25) < 1e-6 for r in clin["threshold_table"]))
        self.assertEqual(len(res["repeat_metrics"]["per_repeat"]), 2)
        self.assertEqual(len(res["grouped_importance"]), 4)
        self.assertEqual(res["grouped_importance"][0]["source"], "holdout_test")

    def test_v30_kkt_optimizer_group_time_splits_and_bundle_scoring(self) -> None:
        # 1. Textbook Ch. 5 & 16 optimizer self-check: interior [0.5, 0.5], boundary [1, 0], duplicate columns
        p_a = np.column_stack([1 - np.array([0.1, 0.9, 0.6, 0.4]), np.array([0.1, 0.9, 0.6, 0.4])])
        p_b = np.column_stack([1 - np.array([0.6, 0.4, 0.1, 0.9]), np.array([0.6, 0.4, 0.1, 0.9])])
        y_4 = np.array([0, 1, 0, 1])
        w_int, gap_int, ok_int = optimize_super_learner_weights_audited([p_a, p_b], y_4, "qualitative", meta_loss="log_loss")
        self.assertTrue(ok_int)
        self.assertLessEqual(gap_int, 1e-6)
        np.testing.assert_allclose(w_int, [0.5, 0.5], atol=1e-4)

        w_brier, gap_brier, ok_brier = optimize_super_learner_weights_audited([p_a, p_b], y_4, "qualitative", meta_loss="brier")
        self.assertTrue(ok_brier)
        self.assertLessEqual(gap_brier, 1e-6)
        np.testing.assert_allclose(w_brier, [0.5, 0.5], atol=1e-4)

        b1 = np.column_stack([1 - np.array([0.1, 0.9]), np.array([0.1, 0.9])])
        b2 = np.column_stack([1 - np.array([0.4, 0.6]), np.array([0.4, 0.6])])
        w_bnd, gap_bnd, ok_bnd = optimize_super_learner_weights_audited([b1, b2], np.array([0, 1]), "qualitative")
        self.assertTrue(ok_bnd)
        self.assertLessEqual(gap_bnd, 1e-6)
        np.testing.assert_allclose(w_bnd, [1.0, 0.0], atol=1e-5)

        # 2. Deployment-safe median_missing_category imputer + unseen category test
        df_sub = self.df.head(240).copy()
        df_sub["cluster_id"] = np.repeat(np.arange(24), 10)
        df_sub["time_idx"] = np.arange(len(df_sub))
        specs = [
            {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "standard_care"},
            {"name": "comorbidity_level", "var_type": "qualitative", "ref_level": "low"},
            {"name": "baseline_severity", "var_type": "quantitative"},
            {"name": "age_years", "var_type": "quantitative"},
        ]

        # 3. Grouped K-Fold CV + full-dev bundle + paired bootstrap + external scoring with unseen category & missing value
        res_grp = run_repeated_nested_super_learner(
            df_sub,
            {
                "name": "v3.0 Grouped CV Binary SL",
                "mode": "prediction",
                "response_var": "remission_status",
                "response_type": "qualitative",
                "response_ref_level": "no_remission",
                "predictor_specs": specs,
                "split_strategy": "group",
                "group_col": "cluster_id",
                "test_split_pct": 25.0,
                "imputation_method": "median_missing_category",
                "n_repeats": 1,
                "n_outer_folds": 3,
                "n_inner_folds": 3,
                "learners": ["prevalence", "glm", "ridge", "random_forest"],
            },
        )
        self.assertTrue(res_grp["audit_report"]["all_kkt_audits_ok"])
        self.assertTrue(res_grp["audit_report"]["coverage_audit_ok"])
        self.assertLessEqual(res_grp["audit_report"]["max_outer_kkt_gap"], 1e-5)
        self.assertIn("final_dev_weights", res_grp)
        self.assertIn("discrete_sl_metrics", res_grp)
        self.assertTrue(res_grp["has_deployable_bundle"])
        self.assertGreater(len(res_grp["holdout_results"]["paired_bootstrap_ci"]), 0)

        # Score external DataFrame containing an unseen category and a missing numeric value
        bundle = res_grp["_serializable_bundle"]
        df_ext = self.df.iloc[240:300].copy()
        df_ext.loc[df_ext.index[0], "treatment_arm"] = "brand_new_unseen_arm"
        df_ext.loc[df_ext.index[1], "baseline_severity"] = np.nan
        scored = score_external_dataframe(bundle, df_ext)
        self.assertEqual(scored["n_rows_scored"], 60)
        self.assertTrue(scored["has_ground_truth_validation"])
        self.assertGreater(scored["external_validation"]["metrics"]["auc"], 0.60)

        # 4. Chronological Forward-Chaining Time Split with gap=2
        res_time = run_repeated_nested_super_learner(
            df_sub,
            {
                "name": "v3.0 Time Split SL",
                "mode": "prediction",
                "response_var": "recovery_score",
                "response_type": "quantitative",
                "predictor_specs": specs,
                "split_strategy": "time",
                "time_col": "time_idx",
                "time_gap": 2,
                "test_split_pct": 20.0,
                "imputation_method": "median_missing_category",
                "n_repeats": 1,
                "n_outer_folds": 3,
                "n_inner_folds": 3,
                "learners": ["prevalence", "ridge"],
            },
        )
        self.assertEqual(res_time["cv_config"]["split_strategy"], "time")
        self.assertTrue(res_time["audit_report"]["all_kkt_audits_ok"])
        self.assertIn("TRIPOD+AI", generate_tripod_methods_paragraph(res_time))
        self.assertIn("kkt_gap", export_model_csv(res_time, kind="weights"))

    def test_frontend_ids_and_live_http_stage4_api(self) -> None:
        # Static DOM ID consistency check
        html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
        app_js = (ROOT_DIR / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
        graph_js = (ROOT_DIR / "frontend" / "js" / "graph.js").read_text(encoding="utf-8")
        api_js = (ROOT_DIR / "frontend" / "js" / "api.js").read_text(encoding="utf-8")

        defined_ids = set(re.findall(r'id="([^"]+)"', html + app_js + graph_js + api_js))
        referenced_ids = set(re.findall(r'getElementById\([\'"]([^\'"]+)[\'"]\)', app_js + graph_js + api_js))
        missing = sorted(referenced_ids - defined_ids)
        self.assertEqual(missing, [], f"Missing HTML element IDs referenced in JS: {missing}")

        port = 18766
        base_url = f"http://127.0.0.1:{port}"
        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["CONCEPTLAB_DATA_DIR"] = tmpdir
            proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(ROOT_DIR),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                ready = False
                for _ in range(40):
                    try:
                        with urllib.request.urlopen(f"{base_url}/api/health", timeout=1.5) as r:
                            if r.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(0.25)
                self.assertTrue(ready)

                def _req(path: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
                    data = json.dumps(body).encode("utf-8") if body is not None else None
                    headers = {"Content-Type": "application/json"} if body is not None else {}
                    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))

                _, proj_res = _req("/api/projects", "POST", {"name": "Causal SL HTTP Test"})
                pid = proj_res["project"]["id"]

                _, demo_res = _req(f"/api/projects/{pid}/datasets/demo", "POST", {"scenario_id": "clinical_causal_sl"})
                self.assertEqual(len(demo_res["project"]["datasets"]), 2)

                _, r_st = _req(f"/api/projects/{pid}/r/status")
                self.assertIn("r_status", r_st)
                if r_st["r_status"]["available"]:
                    _, r_run = _req(f"/api/projects/{pid}/r/install", "POST", {"code": 'cat("HTTP_R_OK\\n")'})
                    self.assertTrue(r_run["ok"])
                    self.assertIn("HTTP_R_OK", r_run["stdout"])

                _, schema = _req(f"/api/projects/{pid}/modeling/schema?dataset_source=pooled")
                self.assertEqual(schema["n_rows"], 540)

                _, bd = _req(
                    f"/api/projects/{pid}/modeling/backdoor",
                    "POST",
                    {"treatment_var": "treatment_arm", "outcome_var": "recovery_score"},
                )
                self.assertIn("guidance", bd)

                _, aud = _req(
                    f"/api/projects/{pid}/modeling/audit",
                    "POST",
                    {
                        "response_var": "remission_status",
                        "response_type": "qualitative",
                        "response_ref_level": "no_remission",
                        "predictor_specs": [
                            {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "standard_care"},
                            {"name": "baseline_severity", "var_type": "quantitative"},
                            {"name": "age_years", "var_type": "quantitative"},
                        ],
                    },
                )
                self.assertIn("audit", aud)
                self.assertIn("riley_min_n", aud["audit"]["sample_audit"])

                run_payload = {
                    "name": "HTTP Model A",
                    "mode": "causal_super_learner",
                    "response_var": "recovery_score",
                    "response_type": "quantitative",
                    "treatment_var": "treatment_arm",
                    "treatment_type": "qualitative",
                    "treatment_ref_level": "standard_care",
                    "predictor_specs": [
                        {"name": "treatment_arm", "var_type": "qualitative", "ref_level": "standard_care"},
                        {"name": "baseline_severity", "var_type": "quantitative"},
                        {"name": "age_years", "var_type": "quantitative"},
                    ],
                    "test_split_pct": 20.0,
                    "imputation_method": "knn_gower",
                    "knn_k": 5,
                    "n_repeats": 1,
                    "n_outer_folds": 3,
                    "n_inner_folds": 3,
                    "learners": ["glm", "lasso"],
                }
                _, run1 = _req(f"/api/projects/{pid}/modeling/run", "POST", run_payload)
                self.assertTrue(run1["model_run"]["split_config"]["has_holdout"])
                self.assertIsNotNone(run1["model_run"]["holdout_results"])
                self.assertTrue(run1["model_run"]["has_deployable_bundle"])
                m1_id = run1["model_run"]["id"]

                # Test v3.0 export endpoints (weights CSV & TRIPOD+AI methods) + external JSON scoring
                with urllib.request.urlopen(f"{base_url}/api/projects/{pid}/models/{m1_id}/export?kind=weights", timeout=15) as r_exp:
                    self.assertEqual(r_exp.status, 200)
                    self.assertIn("kkt_gap", r_exp.read().decode("utf-8"))
                with urllib.request.urlopen(f"{base_url}/api/projects/{pid}/models/{m1_id}/export?kind=methods", timeout=15) as r_md:
                    self.assertEqual(r_md.status, 200)
                    self.assertIn("TRIPOD+AI", r_md.read().decode("utf-8"))
                _, sc_r = _req(
                    f"/api/projects/{pid}/models/{m1_id}/score",
                    "POST",
                    {
                        "rows": [
                            {"treatment_arm": "standard_care", "baseline_severity": 55.0, "age_years": 48.0},
                            {"treatment_arm": "unseen_arm", "baseline_severity": None, "age_years": 62.0},
                        ]
                    },
                )
                self.assertEqual(sc_r["scoring_result"]["n_rows_scored"], 2)
                _, run2 = _req(
                    f"/api/projects/{pid}/modeling/run",
                    "POST",
                    {**run_payload, "name": "HTTP Model B", "learners": ["random_forest", "xgboost_gbdt"]},
                )
                m1 = run1["model_run"]["id"]
                m2 = run2["model_run"]["id"]

                _, cmp_r = _req(f"/api/projects/{pid}/models/compare", "POST", {"model_ids": [m1, m2]})
                self.assertEqual(len(cmp_r["comparison"]["ranking"]), 2)

                _, comb_r = _req(
                    f"/api/projects/{pid}/models/combine",
                    "POST",
                    {"model_ids": [m1, m2], "method": "super_learner_optimal", "name": "HTTP Combined"},
                )
                m3 = comb_r["combined_model"]["id"]

                _, lst_r = _req(f"/api/projects/{pid}/models")
                self.assertEqual(len(lst_r["models"]), 3)

                _, del_r = _req(f"/api/projects/{pid}/models/{m3}", "DELETE")
                self.assertTrue(del_r["deleted"])
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    unittest.main()
