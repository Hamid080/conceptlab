"""Leakage-free fold preprocessors (Gower k-NN, MICE, RF, Median/Mode), reference coding & missingness/sample-size audit."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

from ..models import sanitize_json


def summarize_columns_for_modeling(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Summarize each DataFrame column for Stage 4 quantitative/qualitative & reference-level config."""
    summaries: list[dict[str, Any]] = []
    n_rows = max(1, len(df))

    for col in df.columns:
        s = df[col]
        missing_count = int(s.isna().sum())
        missing_pct = round(100.0 * missing_count / n_rows, 2)
        non_null = s.dropna()
        n_unique = int(non_null.nunique())

        is_bool = pd.api.types.is_bool_dtype(s)
        is_num = pd.api.types.is_numeric_dtype(s) and not is_bool
        if not is_num and not is_bool and len(non_null) > 0:
            parsed = pd.to_numeric(non_null, errors="coerce")
            if parsed.notna().mean() >= 0.92:
                is_num = True

        suggested_type = "quantitative" if is_num else "qualitative"

        levels: list[str] = []
        if suggested_type == "qualitative" or n_unique <= 15:
            str_vals = [str(v).strip() for v in non_null.tolist() if str(v).strip() != ""]
            levels = sorted(set(str_vals))[:30]

        default_ref = levels[0] if levels else None
        summaries.append(
            {
                "name": str(col),
                "suggested_type": suggested_type,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "n_unique": n_unique,
                "levels": levels,
                "default_ref_level": default_ref,
            }
        )
    return summaries


def encode_response(
    series: pd.Series,
    response_type: str,
    ref_level: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Filter valid rows and encode quantitative or qualitative response with ref_level at index 0."""
    if response_type == "quantitative":
        num = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        valid_mask = np.isfinite(num)
        return valid_mask, num[valid_mask], []

    raw_str = series.map(lambda v: "" if pd.isna(v) else str(v).strip())
    valid_mask = (raw_str != "").to_numpy(dtype=bool)
    vals = raw_str[valid_mask].to_numpy(dtype=object)
    uniq = sorted({str(v) for v in vals})
    if len(uniq) < 2:
        raise ValueError("Qualitative response variable must have at least 2 distinct non-missing levels.")
    if ref_level and ref_level in uniq:
        classes = [ref_level] + [u for u in uniq if u != ref_level]
    else:
        classes = uniq
    idx_map = {lvl: i for i, lvl in enumerate(classes)}
    y_int = np.array([idx_map[str(v)] for v in vals], dtype=int)
    return valid_mask, y_int, classes


def audit_missingness_and_sample_size(
    df: pd.DataFrame,
    response_var: str,
    response_type: str,
    response_ref_level: Optional[str],
    predictor_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run TRIPOD+AI / Riley (2018) sample-size adequacy & Weberpals (2024) missingness mechanism audit."""
    n_total = len(df)
    n_duplicates = int(df.duplicated().sum()) if n_total > 0 else 0
    pred_cols = [s["name"] for s in predictor_specs if s["name"] in df.columns]
    cols_all = list(dict.fromkeys(([response_var] if response_var in df.columns else []) + pred_cols))

    complete_rows = int(df[cols_all].dropna().shape[0]) if cols_all else n_total
    complete_case_pct = round(100.0 * complete_rows / max(1, n_total), 2)

    # Effective parameter count & sparse category check
    p_eff = 0
    sparse_categories: list[dict[str, Any]] = []
    for spec in predictor_specs:
        col = spec["name"]
        if col not in df.columns:
            continue
        if spec.get("var_type", "quantitative") == "quantitative":
            p_eff += 1
        else:
            vc = df[col].dropna().astype(str).str.strip().value_counts()
            p_eff += max(1, len(vc) - 1)
            for lvl, cnt in vc.items():
                if int(cnt) < 10:
                    sparse_categories.append({"column": col, "level": str(lvl), "count": int(cnt)})

    # Sample-size / Riley (2018) planning check
    sample_audit: dict[str, Any] = {
        "n_total": n_total,
        "n_valid_outcome": n_total,
        "n_duplicates": n_duplicates,
        "complete_cases": complete_rows,
        "complete_case_pct": complete_case_pct,
        "n_predictors": len(pred_cols),
        "effective_parameters": p_eff,
        "sparse_categories": sparse_categories[:20],
    }

    y_valid_mask = np.ones(n_total, dtype=bool)
    y_num_for_miss = None
    if response_var in df.columns:
        try:
            y_valid_mask, y_enc, classes = encode_response(df[response_var], response_type, response_ref_level)
            n_val = int(np.sum(y_valid_mask))
            sample_audit["n_valid_outcome"] = n_val
            if response_type == "qualitative":
                n_events = int(np.sum(y_enc == 1)) if len(classes) == 2 else int(np.min(np.bincount(y_enc)))
                n_non_events = n_val - n_events
                prev = n_events / max(1, n_val)
                min_grp = min(n_events, n_non_events)
                epp = round(min_grp / max(1, p_eff), 2)

                # Riley (2018) Criteria 1 (global shrinkage >= 0.90) & 2 (prevalence margin <= 0.05)
                # Conservative anticipated Cox-Snell R2 = 15% of max_R2_CS
                ln_l0 = n_events * np.log(max(1e-6, prev)) + n_non_events * np.log(max(1e-6, 1.0 - prev))
                max_r2_cs = 1.0 - float(np.exp(2.0 * ln_l0 / max(1, n_val)))
                r2_cs_plan = max(0.05, 0.15 * max_r2_cs)
                s_target = 0.90
                n_req_shrink = int(np.ceil(p_eff / ((s_target - 1.0) * np.log(1.0 - r2_cs_plan / s_target)))) if r2_cs_plan < s_target else p_eff * 10
                n_req_prev = int(np.ceil(((1.96 / 0.05) ** 2) * prev * (1.0 - prev)))
                n_req = max(n_req_shrink, n_req_prev)

                adequacy = "adequate" if n_val >= n_req else ("borderline" if n_val >= int(0.70 * n_req) else "underpowered")
                sample_audit.update(
                    {
                        "events": n_events,
                        "non_events": n_non_events,
                        "prevalence": round(prev, 4),
                        "epp": epp,
                        "riley_min_n": n_req,
                        "riley_min_n_shrinkage": n_req_shrink,
                        "riley_min_n_prevalence": n_req_prev,
                        "adequacy_status": adequacy,
                        "note": (
                            f"Preserving natural prevalence ({prev*100:.1f}%) without artificial balancing. "
                            f"Riley (2018) shrinkage>=0.90 planning estimate requires ~{n_req} participants ({p_eff} parameters, EPP={epp})."
                        ),
                    }
                )
                y_full = np.full(n_total, np.nan)
                y_full[y_valid_mask] = (y_enc == 1).astype(float) if len(classes) == 2 else y_enc.astype(float)
                y_num_for_miss = y_full
            else:
                n_req = max(30, p_eff * 15)
                adequacy = "adequate" if n_val >= n_req else ("borderline" if n_val >= int(0.70 * n_req) else "underpowered")
                sample_audit.update(
                    {
                        "epp": round(n_val / max(1, p_eff), 2),
                        "riley_min_n": n_req,
                        "adequacy_status": adequacy,
                        "note": f"Quantitative outcome with {n_val} valid observations and {p_eff} effective predictor parameters.",
                    }
                )
                y_full = np.full(n_total, np.nan)
                y_full[y_valid_mask] = y_enc.astype(float)
                y_num_for_miss = y_full
        except Exception:
            pass

    # Empirical Missingness Mechanism Audit (Weberpals et al., 2024)
    # Build numeric auxiliary matrix of all predictors for ASMD & missingness predictability
    aux_cols: dict[str, np.ndarray] = {}
    for spec in predictor_specs:
        col = spec["name"]
        if col not in df.columns:
            continue
        if spec.get("var_type", "quantitative") == "quantitative":
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            aux_cols[col] = arr
        else:
            codes = pd.Categorical(df[col]).codes.astype(float)
            codes[codes < 0] = np.nan
            aux_cols[col] = codes

    variable_audits: list[dict[str, Any]] = []
    for col in cols_all:
        miss_ind = df[col].isna().to_numpy(dtype=int)
        n_miss = int(np.sum(miss_ind))
        miss_pct = round(100.0 * n_miss / max(1, n_total), 2)

        asmd = None
        miss_auc = None
        outcome_p = None
        signal = "complete"

        if n_miss >= 5 and (n_total - n_miss) >= 5:
            # 1. Averaged Standardized Mean Difference (ASMD) across other covariates
            smds: list[float] = []
            X_cov_list: list[np.ndarray] = []
            for other, arr in aux_cols.items():
                if other == col:
                    continue
                obs_m = arr[(miss_ind == 1) & np.isfinite(arr)]
                obs_o = arr[(miss_ind == 0) & np.isfinite(arr)]
                if len(obs_m) >= 3 and len(obs_o) >= 3:
                    p_sd = float(np.sqrt(0.5 * (np.var(obs_m, ddof=1) + np.var(obs_o, ddof=1))))
                    if p_sd > 1e-9:
                        smds.append(abs(float(np.mean(obs_m) - np.mean(obs_o))) / p_sd)
                med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 0.0
                filled = np.where(np.isfinite(arr), arr, med)
                sd = float(np.std(filled))
                if sd > 1e-9:
                    X_cov_list.append(((filled - float(np.mean(filled))) / sd).reshape(-1, 1))

            if smds:
                asmd = round(float(np.mean(smds)), 3)

            # 2. Cross-validated predictability of missingness indicator from observed covariates (AUC)
            if X_cov_list and n_miss >= 8:
                from .learners import LinearLogisticCore

                X_cov = np.hstack(X_cov_list)
                rng = np.random.default_rng(42)
                perm = rng.permutation(n_total)
                folds = np.array_split(perm, 3)
                oof_p = np.zeros(n_total, dtype=float)
                for fi in range(3):
                    va = folds[fi]
                    tr = np.concatenate([folds[j] for j in range(3) if j != fi])
                    if len(np.unique(miss_ind[tr])) < 2:
                        oof_p[va] = float(np.mean(miss_ind[tr]))
                    else:
                        clf = LinearLogisticCore("qualitative", n_classes=2, lam=2.0).fit(X_cov[tr], miss_ind[tr])
                        oof_p[va] = clf.predict(X_cov[va])[:, 1]
                # Mann-Whitney AUC
                pos = oof_p[miss_ind == 1]
                neg = oof_p[miss_ind == 0]
                if len(pos) > 0 and len(neg) > 0:
                    ranks = stats.rankdata(np.concatenate([pos, neg]))
                    auc_v = (float(np.sum(ranks[: len(pos)])) - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))
                    miss_auc = round(float(np.clip(auc_v, 0.0, 1.0)), 3)

            # 3. Association between missingness indicator and outcome
            if y_num_for_miss is not None and col != response_var:
                ym1 = y_num_for_miss[(miss_ind == 1) & np.isfinite(y_num_for_miss)]
                ym0 = y_num_for_miss[(miss_ind == 0) & np.isfinite(y_num_for_miss)]
                if len(ym1) >= 3 and len(ym0) >= 3:
                    try:
                        _, p_val = stats.ttest_ind(ym1, ym0, equal_var=False)
                        outcome_p = round(float(p_val), 5)
                    except Exception:
                        outcome_p = None

            if (asmd is not None and asmd >= 0.15) or (miss_auc is not None and miss_auc >= 0.58):
                signal = "covariate_dependent_MAR_signal"
            elif outcome_p is not None and outcome_p < 0.05:
                signal = "outcome_associated_check_MNAR"
            else:
                signal = "weak_MCAR_consistent"
        elif n_miss > 0:
            signal = "very_low_missingness"

        variable_audits.append(
            {
                "variable": col,
                "missing_count": n_miss,
                "missing_pct": miss_pct,
                "asmd": asmd,
                "missingness_auc": miss_auc,
                "outcome_assoc_p": outcome_p,
                "empirical_signal": signal,
            }
        )

    return sanitize_json(
        {
            "sample_audit": sample_audit,
            "variable_audits": variable_audits,
            "methodological_note": (
                "Observed data cannot definitively prove MAR vs MNAR (Heymans & Twisk, 2022; Lee et al., 2023). "
                "Use ASMD, missingness-model AUC, and missingness-outcome association alongside domain knowledge, "
                "and compare outcome-free imputation pipelines inside nested CV."
            ),
        }
    )


class FoldPreprocessor:
    """Fold-isolated outcome-free imputer (Gower k-NN, Euclidean k-NN, MICE, RF, Median/Mode) + reference-level coder."""

    def __init__(
        self,
        predictor_specs: list[dict[str, Any]],
        knn_k: int = 5,
        knn_weights: str = "distance",
        imputation_method: str = "knn_gower",
        add_missing_indicators: bool = False,
    ) -> None:
        self.predictor_specs = list(predictor_specs)
        self.knn_k = max(1, int(knn_k))
        self.knn_weights = knn_weights if knn_weights in {"distance", "uniform"} else "distance"
        if imputation_method == "knn":
            imputation_method = "knn_gower"
        self.imputation_method = (
            imputation_method
            if imputation_method
            in {"knn_gower", "knn_euclidean", "mice_chained", "rf_impute", "median_mode", "median_missing_category"}
            else "knn_gower"
        )
        self.add_missing_indicators = bool(add_missing_indicators)

        self.quant_stats: dict[str, dict[str, float]] = {}
        self.qual_levels: dict[str, list[str]] = {}
        self.qual_modes: dict[str, str] = {}
        self.missing_indicator_cols: list[str] = []
        self.feature_names: list[str] = []
        self.feature_to_source_var: list[str] = []

        self._train_quant: dict[str, np.ndarray] = {}
        self._train_qual: dict[str, np.ndarray] = {}
        self._train_knn_Z: Optional[np.ndarray] = None
        self._train_knn_M: Optional[np.ndarray] = None
        self._n_train: int = 0

        # Fitted conditional imputation models for MICE / RF (outcome-free!)
        self._cond_models: dict[str, Any] = {}

    def _extract_raw_arrays(self, df: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        quant_arrays: dict[str, np.ndarray] = {}
        qual_arrays: dict[str, np.ndarray] = {}
        n = len(df)
        for spec in self.predictor_specs:
            col = spec["name"]
            if spec.get("var_type", "quantitative") == "quantitative":
                if col in df.columns:
                    quant_arrays[col] = np.array(pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float), dtype=float, copy=True)
                else:
                    quant_arrays[col] = np.full(n, np.nan, dtype=float)
            else:
                if col in df.columns:
                    qual_arrays[col] = np.array(
                        df[col].map(lambda v: "" if pd.isna(v) else str(v).strip()).to_numpy(dtype=object),
                        dtype=object,
                        copy=True,
                    )
                else:
                    qual_arrays[col] = np.full(n, "", dtype=object)
        return quant_arrays, qual_arrays

    def _build_distance_matrix(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Build normalized coordinate matrix Z and validity mask M for fast BLAS nan-euclidean k-NN."""
        n = len(df)
        z_blocks: list[np.ndarray] = []
        m_blocks: list[np.ndarray] = []

        for spec in self.predictor_specs:
            col = spec["name"]
            vtype = spec.get("var_type", "quantitative")
            if vtype == "quantitative":
                arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float) if col in df else np.full(n, np.nan)
                st = self.quant_stats[col]
                mask = np.isfinite(arr)
                z = np.where(mask, (arr - st["mean"]) / st["std"], 0.0)
                z_blocks.append(z.reshape(-1, 1))
                m_blocks.append(mask.astype(float).reshape(-1, 1))
            else:
                levels = self.qual_levels[col]
                raw = (
                    df[col].map(lambda v: "" if pd.isna(v) else str(v).strip()).to_numpy(dtype=object)
                    if col in df
                    else np.full(n, "", dtype=object)
                )
                is_obs = (raw != "").astype(float)
                scale = 1.0 / np.sqrt(2.0)
                oh = np.zeros((n, len(levels)), dtype=float)
                for j, lvl in enumerate(levels):
                    oh[:, j] = np.where(raw == lvl, scale, 0.0)
                mask_oh = np.repeat(is_obs.reshape(-1, 1), len(levels), axis=1)
                z_blocks.append(oh)
                m_blocks.append(mask_oh)

        if not z_blocks:
            return np.zeros((n, 0), dtype=float), np.zeros((n, 0), dtype=float)
        return np.hstack(z_blocks), np.hstack(m_blocks)

    def _encode_matrix_for_cond(
        self,
        quant_arrays: dict[str, np.ndarray],
        qual_arrays: dict[str, np.ndarray],
        exclude_col: str,
    ) -> np.ndarray:
        n = self._n_train if not quant_arrays and not qual_arrays else len(next(iter(quant_arrays.values()), next(iter(qual_arrays.values()))))
        cols: list[np.ndarray] = []
        for spec in self.predictor_specs:
            c = spec["name"]
            if c == exclude_col:
                continue
            if spec.get("var_type", "quantitative") == "quantitative":
                st = self.quant_stats[c]
                arr = np.where(np.isfinite(quant_arrays[c]), quant_arrays[c], st["median"])
                cols.append(((arr - st["mean"]) / st["std"]).reshape(-1, 1))
            else:
                arr = np.where(qual_arrays[c] != "", qual_arrays[c], self.qual_modes[c])
                for lvl in self.qual_levels[c][1:]:
                    cols.append((arr == lvl).astype(float).reshape(-1, 1))
        return np.hstack(cols) if cols else np.zeros((n, 0), dtype=float)

    def _compute_gower_distances(
        self,
        q_quant: dict[str, np.ndarray],
        q_qual: dict[str, np.ndarray],
        row_indices: np.ndarray,
    ) -> np.ndarray:
        """Exact mixed-type Gower distance between query rows and training rows (ignoring missing pairs)."""
        n_q = len(row_indices)
        n_tr = self._n_train
        dist_sum = np.zeros((n_q, n_tr), dtype=float)
        valid_cnt = np.zeros((n_q, n_tr), dtype=float)

        for spec in self.predictor_specs:
            col = spec["name"]
            if spec.get("var_type", "quantitative") == "quantitative":
                qv = q_quant[col][row_indices]
                tv = self._train_quant[col]
                qm = np.isfinite(qv)[:, None]
                tm = np.isfinite(tv)[None, :]
                both = qm & tm
                rng_val = max(1e-6, self.quant_stats[col]["range"])
                diff = np.abs(np.where(qm, qv[:, None], 0.0) - np.where(tm, tv[None, :], 0.0)) / rng_val
                dist_sum += np.where(both, np.minimum(1.0, diff), 0.0)
                valid_cnt += both.astype(float)
            else:
                qv = q_qual[col][row_indices]
                tv = self._train_qual[col]
                qm = (qv != "")[:, None]
                tm = (tv != "")[None, :]
                both = qm & tm
                neq = (qv[:, None] != tv[None, :]).astype(float)
                dist_sum += np.where(both, neq, 0.0)
                valid_cnt += both.astype(float)

        return np.where(valid_cnt > 0.0, dist_sum / np.maximum(1.0, valid_cnt), np.inf)

    def fit(self, train_df: pd.DataFrame) -> FoldPreprocessor:
        self._n_train = len(train_df)
        self.quant_stats = {}
        self.qual_levels = {}
        self.qual_modes = {}
        self.missing_indicator_cols = []
        self.feature_names = []
        self.feature_to_source_var = []
        self._train_quant = {}
        self._train_qual = {}
        self._cond_models = {}

        for spec in self.predictor_specs:
            col = spec["name"]
            vtype = spec.get("var_type", "quantitative")
            if vtype == "quantitative":
                arr = np.array(pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=float), dtype=float, copy=True)
                valid = arr[np.isfinite(arr)]
                mean = float(np.mean(valid)) if len(valid) else 0.0
                std = float(np.std(valid)) if len(valid) > 1 else 1.0
                if std < 1e-9:
                    std = 1.0
                median = float(np.median(valid)) if len(valid) else 0.0
                val_range = float(np.max(valid) - np.min(valid)) if len(valid) > 1 else 1.0
                if val_range < 1e-9:
                    val_range = 1.0
                self.quant_stats[col] = {"mean": mean, "std": std, "median": median, "range": val_range}
                self._train_quant[col] = arr
                self.feature_names.append(col)
                self.feature_to_source_var.append(col)
                if (self.add_missing_indicators or self.imputation_method == "median_missing_category") and np.any(~np.isfinite(arr)):
                    self.missing_indicator_cols.append(col)
            else:
                raw = np.array(
                    train_df[col].map(lambda v: "" if pd.isna(v) else str(v).strip()).to_numpy(dtype=object),
                    dtype=object,
                    copy=True,
                )
                non_empty = [str(v) for v in raw if v != ""]
                uniq = sorted(set(non_empty))
                has_miss_qual = bool(np.any(raw == ""))
                if self.imputation_method == "median_missing_category" and has_miss_qual and "__MISSING__" not in uniq:
                    uniq.append("__MISSING__")
                ref = spec.get("ref_level")
                if not uniq:
                    uniq = [str(ref or "missing")]
                if ref and str(ref) in uniq:
                    levels = [str(ref)] + [u for u in uniq if u != str(ref)]
                else:
                    levels = uniq
                if self.imputation_method == "median_missing_category" and has_miss_qual:
                    mode_val = "__MISSING__"
                else:
                    mode_val = max(set(non_empty), key=non_empty.count) if non_empty else levels[0]
                self.qual_levels[col] = levels
                self.qual_modes[col] = mode_val
                self._train_qual[col] = raw
                ref_used = levels[0]
                for lvl in levels[1:]:
                    self.feature_names.append(f"{col}[{lvl} vs {ref_used}]")
                    self.feature_to_source_var.append(col)
                if self.add_missing_indicators and has_miss_qual and self.imputation_method != "median_missing_category":
                    self.missing_indicator_cols.append(col)

        for mcol in self.missing_indicator_cols:
            self.feature_names.append(f"is_missing_{mcol}")
            self.feature_to_source_var.append(mcol)

        if self.imputation_method == "knn_euclidean":
            self._train_knn_Z, self._train_knn_M = self._build_distance_matrix(train_df)
        elif self.imputation_method in {"mice_chained", "rf_impute"} and len(self.predictor_specs) >= 2:
            self._fit_conditional_imputers()

        return self

    def _fit_conditional_imputers(self) -> None:
        """Fit outcome-free MICE (Ridge/Logistic) or Random Forest imputers strictly on training fold."""
        from .learners import LinearLogisticCore, RandomForestModel

        # Initialize working arrays with median/mode
        work_q = {
            c: np.where(np.isfinite(arr), arr, self.quant_stats[c]["median"]).copy()
            for c, arr in self._train_quant.items()
        }
        work_c = {
            c: np.where(arr != "", arr, self.qual_modes[c]).copy()
            for c, arr in self._train_qual.items()
        }
        n_iters = 3 if self.imputation_method == "mice_chained" else 2

        for it in range(n_iters):
            for spec in self.predictor_specs:
                col = spec["name"]
                vtype = spec.get("var_type", "quantitative")
                if vtype == "quantitative":
                    obs_mask = np.isfinite(self._train_quant[col])
                else:
                    obs_mask = self._train_qual[col] != ""
                if int(np.sum(obs_mask)) < 8:
                    continue
                X_all = self._encode_matrix_for_cond(work_q, work_c, exclude_col=col)
                if X_all.shape[1] == 0:
                    continue
                X_obs = X_all[obs_mask]

                if vtype == "quantitative":
                    y_obs = self._train_quant[col][obs_mask]
                    if self.imputation_method == "mice_chained":
                        mdl = LinearLogisticCore("quantitative", lam=1.0).fit(X_obs, y_obs)
                    else:
                        mdl = RandomForestModel("quantitative", n_estimators=10, max_depth=4, min_samples_leaf=6).fit(X_obs, y_obs)
                    if np.any(~obs_mask):
                        work_q[col][~obs_mask] = mdl.predict(X_all[~obs_mask])
                    if it == n_iters - 1:
                        self._cond_models[col] = ("quantitative", mdl, [])
                else:
                    lvls = self.qual_levels[col]
                    lvl_to_i = {l: i for i, l in enumerate(lvls)}
                    y_obs = np.array([lvl_to_i.get(str(v), 0) for v in self._train_qual[col][obs_mask]], dtype=int)
                    if len(np.unique(y_obs)) < 2:
                        continue
                    if self.imputation_method == "mice_chained":
                        mdl = LinearLogisticCore("qualitative", n_classes=len(lvls), lam=1.0).fit(X_obs, y_obs)
                    else:
                        mdl = RandomForestModel("qualitative", n_classes=len(lvls), n_estimators=10, max_depth=4, min_samples_leaf=6).fit(X_obs, y_obs)
                    if np.any(~obs_mask):
                        probs = mdl.predict(X_all[~obs_mask])
                        pred_idx = np.argmax(probs, axis=1)
                        work_c[col][~obs_mask] = np.array([lvls[i] for i in pred_idx], dtype=object)
                    if it == n_iters - 1:
                        self._cond_models[col] = ("qualitative", mdl, lvls)

    def transform(
        self,
        df: pd.DataFrame,
        is_train: bool = False,
    ) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
        n = len(df)
        if not self.predictor_specs:
            return np.zeros((n, 0), dtype=float), pd.DataFrame(index=df.index), {
                "feature_names": [],
                "n_missing_imputed": 0,
            }

        quant_arrays, qual_arrays = self._extract_raw_arrays(df)
        # Capture original missingness flags before imputation (for optional missingness indicators)
        orig_missing: dict[str, np.ndarray] = {}
        missing_row_mask = np.zeros(n, dtype=bool)
        for spec in self.predictor_specs:
            col = spec["name"]
            if spec.get("var_type", "quantitative") == "quantitative":
                m = ~np.isfinite(quant_arrays[col])
            else:
                m = qual_arrays[col] == ""
            orig_missing[col] = m
            missing_row_mask |= m

        missing_row_indices = np.where(missing_row_mask)[0]
        n_missing_imputed = int(sum(int(np.sum(m)) for m in orig_missing.values()))

        if len(missing_row_indices) > 0 and self._n_train > 0:
            if self.imputation_method in {"knn_gower", "knn_euclidean"}:
                if self.imputation_method == "knn_gower":
                    dists = self._compute_gower_distances(quant_arrays, qual_arrays, missing_row_indices)
                else:
                    Z_q, M_q = self._build_distance_matrix(df)
                    Z_sub = Z_q[missing_row_indices]
                    M_sub = M_q[missing_row_indices]
                    Z_tr = self._train_knn_Z
                    M_tr = self._train_knn_M
                    D_total = max(1, Z_tr.shape[1])
                    sum_sq = (Z_sub ** 2) @ M_tr.T + M_sub @ (Z_tr ** 2).T - 2.0 * (Z_sub @ Z_tr.T)
                    n_common = M_sub @ M_tr.T
                    dist_sq = np.where(n_common > 0, np.maximum(0.0, sum_sq) * (D_total / np.maximum(1.0, n_common)), np.inf)
                    dists = np.sqrt(dist_sq)

                for local_i, row_idx in enumerate(missing_row_indices):
                    row_dists = dists[local_i].copy()
                    if is_train and row_idx < len(row_dists):
                        row_dists[row_idx] = np.inf

                    for spec in self.predictor_specs:
                        col = spec["name"]
                        vtype = spec.get("var_type", "quantitative")
                        if vtype == "quantitative":
                            if np.isfinite(quant_arrays[col][row_idx]):
                                continue
                            tr_vals = self._train_quant[col]
                            cand_idx = np.where(np.isfinite(tr_vals) & np.isfinite(row_dists))[0]
                            if len(cand_idx) == 0:
                                quant_arrays[col][row_idx] = self.quant_stats[col]["median"]
                                continue
                            k_eff = min(self.knn_k, len(cand_idx))
                            cand_d = row_dists[cand_idx]
                            top_local = np.argpartition(cand_d, k_eff - 1)[:k_eff]
                            nbr_idx = cand_idx[top_local]
                            nbr_d = cand_d[top_local]
                            if self.knn_weights == "distance":
                                w = 1.0 / (nbr_d + 1e-4)
                                w /= np.sum(w)
                                quant_arrays[col][row_idx] = float(np.sum(w * tr_vals[nbr_idx]))
                            else:
                                quant_arrays[col][row_idx] = float(np.mean(tr_vals[nbr_idx]))
                        else:
                            if qual_arrays[col][row_idx] != "":
                                continue
                            tr_vals = self._train_qual[col]
                            cand_idx = np.where((tr_vals != "") & np.isfinite(row_dists))[0]
                            if len(cand_idx) == 0:
                                qual_arrays[col][row_idx] = self.qual_modes[col]
                                continue
                            k_eff = min(self.knn_k, len(cand_idx))
                            cand_d = row_dists[cand_idx]
                            top_local = np.argpartition(cand_d, k_eff - 1)[:k_eff]
                            nbr_idx = cand_idx[top_local]
                            nbr_d = cand_d[top_local]
                            w = (1.0 / (nbr_d + 1e-4)) if self.knn_weights == "distance" else np.ones(k_eff)
                            votes: dict[str, float] = {}
                            for ni, wi in zip(nbr_idx, w):
                                lbl = str(tr_vals[ni])
                                votes[lbl] = votes.get(lbl, 0.0) + float(wi)
                            qual_arrays[col][row_idx] = max(votes.items(), key=lambda kv: kv[1])[0]

            elif self.imputation_method in {"mice_chained", "rf_impute"} and self._cond_models:
                # Start from median/mode and apply fitted outcome-free conditional imputers
                work_q = {
                    c: np.where(np.isfinite(arr), arr, self.quant_stats[c]["median"]).copy()
                    for c, arr in quant_arrays.items()
                }
                work_c = {
                    c: np.where(arr != "", arr, self.qual_modes[c]).copy()
                    for c, arr in qual_arrays.items()
                }
                for _ in range(2):
                    for col, (vtype, mdl, lvls) in self._cond_models.items():
                        m = orig_missing[col]
                        if not np.any(m):
                            continue
                        X_c = self._encode_matrix_for_cond(work_q, work_c, exclude_col=col)
                        if vtype == "quantitative":
                            work_q[col][m] = mdl.predict(X_c[m])
                        else:
                            probs = mdl.predict(X_c[m])
                            pred_idx = np.argmax(probs, axis=1)
                            work_c[col][m] = np.array([lvls[i] for i in pred_idx], dtype=object)
                quant_arrays = work_q
                qual_arrays = work_c

        # Build standardized + reference-level contrast matrix AND clean imputed DataFrame
        encoded_cols: list[np.ndarray] = []
        imputed_data: dict[str, Any] = {}
        for spec in self.predictor_specs:
            col = spec["name"]
            vtype = spec.get("var_type", "quantitative")
            if vtype == "quantitative":
                arr = quant_arrays[col]
                st = self.quant_stats[col]
                arr = np.where(np.isfinite(arr), arr, st["median"])
                imputed_data[col] = arr
                encoded_cols.append(((arr - st["mean"]) / st["std"]).reshape(-1, 1))
            else:
                arr = qual_arrays[col]
                mode_val = self.qual_modes[col]
                arr = np.where(arr != "", arr, mode_val)
                imputed_data[col] = arr
                levels = self.qual_levels[col]
                for lvl in levels[1:]:
                    encoded_cols.append((arr == lvl).astype(float).reshape(-1, 1))

        for mcol in self.missing_indicator_cols:
            encoded_cols.append(orig_missing[mcol].astype(float).reshape(-1, 1))

        X_mat = np.hstack(encoded_cols) if encoded_cols else np.zeros((n, 0), dtype=float)
        imputed_df = pd.DataFrame(imputed_data, index=df.index)
        return X_mat, imputed_df, {
            "feature_names": list(self.feature_names),
            "feature_to_source_var": list(self.feature_to_source_var),
            "n_missing_imputed": int(n_missing_imputed),
        }
