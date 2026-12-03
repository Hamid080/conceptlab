"""Deterministic multi-dataset demo scenario generators for ConceptLab."""

from __future__ import annotations

import numpy as np
import pandas as pd


DEMO_SCENARIOS: dict[str, dict] = {
    "workplace_wellbeing": {
        "id": "workplace_wellbeing",
        "title": "Workplace Well-being & Productivity (3 Cohorts)",
        "subtitle": "Engineering, Operations & Remote/Hybrid cohorts with latent constructs, mediation, moderation, nonlinearity, a noisy indicator, and a spurious covariate.",
        "n_datasets": 3,
        "highlights": [
            "5 latent constructs (Autonomy, Workload, Leadership Support, Burnout, Productivity)",
            "Moderation: Leadership Support buffers Workload -> Burnout",
            "Mediation: Workload -> Burnout -> Productivity + quadratic Workload effect",
            "Built-in measurement flaw (burn_noise_item) & cohort-only distractor (commute_minutes)",
        ],
    },
    "student_retention": {
        "id": "student_retention",
        "title": "E-Learning Engagement & Retention (2 Campuses)",
        "subtitle": "Fall & Spring campus datasets mixing latent psychometric items, categorical covariates, partial-overlap columns, mediation, and moderation.",
        "n_datasets": 2,
        "highlights": [
            "Course Quality, Self-Efficacy, Engagement, and Retention constructs",
            "Mixed numeric & categorical columns (study_mode, program_track)",
            "Partial-overlap column (lab_attendance only in Campus Fall)",
        ],
    },
    "clinical_causal_sl": {
        "id": "clinical_causal_sl",
        "title": "Clinical Intervention & Recovery (Causal Super Learner Demo)",
        "subtitle": "Two clinical sites with qualitative & quantitative variables, nonlinear confounding, ~6% missing data for k-NN imputation, and both quantitative & qualitative outcomes.",
        "n_datasets": 2,
        "highlights": [
            "Qualitative exposure (treatment_arm) & confounder (comorbidity_level) with changeable reference levels",
            "Both quantitative (recovery_score) and qualitative (remission_status) outcomes",
            "True causal effects + mediator (adherence_rate) + ~6% realistic missing values for fold-wise k-NN",
        ],
    },
}


def _likert_or_score(arr: np.ndarray, scale_center: float, scale_spread: float, low: float, high: float) -> np.ndarray:
    vals = scale_center + scale_spread * arr
    return np.round(np.clip(vals, low, high), 2)


def _generate_workplace_wellbeing() -> list[tuple[str, str, pd.DataFrame]]:
    cohorts = [
        ("cohort_engineering.csv", "Cohort: Engineering", 320, 101, 0.25, 0.35, 0.15, 0.42, 0.20),
        ("cohort_operations.csv", "Cohort: Operations", 290, 202, -0.25, 0.45, -0.10, 0.22, 0.35),
        ("cohort_remote_hybrid.csv", "Cohort: Remote & Hybrid", 310, 303, 0.40, -0.15, 0.10, 0.50, -0.05),
    ]
    outputs: list[tuple[str, str, pd.DataFrame]] = []

    for filename, label, n, seed, auto_shift, work_shift, lead_shift, auto_prod_beta, commute_work_corr in cohorts:
        rng = np.random.default_rng(seed)

        # Exogenous latent factors
        autonomy = rng.normal(0.0, 1.0, n)
        workload = rng.normal(0.0, 1.0, n)
        leadership = 0.25 * autonomy + rng.normal(0.0, 0.96, n)

        # Structural mediator: Burnout (with Leadership x Workload buffering moderation)
        burnout_raw = (
            0.58 * workload
            - 0.32 * autonomy
            - 0.26 * leadership
            - 0.24 * (workload * leadership)
            + rng.normal(0.0, 0.62, n)
        )
        burnout = (burnout_raw - np.mean(burnout_raw)) / np.std(burnout_raw)

        # Structural outcome: Productivity (linear + mediation via Burnout + mild inverted-U Workload)
        prod_raw = (
            auto_prod_beta * autonomy
            - 0.52 * burnout
            + 0.22 * leadership
            - 0.16 * (workload ** 2 - 1.0)
            + rng.normal(0.0, 0.56, n)
        )
        productivity = (prod_raw - np.mean(prod_raw)) / np.std(prod_raw)

        # Spurious/cohort-dependent distractor
        commute_z = commute_work_corr * workload + np.sqrt(max(0.05, 1.0 - commute_work_corr ** 2)) * rng.normal(0.0, 1.0, n)

        # Reflective indicators for each latent construct
        df = pd.DataFrame(
            {
                "auto_schedule": _likert_or_score(0.84 * autonomy + rng.normal(0, 0.38, n) + auto_shift, 5.0, 1.1, 1.0, 7.0),
                "auto_methods": _likert_or_score(0.82 * autonomy + rng.normal(0, 0.42, n) + auto_shift, 5.0, 1.1, 1.0, 7.0),
                "auto_decisions": _likert_or_score(0.78 * autonomy + rng.normal(0, 0.46, n) + auto_shift, 4.9, 1.1, 1.0, 7.0),

                "work_hours": _likert_or_score(0.83 * workload + rng.normal(0, 0.40, n) + work_shift, 44.0, 6.5, 25.0, 72.0),
                "work_deadlines": _likert_or_score(0.84 * workload + rng.normal(0, 0.38, n) + work_shift, 4.4, 1.2, 1.0, 7.0),
                "work_interruptions": _likert_or_score(0.79 * workload + rng.normal(0, 0.45, n) + work_shift, 4.3, 1.2, 1.0, 7.0),

                "lead_feedback": _likert_or_score(0.85 * leadership + rng.normal(0, 0.36, n) + lead_shift, 4.8, 1.1, 1.0, 7.0),
                "lead_trust": _likert_or_score(0.82 * leadership + rng.normal(0, 0.41, n) + lead_shift, 5.0, 1.0, 1.0, 7.0),
                "lead_resources": _likert_or_score(0.79 * leadership + rng.normal(0, 0.44, n) + lead_shift, 4.6, 1.1, 1.0, 7.0),

                "burn_exhaustion": _likert_or_score(0.87 * burnout + rng.normal(0, 0.34, n), 3.8, 1.2, 1.0, 7.0),
                "burn_cynicism": _likert_or_score(0.83 * burnout + rng.normal(0, 0.40, n), 3.5, 1.2, 1.0, 7.0),
                "burn_detachment": _likert_or_score(0.81 * burnout + rng.normal(0, 0.43, n), 3.4, 1.2, 1.0, 7.0),
                # Deliberately weak/noisy item in Burnout prefix for measurement diagnostics
                "burn_noise_item": _likert_or_score(0.18 * burnout + rng.normal(0, 0.98, n), 3.9, 1.3, 1.0, 7.0),

                "prod_output": _likert_or_score(0.85 * productivity + rng.normal(0, 0.37, n), 75.0, 11.0, 20.0, 100.0),
                "prod_quality": _likert_or_score(0.83 * productivity + rng.normal(0, 0.39, n), 78.0, 10.0, 25.0, 100.0),
                "prod_goals": _likert_or_score(0.80 * productivity + rng.normal(0, 0.43, n), 74.0, 12.0, 20.0, 100.0),

                "commute_minutes": _likert_or_score(commute_z, 32.0 if "Remote" not in label else 12.0, 14.0, 0.0, 95.0),
            }
        )
        outputs.append((filename, label, df))

    return outputs


def _generate_student_retention() -> list[tuple[str, str, pd.DataFrame]]:
    campuses = [
        ("campus_fall.csv", "Campus: Fall Term", 340, 501, True),
        ("campus_spring.csv", "Campus: Spring Term", 330, 602, False),
    ]
    outputs: list[tuple[str, str, pd.DataFrame]] = []

    for filename, label, n, seed, include_lab in campuses:
        rng = np.random.default_rng(seed)

        course_quality = rng.normal(0.0, 1.0, n)
        self_efficacy = rng.normal(0.0, 1.0, n)

        study_mode = rng.choice(["online", "blended", "in_person"], size=n, p=[0.4, 0.35, 0.25])
        program_track = rng.choice(["stem", "business", "humanities"], size=n, p=[0.45, 0.30, 0.25])
        mode_bonus = np.where(study_mode == "blended", 0.18, np.where(study_mode == "in_person", 0.08, -0.10))

        engagement_raw = (
            0.50 * course_quality
            + 0.42 * self_efficacy
            + 0.23 * (course_quality * self_efficacy)
            + mode_bonus
            + rng.normal(0.0, 0.60, n)
        )
        engagement = (engagement_raw - np.mean(engagement_raw)) / np.std(engagement_raw)

        retention_raw = (
            0.60 * engagement
            + 0.28 * self_efficacy
            + 0.15 * course_quality
            + rng.normal(0.0, 0.58, n)
        )
        retention = (retention_raw - np.mean(retention_raw)) / np.std(retention_raw)

        data: dict[str, object] = {
            "course_clarity": _likert_or_score(0.84 * course_quality + rng.normal(0, 0.38, n), 5.1, 1.0, 1.0, 7.0),
            "course_structure": _likert_or_score(0.83 * course_quality + rng.normal(0, 0.40, n), 5.0, 1.0, 1.0, 7.0),
            "course_feedback": _likert_or_score(0.79 * course_quality + rng.normal(0, 0.46, n), 4.7, 1.1, 1.0, 7.0),

            "efficacy_confidence": _likert_or_score(0.85 * self_efficacy + rng.normal(0, 0.37, n), 4.9, 1.1, 1.0, 7.0),
            "efficacy_mastery": _likert_or_score(0.82 * self_efficacy + rng.normal(0, 0.41, n), 4.8, 1.1, 1.0, 7.0),

            "engage_hours": _likert_or_score(0.81 * engagement + rng.normal(0, 0.43, n), 9.5, 3.2, 1.0, 24.0),
            "engage_forums": _likert_or_score(0.79 * engagement + rng.normal(0, 0.46, n), 12.0, 5.0, 0.0, 35.0),
            "engage_quizzes": _likert_or_score(0.84 * engagement + rng.normal(0, 0.39, n), 78.0, 13.0, 10.0, 100.0),

            "retain_intent": _likert_or_score(0.86 * retention + rng.normal(0, 0.35, n), 5.2, 1.1, 1.0, 7.0),
            "retain_satisfaction": _likert_or_score(0.82 * retention + rng.normal(0, 0.41, n), 76.0, 12.0, 15.0, 100.0),

            "study_mode": study_mode,
            "program_track": program_track,
        }
        if include_lab:
            data["lab_attendance"] = _likert_or_score(0.45 * engagement + rng.normal(0, 0.85, n), 80.0, 12.0, 20.0, 100.0)

        outputs.append((filename, label, pd.DataFrame(data)))

    return outputs


def _generate_clinical_causal_sl() -> list[tuple[str, str, pd.DataFrame]]:
    sites = [
        ("site_north.csv", "Site: North Clinic", 280, 701, 0.15),
        ("site_south.csv", "Site: South Clinic", 260, 802, -0.15),
    ]
    outputs: list[tuple[str, str, pd.DataFrame]] = []

    for filename, label, n, seed, site_shift in sites:
        rng = np.random.default_rng(seed)

        age_years = np.round(np.clip(rng.normal(46.0 + site_shift * 8.0, 12.0, n), 19.0, 82.0), 1)
        age_z = (age_years - 46.0) / 12.0

        comorbidity_level = rng.choice(["low", "moderate", "high"], size=n, p=[0.42, 0.36, 0.22])
        comorb_num = np.where(comorbidity_level == "high", 1.2, np.where(comorbidity_level == "moderate", 0.2, -0.8))

        baseline_severity = np.round(
            np.clip(52.0 + 9.5 * comorb_num + 3.0 * age_z + rng.normal(0.0, 11.0, n), 12.0, 95.0),
            2,
        )
        sev_z = (baseline_severity - 52.0) / 12.0

        biomarker_index = np.round(
            np.clip(1.8 + 0.55 * sev_z + 0.35 * comorb_num + rng.normal(0.0, 0.75, n), 0.1, 5.5),
            3,
        )
        bio_z = (biomarker_index - 1.8) / 0.85

        # Confounded treatment assignment probabilities (positivity preserved)
        logits_cog = 0.25 + 0.55 * sev_z - 0.30 * age_z + 0.20 * comorb_num
        logits_comb = -0.10 + 0.85 * sev_z + 0.35 * bio_z - 0.15 * comorb_num
        exps = np.column_stack([np.ones(n), np.exp(np.clip(logits_cog, -3, 3)), np.exp(np.clip(logits_comb, -3, 3))])
        probs = exps / exps.sum(axis=1, keepdims=True)
        arms = np.array(["standard_care", "cognitive_therapy", "combined_protocol"], dtype=object)
        treatment_arm = np.array([rng.choice(arms, p=probs[i]) for i in range(n)], dtype=object)

        is_cog = (treatment_arm == "cognitive_therapy").astype(float)
        is_comb = (treatment_arm == "combined_protocol").astype(float)

        # Mediator: adherence_rate influenced by treatment & severity
        adherence_rate = np.round(
            np.clip(
                70.0 + 6.5 * is_cog + 9.5 * is_comb - 4.5 * sev_z - 2.0 * comorb_num + rng.normal(0.0, 8.5, n),
                20.0,
                100.0,
            ),
            1,
        )
        adh_z = (adherence_rate - 74.0) / 10.0

        # True structural outcomes with nonlinear confounding + treatment-severity interaction
        latent_recovery = (
            61.0
            + 7.2 * is_cog
            + 13.5 * is_comb
            + 2.8 * is_comb * np.maximum(0.0, sev_z)
            - 7.8 * sev_z
            - 2.2 * (sev_z ** 2 - 1.0)
            - 4.2 * comorb_num
            - 2.4 * age_z
            - 2.8 * bio_z
            + 4.1 * adh_z
            + rng.normal(0.0, 5.8, n)
        )
        recovery_score = np.round(np.clip(latent_recovery, 10.0, 100.0), 2)

        remission_prob = 1.0 / (1.0 + np.exp(-np.clip((latent_recovery - 63.0) / 7.5, -10.0, 10.0)))
        remission_status = np.where(rng.uniform(0.0, 1.0, n) < remission_prob, "remission", "no_remission")

        df = pd.DataFrame(
            {
                "treatment_arm": treatment_arm,
                "comorbidity_level": comorbidity_level,
                "baseline_severity": baseline_severity,
                "age_years": age_years,
                "biomarker_index": biomarker_index,
                "adherence_rate": adherence_rate,
                "recovery_score": recovery_score,
                "remission_status": remission_status,
            }
        )

        # Inject ~6% realistic missingness into predictors & mediator for k-NN imputation
        for col in ["baseline_severity", "age_years", "biomarker_index", "adherence_rate", "comorbidity_level"]:
            miss_mask = rng.uniform(0.0, 1.0, n) < 0.06
            df.loc[miss_mask, col] = np.nan

        outputs.append((filename, label, df))

    return outputs


def generate_demo_scenario(scenario_id: str) -> list[tuple[str, str, pd.DataFrame]]:
    """Generate a list of (filename, dataset_name, DataFrame) for the requested demo scenario."""
    if scenario_id == "workplace_wellbeing":
        return _generate_workplace_wellbeing()
    if scenario_id == "student_retention":
        return _generate_student_retention()
    if scenario_id == "clinical_causal_sl":
        return _generate_clinical_causal_sl()
    raise ValueError(f"Unknown demo scenario: {scenario_id}")
