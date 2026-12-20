"""Adjusted association models, robustness checks, and calibration tests.

The study is cross-sectional and non-probability sampled. Every estimate is
therefore labelled an adjusted association or standardized contrast, never a
causal effect.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.multitest import multipletests
from wildboottest.wildboottest import wildboottest

from common import DATA_CLEAN, TABLES, ensure_dirs, zscore


SEED = 20260804
WILD_B = 4999

CATEGORICAL_COVARS = [
    "gender", "ethnicity", "political_status", "hukou_type", "degree_level",
    "grade", "origin_region", "discipline", "university_tier",
    "university_type", "enumerator_id",
]
NUMERIC_COVARS = ["q13_only_child", "q13_left_behind"]

BASE_TERMS = [
    "C(gender)", "C(ethnicity)", "C(political_status)", "C(hukou_type)",
    "C(degree_level)", "C(grade)", "C(origin_region)", "C(discipline)",
    "C(university_tier)", "C(university_type)", "q13_only_child",
    "q13_left_behind",
]
BASE_FORMULA = " + ".join(BASE_TERMS)
FULL_FORMULA = BASE_FORMULA + " + C(enumerator_id)"
DATE_FORMULA = FULL_FORMULA + " + C(submission_date)"

OUTCOMES = {
    "subjective_knowledge_score": "knowledge",
    "objective_knowledge_score": "knowledge",
    "algorithm_procedural_awareness": "knowledge",
    "normative_value_score": "orientation",
    "platform_regulation_opposition_score": "orientation",
    "protective_behavior_score": "practice",
    "critical_participation_score": "practice",
    "platform_feedback_score": "practice",
    "knowledge_action_gap_score": "practice",
    "governance_optimism_score": "orientation",
}


def run_ols(frame: pd.DataFrame, outcome: str, rhs: str, standardized: bool = True):
    data = frame.copy()
    data["analysis_outcome"] = zscore(data[outcome]) if standardized else data[outcome].astype(float)
    model = smf.ols(f"analysis_outcome ~ {rhs}", data=data)
    fit = model.fit(cov_type="HC3")
    return data, model, fit


def ols_point_estimate(frame: pd.DataFrame, outcome: str, rhs: str, term: str, standardized: bool = True) -> float:
    """Point estimate only, used where HC3 is undefined after deleting a sparse cluster."""
    data = frame.copy()
    data["analysis_outcome"] = zscore(data[outcome]) if standardized else data[outcome].astype(float)
    fit = smf.ols(f"analysis_outcome ~ {rhs}", data=data).fit()
    return float(fit.params[term])


def extract_term(
    fit,
    term: str,
    outcome: str,
    model_name: str,
    sample_name: str,
    n: int,
) -> dict:
    ci = fit.conf_int().loc[term]
    return {
        "sample": sample_name,
        "model": model_name,
        "outcome": outcome,
        "term": term,
        "n": n,
        "estimate": float(fit.params[term]),
        "std_error_hc3": float(fit.bse[term]),
        "ci_low_hc3": float(ci.iloc[0]),
        "ci_high_hc3": float(ci.iloc[1]),
        "p_hc3": float(fit.pvalues[term]),
        "r_squared": float(fit.rsquared),
        "adj_r_squared": float(fit.rsquared_adj),
    }


def wild_cluster_p(model, frame: pd.DataFrame, term: str, seed: int) -> tuple[float, float]:
    result = wildboottest(
        model,
        B=WILD_B,
        cluster=frame["enumerator_id"],
        param=term,
        weights_type="webb",
        impose_null=True,
        bootstrap_type="11",
        seed=seed,
        parallel=False,
        show=False,
    )
    row = result.loc[term]
    return float(row["statistic"]), float(row["p-value"])


def bh_within_family(frame: pd.DataFrame, p_col: str, family_col: str = "family") -> pd.Series:
    adjusted = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, idx in frame.groupby(family_col).groups.items():
        vals = frame.loc[idx, p_col].astype(float)
        adjusted.loc[idx] = multipletests(vals, method="fdr_bh")[1]
    return adjusted


def aipw_contrast(
    frame: pd.DataFrame,
    outcome: str,
    folds: int = 5,
    seed: int = SEED,
) -> tuple[dict, pd.DataFrame]:
    """Cross-fitted AIPW standardized contrast; descriptive sensitivity only."""
    data = frame.reset_index(drop=True).copy()
    t = data["course_exposed"].astype(int).to_numpy()
    y = zscore(data[outcome]).to_numpy()
    x = data[CATEGORICAL_COVARS + NUMERIC_COVARS]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COVARS),
        ("num", StandardScaler(), NUMERIC_COVARS),
    ])
    prop_model = Pipeline([
        ("pre", clone(pre)),
        ("model", LogisticRegression(C=0.5, max_iter=3000, random_state=seed)),
    ])
    outcome_model = Pipeline([
        ("pre", clone(pre)),
        ("model", HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=250,
            max_leaf_nodes=12,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=seed,
        )),
    ])

    p = np.empty(len(data))
    mu1 = np.empty(len(data))
    mu0 = np.empty(len(data))
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(x, t):
        pm = clone(prop_model).fit(x.iloc[train], t[train])
        p[test] = pm.predict_proba(x.iloc[test])[:, 1]
        m1 = clone(outcome_model).fit(x.iloc[train][t[train] == 1], y[train][t[train] == 1])
        m0 = clone(outcome_model).fit(x.iloc[train][t[train] == 0], y[train][t[train] == 0])
        mu1[test] = m1.predict(x.iloc[test])
        mu0[test] = m0.predict(x.iloc[test])

    p_raw = p.copy()
    p = np.clip(p, 0.05, 0.95)
    pseudo = mu1 - mu0 + t * (y - mu1) / p - (1 - t) * (y - mu0) / (1 - p)
    estimate = float(pseudo.mean())
    influence = pseudo - estimate
    se = float(influence.std(ddof=1) / np.sqrt(len(data)))
    z = estimate / se
    p_value = float(2 * stats.norm.sf(abs(z)))
    overlap_weight = np.where(t == 1, 1 - p, p)
    ess = float(overlap_weight.sum() ** 2 / np.square(overlap_weight).sum())

    result = {
        "outcome": outcome,
        "n": len(data),
        "estimate_sd": estimate,
        "std_error_iid_if": se,
        "ci_low_iid_if": estimate - 1.96 * se,
        "ci_high_iid_if": estimate + 1.96 * se,
        "p_iid_if": p_value,
        "propensity_min": float(p_raw.min()),
        "propensity_p01": float(np.quantile(p_raw, 0.01)),
        "propensity_p50": float(np.quantile(p_raw, 0.50)),
        "propensity_p99": float(np.quantile(p_raw, 0.99)),
        "propensity_max": float(p_raw.max()),
        "clipped_below_005": int((p_raw < 0.05).sum()),
        "clipped_above_095": int((p_raw > 0.95).sum()),
        "overlap_weight_ess": ess,
        "interpretation": "cross-fitted doubly robust standardized association; not a causal ATE",
    }
    diagnostics = pd.DataFrame({
        "participant_id": data["participant_id"],
        "course_exposed": t,
        "propensity_raw": p_raw,
        "propensity_clipped": p,
        "overlap_weight": overlap_weight,
    })
    return result, diagnostics


def main() -> None:
    ensure_dirs([TABLES])
    all_data = pd.read_parquet(DATA_CLEAN / "analysis_all_restricted.parquet")
    samples = {
        "strict_n806": all_data.loc[all_data["strict_valid"]].copy(),
        "attention_n829": all_data.loc[all_data["attention_only_valid"]].copy(),
        "full_n974": all_data.copy(),
        "strict_longstring_lt20": all_data.loc[all_data["strict_valid"] & all_data["matrix_longstring"].lt(20)].copy(),
        "strict_unique_ip_only": all_data.loc[all_data["strict_valid"] & ~all_data["shared_ip"]].copy(),
    }
    strict = samples["strict_n806"].copy()

    rows = []
    model_specs = {
        "M0_unadjusted": "course_exposed",
        "M1_covariates": "course_exposed + " + BASE_FORMULA,
        "M2_enumerator_fe": "course_exposed + " + FULL_FORMULA,
        "M3_enumerator_date_fe": "course_exposed + " + DATE_FORMULA,
    }
    for outcome_index, (outcome, family) in enumerate(OUTCOMES.items()):
        for model_name, rhs in model_specs.items():
            data, model, fit = run_ols(strict, outcome, rhs)
            row = extract_term(fit, "course_exposed", outcome, model_name, "strict_n806", len(data))
            row["family"] = family
            if model_name == "M2_enumerator_fe":
                t_wild, p_wild = wild_cluster_p(model, data, "course_exposed", SEED + outcome_index)
                row["wild_webb_t"] = t_wild
                row["p_wild_webb"] = p_wild
                row["wild_bootstrap_B"] = WILD_B
                row["clusters"] = data["enumerator_id"].nunique()
            rows.append(row)

    model_results = pd.DataFrame(rows)
    main_mask = model_results["model"].eq("M2_enumerator_fe")
    main_results = model_results.loc[main_mask].copy()
    main_results["p_fdr_bh_hc3"] = bh_within_family(main_results, "p_hc3")
    main_results["p_fdr_bh_wild"] = bh_within_family(main_results, "p_wild_webb")
    main_results["p_fdr_bh_wild_all10"] = multipletests(
        main_results["p_wild_webb"], method="fdr_bh"
    )[1]
    model_results["p_fdr_bh_hc3"] = np.nan
    model_results["p_fdr_bh_wild"] = np.nan
    model_results["p_fdr_bh_wild_all10"] = np.nan
    model_results.loc[main_mask, "p_fdr_bh_hc3"] = main_results["p_fdr_bh_hc3"].to_numpy()
    model_results.loc[main_mask, "p_fdr_bh_wild"] = main_results["p_fdr_bh_wild"].to_numpy()
    model_results.loc[main_mask, "p_fdr_bh_wild_all10"] = main_results["p_fdr_bh_wild_all10"].to_numpy()
    model_results.to_csv(TABLES / "course_association_models.csv", index=False, encoding="utf-8-sig")

    # Multi-universe sensitivity: the same fully adjusted model across quality rules.
    universe_rows = []
    for sample_name, frame in samples.items():
        for outcome in OUTCOMES:
            data, model, fit = run_ols(frame, outcome, "course_exposed + " + FULL_FORMULA)
            row = extract_term(fit, "course_exposed", outcome, "M2_enumerator_fe", sample_name, len(data))
            universe_rows.append(row)
    multiverse = pd.DataFrame(universe_rows)
    multiverse.to_csv(TABLES / "sample_multiverse.csv", index=False, encoding="utf-8-sig")

    # Leave-one-enumerator-out influence range.
    loo_rows = []
    for omitted in sorted(strict["enumerator_id"].unique()):
        subset = strict.loc[strict["enumerator_id"].ne(omitted)].copy()
        for outcome in OUTCOMES:
            loo_rows.append({
                "omitted_enumerator": int(omitted),
                "outcome": outcome,
                "n": len(subset),
                "estimate": ols_point_estimate(
                    subset, outcome, "course_exposed + " + FULL_FORMULA, "course_exposed"
                ),
            })
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(TABLES / "leave_one_enumerator_out.csv", index=False, encoding="utf-8-sig")
    loo_summary = loo.groupby("outcome")["estimate"].agg(["min", "max", "mean", "std"]).reset_index()
    loo_summary.to_csv(TABLES / "leave_one_enumerator_out_summary.csv", index=False, encoding="utf-8-sig")

    # Sensitivity to sparse demographic cells and additional prior legal
    # experiences. Collapsed categories reduce leverage without changing the
    # estimand; extended controls test whether observed experience markers
    # explain the central exposure contrast.
    collapsed = strict.copy()
    collapsed["political_broad"] = np.where(collapsed["political_status"].isin([1, 2]), "organized", "other")
    collapsed["hukou_broad"] = np.where(collapsed["hukou_type"].eq(1), "agricultural", "other")
    collapsed["degree_broad"] = collapsed["degree_level"].map({1: "undergraduate", 2: "graduate", 3: "graduate", 4: "associate"})
    collapsed["grade_broad"] = pd.cut(collapsed["grade"], bins=[0, 2, 3, 6], labels=["lower", "middle", "upper"])
    collapsed["origin_broad"] = collapsed["origin_region"].map({
        1: "east", 2: "central_south", 3: "central_south", 4: "north",
        5: "north", 6: "central_south", 7: "north", 8: "other", 9: "other",
    })
    collapsed["discipline_broad"] = collapsed["discipline"].map({
        1: "humanities_arts", 2: "social_science", 3: "law", 4: "social_science",
        5: "humanities_arts", 6: "humanities_arts", 7: "stem_health", 8: "stem_health",
        9: "stem_health", 10: "stem_health", 11: "stem_health", 12: "social_science", 13: "humanities_arts",
    })
    collapsed["tier_broad"] = np.where(collapsed["university_tier"].isin([1, 2, 3]), "elite", "other")
    collapsed["type_broad"] = collapsed["university_type"].map({
        1: "comprehensive", 2: "stem_health", 3: "social_human",
        4: "stem_health", 5: "social_human", 6: "social_human", 7: "other",
    })
    collapsed_formula = " + ".join([
        "C(gender)", "C(ethnicity)", "C(political_broad)", "C(hukou_broad)",
        "C(degree_broad)", "C(grade_broad)", "C(origin_broad)", "C(discipline_broad)",
        "C(tier_broad)", "C(type_broad)", "q13_only_child", "q13_left_behind", "C(enumerator_id)",
    ])
    experience_formula = FULL_FORMULA + " + q13_graduating + q13_legal_internship + q13_legal_volunteer + q13_rights_group"
    control_rows = []
    for outcome in OUTCOMES:
        for spec_name, frame, rhs in [
            ("collapsed_demographic_controls", collapsed, collapsed_formula),
            ("extended_prior_experience_controls", strict, experience_formula),
        ]:
            data, _, fit = run_ols(frame, outcome, "course_exposed + " + rhs)
            row = extract_term(fit, "course_exposed", outcome, spec_name, "strict_n806", len(data))
            control_rows.append(row)
    pd.DataFrame(control_rows).to_csv(
        TABLES / "control_set_sensitivity.csv", index=False, encoding="utf-8-sig"
    )

    # Design diagnostics for the central subjective-knowledge model.
    diagnostic_data, diagnostic_model, _ = run_ols(
        strict, "subjective_knowledge_score", "course_exposed + " + FULL_FORMULA
    )
    diagnostic_fit = diagnostic_model.fit()
    exog_names = diagnostic_model.exog_names
    course_idx = exog_names.index("course_exposed")
    other_idx = [i for i in range(len(exog_names)) if i != course_idx]
    aux = smf.ols(
        "course_exposed ~ " + FULL_FORMULA,
        data=diagnostic_data,
    ).fit()
    leverage = diagnostic_fit.get_influence().hat_matrix_diag
    design_diagnostics = {
        "n": int(len(diagnostic_data)),
        "design_columns": int(diagnostic_model.exog.shape[1]),
        "design_rank": int(np.linalg.matrix_rank(diagnostic_model.exog)),
        "course_vif": float(1 / (1 - aux.rsquared)),
        "max_leverage": float(leverage.max()),
        "p99_leverage": float(np.quantile(leverage, 0.99)),
        "note": "High leverage is driven by sparse demographic categories; see collapsed-control sensitivity.",
    }
    (TABLES / "design_diagnostics.json").write_text(
        json.dumps(design_diagnostics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    quality_by_course = all_data.groupby("course_exposed").agg(
        n=("participant_id", "size"),
        attention_pass_rate=("attention_pass", "mean"),
        strict_valid_rate=("strict_valid", "mean"),
        median_duration_sec=("duration_sec", "median"),
        all_same_matrix_rate=("nonstraight_pass", lambda s: 1 - s.mean()),
    ).reset_index()
    quality_by_course.to_csv(TABLES / "quality_selection_by_course.csv", index=False, encoding="utf-8-sig")

    # Direct test of educational-exposure divergence: subjective minus objective standardized slopes.
    strict["subjective_z"] = zscore(strict["subjective_knowledge_score"])
    strict["objective_z"] = zscore(strict["objective_knowledge_score"])
    strict["calibration_contrast"] = strict["subjective_z"] - strict["objective_z"]
    calibration_data, calibration_model, calibration_fit = run_ols(
        strict,
        "calibration_contrast",
        "course_exposed + " + FULL_FORMULA,
        standardized=False,
    )
    calibration_row = extract_term(
        calibration_fit, "course_exposed", "subjective_z_minus_objective_z",
        "M2_enumerator_fe", "strict_n806", len(strict),
    )
    cal_t, cal_p = wild_cluster_p(calibration_model, calibration_data, "course_exposed", SEED + 99)
    calibration_row.update({"wild_webb_t": cal_t, "p_wild_webb": cal_p, "wild_bootstrap_B": WILD_B})

    # Does subjective familiarity predict objective performance after composition controls?
    strict["subjective_knowledge_z"] = zscore(strict["subjective_knowledge_score"])
    data, model, fit = run_ols(
        strict,
        "objective_knowledge_score",
        "subjective_knowledge_z + " + FULL_FORMULA,
    )
    calibration_prediction = extract_term(
        fit, "subjective_knowledge_z", "objective_knowledge_score",
        "calibration_adjusted", "strict_n806", len(strict),
    )
    pred_t, pred_p = wild_cluster_p(model, data, "subjective_knowledge_z", SEED + 100)
    calibration_prediction.update({"wild_webb_t": pred_t, "p_wild_webb": pred_p, "wild_bootstrap_B": WILD_B})

    primary_endpoint_rows = []
    for outcome in ["subjective_knowledge_score", "objective_knowledge_score"]:
        source = main_results.loc[main_results["outcome"].eq(outcome)].iloc[0]
        primary_endpoint_rows.append({
            "endpoint": outcome,
            "estimate": float(source["estimate"]),
            "ci_low_hc3": float(source["ci_low_hc3"]),
            "ci_high_hc3": float(source["ci_high_hc3"]),
            "p_wild_webb": float(source["p_wild_webb"]),
        })
    primary_endpoint_rows.append({
        "endpoint": "subjective_minus_objective_course_slope",
        "estimate": float(calibration_row["estimate"]),
        "ci_low_hc3": float(calibration_row["ci_low_hc3"]),
        "ci_high_hc3": float(calibration_row["ci_high_hc3"]),
        "p_wild_webb": float(calibration_row["p_wild_webb"]),
    })
    primary_endpoints = pd.DataFrame(primary_endpoint_rows)
    primary_endpoints["p_fdr_bh_wild_primary3"] = multipletests(
        primary_endpoints["p_wild_webb"], method="fdr_bh"
    )[1]
    primary_endpoints.to_csv(
        TABLES / "primary_endpoint_multiplicity.csv", index=False, encoding="utf-8-sig"
    )

    # Equivalence test for the adjusted objective-knowledge contrast, SESOI +/-0.20 SD.
    objective_main = main_results.loc[main_results["outcome"].eq("objective_knowledge_score")].iloc[0]
    delta = 0.20
    beta = float(objective_main["estimate"])
    se = float(objective_main["std_error_hc3"])
    p_lower = float(stats.norm.sf((beta + delta) / se))  # H0: beta <= -delta
    p_upper = float(stats.norm.cdf((beta - delta) / se))  # H0: beta >= +delta
    equivalence = {
        "outcome": "objective_knowledge_score",
        "sesoi_sd": delta,
        "estimate_sd": beta,
        "se_hc3": se,
        "tost_p_lower": p_lower,
        "tost_p_upper": p_upper,
        "tost_p_max": max(p_lower, p_upper),
        "equivalent_at_005": max(p_lower, p_upper) < 0.05,
    }
    pd.DataFrame([calibration_row, calibration_prediction]).to_csv(
        TABLES / "calibration_models.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([equivalence]).to_csv(TABLES / "objective_equivalence_tost.csv", index=False, encoding="utf-8-sig")

    # Objective-knowledge definition sensitivity. The three-item core removes
    # the more legally context-dependent Q21/Q25; the eight-fact version gives
    # each binary statement equal weight. All definitions are ceiling-limited.
    objective_definition_rows = []
    for j, objective in enumerate([
        "objective_core_3_score", "objective_knowledge_score", "objective_fact_score_8",
    ]):
        for predictor in ["course_exposed", "subjective_knowledge_z"]:
            data, model, fit = run_ols(strict, objective, predictor + " + " + FULL_FORMULA)
            row = extract_term(
                fit, predictor, objective, "objective_definition_sensitivity",
                "strict_n806", len(strict),
            )
            if objective == "objective_knowledge_score" and predictor == "course_exposed":
                t_wild = float(objective_main["wild_webb_t"])
                p_wild = float(objective_main["p_wild_webb"])
            elif objective == "objective_knowledge_score" and predictor == "subjective_knowledge_z":
                t_wild = float(calibration_prediction["wild_webb_t"])
                p_wild = float(calibration_prediction["p_wild_webb"])
            else:
                t_wild, p_wild = wild_cluster_p(
                    model, data, predictor, SEED + 120 + j * 2 + (predictor != "course_exposed")
                )
            row.update({
                "predictor": predictor,
                "wild_webb_t": t_wild,
                "p_wild_webb": p_wild,
                "mean_raw": float(strict[objective].mean()),
                "ceiling_share": float(strict[objective].eq(1).mean()),
            })
            objective_definition_rows.append(row)
    objective_definitions = pd.DataFrame(objective_definition_rows)
    objective_definitions.to_csv(TABLES / "objective_definition_sensitivity.csv", index=False, encoding="utf-8-sig")

    # Descriptive attenuation after adding subjective familiarity. This is not causal mediation.
    attenuation_rows = []
    for outcome in [
        "protective_behavior_score", "critical_participation_score",
        "platform_feedback_score", "knowledge_action_gap_score",
        "governance_optimism_score",
    ]:
        _, _, base_fit = run_ols(strict, outcome, "course_exposed + " + FULL_FORMULA)
        _, _, extended_fit = run_ols(
            strict,
            outcome,
            "course_exposed + subjective_knowledge_z + " + FULL_FORMULA,
        )
        b0 = float(base_fit.params["course_exposed"])
        b1 = float(extended_fit.params["course_exposed"])
        attenuation_rows.append({
            "outcome": outcome,
            "course_beta_without_subjective_knowledge": b0,
            "course_beta_with_subjective_knowledge": b1,
            "absolute_change": b1 - b0,
            "relative_attenuation": np.nan if b0 == 0 else 1 - b1 / b0,
            "subjective_knowledge_beta": float(extended_fit.params["subjective_knowledge_z"]),
            "course_p_hc3_extended": float(extended_fit.pvalues["course_exposed"]),
            "note": "descriptive attenuation only; temporal mediation is unidentified",
        })
    pd.DataFrame(attenuation_rows).to_csv(TABLES / "subjective_knowledge_attenuation.csv", index=False, encoding="utf-8-sig")

    # The composite critical-participation score mixes reflection and rule
    # participation. Decompose it so interpretation does not attribute an
    # action-driven association to critical reflection as a whole.
    critical_rows = []
    for i, outcome in enumerate(["critical_reflection_score", "rule_participation_score"]):
        data, model, fit = run_ols(strict, outcome, "course_exposed + " + FULL_FORMULA)
        row = extract_term(
            fit, "course_exposed", outcome, "component_M2", "strict_n806", len(data)
        )
        t_wild, p_wild = wild_cluster_p(model, data, "course_exposed", SEED + 90 + i)
        row.update({"wild_webb_t": t_wild, "p_wild_webb": p_wild, "wild_bootstrap_B": WILD_B})
        critical_rows.append(row)
    critical_components = pd.DataFrame(critical_rows)
    critical_components["p_fdr_bh_wild"] = multipletests(
        critical_components["p_wild_webb"], method="fdr_bh"
    )[1]
    critical_components.to_csv(
        TABLES / "critical_participation_components.csv", index=False, encoding="utf-8-sig"
    )

    # Rights-capability configurations. The full-sample joint outcome avoids
    # conditioning the primary model on a contemporaneous attitude. Models among
    # supporters are retained only as explicit selection-sensitive diagnostics.
    strict["algorithm_right_support"] = strict["q14_attitude_2"].isin([1, 2]).astype(float)
    strict["operation_self_report"] = strict["q26_algorithm_switch_right"].eq(1).astype(float)
    strict["platform_feedback_binary"] = strict["q33_platform_feedback"].isin([1, 2]).astype(float)
    strict["joint_right_operation_feedback"] = (
        strict["algorithm_right_support"].eq(1)
        & strict["operation_self_report"].eq(1)
        & strict["platform_feedback_binary"].eq(1)
    ).astype(float)
    supporters = strict.loc[strict["algorithm_right_support"].eq(1)].copy()
    supporters["joint_operation_feedback"] = (
        supporters["operation_self_report"].eq(1)
        & supporters["platform_feedback_binary"].eq(1)
    ).astype(float)

    component_specs = [
        ("strict_n806", strict, "algorithm_right_support", "normative_support"),
        ("strict_n806", strict, "operation_self_report", "self_reported_operation"),
        ("strict_n806", strict, "platform_feedback_binary", "reported_feedback"),
        ("strict_n806", strict, "joint_right_operation_feedback", "joint_three_component"),
        ("algorithm_right_supporters", supporters, "operation_self_report", "self_reported_operation"),
        ("algorithm_right_supporters", supporters, "platform_feedback_binary", "reported_feedback"),
        ("algorithm_right_supporters", supporters, "joint_operation_feedback", "joint_operation_feedback"),
    ]
    component_rows = []
    for i, (sample_name, frame, outcome, component) in enumerate(component_specs):
        cap_data, cap_model, cap_fit = run_ols(
            frame, outcome, "course_exposed + " + FULL_FORMULA, standardized=False
        )
        row = extract_term(
            cap_fit, "course_exposed", outcome, "linear_probability_M2", sample_name, len(frame)
        )
        cap_t, cap_p = wild_cluster_p(cap_model, cap_data, "course_exposed", SEED + 101 + i)
        row.update({
            "component": component,
            "wild_webb_t": cap_t,
            "p_wild_webb": cap_p,
            "wild_bootstrap_B": WILD_B,
            "selection_note": (
                "primary full strict sample"
                if sample_name == "strict_n806"
                else "diagnostic only; conditioning on contemporaneous rights support can induce selection bias"
            ),
        })
        if component in {"joint_three_component", "joint_operation_feedback"}:
            cap_loo = []
            for omitted in sorted(frame["enumerator_id"].unique()):
                sub = frame.loc[frame["enumerator_id"].ne(omitted)]
                cap_loo.append(ols_point_estimate(
                    sub, outcome, "course_exposed + " + FULL_FORMULA,
                    "course_exposed", standardized=False,
                ))
            row.update({"loo_min": min(cap_loo), "loo_max": max(cap_loo)})
        component_rows.append(row)
    component_results = pd.DataFrame(component_rows)
    component_results["p_fdr_bh_wild_all7"] = multipletests(
        component_results["p_wild_webb"], method="fdr_bh"
    )[1]
    component_results["p_fdr_bh_wild_full4"] = np.nan
    full_component_mask = component_results["sample"].eq("strict_n806")
    component_results.loc[full_component_mask, "p_fdr_bh_wild_full4"] = multipletests(
        component_results.loc[full_component_mask, "p_wild_webb"], method="fdr_bh"
    )[1]
    component_results.to_csv(
        TABLES / "rights_capability_component_models.csv", index=False, encoding="utf-8-sig"
    )
    component_results.loc[
        (component_results["sample"].eq("strict_n806"))
        & (component_results["component"].eq("joint_three_component"))
    ].to_csv(TABLES / "rights_capability_joint_model.csv", index=False, encoding="utf-8-sig")

    # Cross-fitted AIPW sensitivity and propensity overlap.
    aipw_rows = []
    prop_diag = None
    for i, outcome in enumerate(OUTCOMES):
        result, diag = aipw_contrast(strict, outcome, seed=SEED + i)
        aipw_rows.append(result)
        if prop_diag is None:
            prop_diag = diag
    pd.DataFrame(aipw_rows).to_csv(TABLES / "aipw_sensitivity.csv", index=False, encoding="utf-8-sig")
    assert prop_diag is not None
    prop_diag.to_parquet(TABLES / "propensity_diagnostics_restricted.parquet", index=False)

    # Item-level fact analysis prevents the composite from hiding selective knowledge.
    strict["obj_q25_no_liability_correct"] = 1 - strict["q25_deepfake_no_liability"]
    fact_items = [
        "obj_q21_correct", "obj_q22_correct", "obj_q23_correct", "obj_q24_correct",
        "q25_deepfake_civil", "q25_deepfake_admin", "q25_deepfake_criminal",
        "obj_q25_no_liability_correct",
    ]
    item_rows = []
    for i, outcome in enumerate(fact_items):
        data, model, fit = run_ols(strict, outcome, "course_exposed + " + FULL_FORMULA, standardized=False)
        row = extract_term(fit, "course_exposed", outcome, "adjusted_linear_probability", "strict_n806", len(data))
        t_wild, p_wild = wild_cluster_p(model, data, "course_exposed", SEED + 200 + i)
        row.update({"wild_webb_t": t_wild, "p_wild_webb": p_wild})
        item_rows.append(row)
    item = pd.DataFrame(item_rows)
    item["p_fdr_bh_hc3"] = multipletests(item["p_hc3"], method="fdr_bh")[1]
    item["p_fdr_bh_wild"] = multipletests(item["p_wild_webb"], method="fdr_bh")[1]
    item.to_csv(TABLES / "objective_item_course_models.csv", index=False, encoding="utf-8-sig")

    # Exploratory information-channel associations, entered simultaneously.
    source_terms = [
        "q16_source_school", "q16_source_platform", "q16_source_campaign",
        "q16_source_news", "q16_source_family_peers", "q16_source_books_articles",
    ]
    source_rows = []
    source_rhs = " + ".join(source_terms + ["course_exposed", FULL_FORMULA])
    for outcome in [
        "subjective_knowledge_score", "objective_knowledge_score", "normative_value_score",
        "protective_behavior_score", "critical_participation_score", "platform_feedback_score",
    ]:
        _, _, fit = run_ols(strict, outcome, source_rhs)
        for term in source_terms:
            row = extract_term(fit, term, outcome, "simultaneous_source_model", "strict_n806", len(strict))
            source_rows.append(row)
    source_models = pd.DataFrame(source_rows)
    source_models["p_fdr_bh_all36"] = multipletests(source_models["p_hc3"], method="fdr_bh")[1]
    source_models.to_csv(TABLES / "information_source_models.csv", index=False, encoding="utf-8-sig")

    summary = {
        "design": "cross-sectional adjusted associations; no causal identification",
        "primary_sample_n": len(strict),
        "enumerator_clusters": int(strict["enumerator_id"].nunique()),
        "wild_cluster_bootstrap": {"weights": "Webb", "B": WILD_B, "null_imposed": True},
        "main_course_associations": main_results.set_index("outcome")[
            ["estimate", "ci_low_hc3", "ci_high_hc3", "p_wild_webb"]
        ].to_dict(orient="index"),
        "calibration_contrast": calibration_row,
        "objective_equivalence": equivalence,
        "objective_definition_sensitivity": objective_definitions[
            ["outcome", "predictor", "estimate", "ci_low_hc3", "ci_high_hc3", "p_wild_webb", "ceiling_share"]
        ].to_dict(orient="records"),
        "rights_capability_joint": component_results.loc[
            (component_results["sample"].eq("strict_n806"))
            & (component_results["component"].eq("joint_three_component"))
        ].iloc[0].to_dict(),
        "aipw_note": "AIPW is a model-based robustness check and does not repair unmeasured confounding.",
    }
    (TABLES / "model_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
