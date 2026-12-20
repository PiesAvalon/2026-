"""Measurement audit and preregistration-like descriptive discovery layer.

Outputs are descriptive/exploratory. The objective quiz is treated as a
formative domain index, not a reflective psychometric scale.
"""

from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from semopy import Model, calc_stats
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

from common import DATA_CLEAN, SCALE_ITEMS, TABLES, cronbach_alpha, ensure_dirs


SEED = 20260804


def omega_one_factor(frame: pd.DataFrame) -> float:
    """Approximate McDonald's omega from a one-factor ML model."""
    x = frame.dropna().astype(float)
    if x.shape[1] < 3:
        return np.nan
    z = StandardScaler().fit_transform(x)
    model = FactorAnalysis(n_components=1, random_state=SEED).fit(z)
    loadings = model.components_.ravel()
    # Factor sign is arbitrary; orient all loadings toward the item sum.
    if loadings.sum() < 0:
        loadings = -loadings
    uniqueness = model.noise_variance_
    return float(loadings.sum() ** 2 / (loadings.sum() ** 2 + uniqueness.sum()))


def cluster_bootstrap_spearman(
    frame: pd.DataFrame,
    x: str,
    y: str,
    cluster: str = "enumerator_id",
    reps: int = 3000,
    seed: int = SEED,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    groups = [g for _, g in frame.groupby(cluster, sort=True)]
    estimates: list[float] = []
    for _ in range(reps):
        sampled = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        boot = pd.concat(sampled, ignore_index=True)
        rho = stats.spearmanr(boot[x], boot[y], nan_policy="omit").statistic
        if np.isfinite(rho):
            estimates.append(float(rho))
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def fit_cfa(data: pd.DataFrame, description: str, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = Model(description)
    # DWLS is a better limited-information approximation than ordinary ML for
    # these five-category ordinal items. semopy does not implement full WLSMV,
    # so the manuscript reports this estimator limitation explicitly.
    model.fit(data, obj="DWLS")
    fit = calc_stats(model).T.reset_index(names="model")
    fit.insert(0, "specification", label)
    fit.insert(1, "estimator", "DWLS (ordinal-score approximation)")
    observed = model.vars["observed"]
    implied_cov = model.calc_sigma()[0]
    sample_cov = data[observed].cov().to_numpy()
    implied_sd = np.sqrt(np.diag(implied_cov))
    sample_sd = np.sqrt(np.diag(sample_cov))
    implied_cor = implied_cov / np.outer(implied_sd, implied_sd)
    sample_cor = sample_cov / np.outer(sample_sd, sample_sd)
    tri = np.triu_indices_from(sample_cor, k=1)
    srmr = float(np.sqrt(np.mean((sample_cor[tri] - implied_cor[tri]) ** 2)))
    fit["SRMR_manual"] = srmr
    loadings = model.inspect(std_est=True)
    loadings.insert(0, "specification", label)
    return fit, loadings


def pct(mask: pd.Series) -> float:
    return float(mask.mean() * 100)


def main() -> None:
    ensure_dirs([TABLES])
    full = pd.read_parquet(DATA_CLEAN / "analysis_all_restricted.parquet")
    strict = pd.read_parquet(DATA_CLEAN / "analysis_strict_restricted.parquet")

    recoded_items = {
        scale: [f"r_{c}" for c in items]
        for scale, items in SCALE_ITEMS.items()
        if scale not in {"activity_participation"}
    }
    recoded_items["activity_participation"] = [f"r_{c}" for c in SCALE_ITEMS["activity_participation"]]

    # Reliability under the two main quality regimes.
    reliability_rows = []
    for sample_name, frame in [("strict_n806", strict), ("full_n974", full)]:
        for scale in [
            "normative_value", "platform_regulation_opposition", "subjective_knowledge",
            "protective_behavior", "critical_participation", "critical_reflection",
            "rule_participation", "activity_participation", "education_satisfaction",
            "teacher_evaluation", "governance_optimism",
        ]:
            items = recoded_items[scale]
            values = frame[items]
            reliability_rows.append({
                "sample": sample_name,
                "scale": scale,
                "items": len(items),
                "n": len(frame),
                "mean": values.mean(axis=1).mean(),
                "sd": values.mean(axis=1).std(ddof=1),
                "cronbach_alpha": cronbach_alpha(values),
                "omega_total_1factor": omega_one_factor(values),
            })
    reliability = pd.DataFrame(reliability_rows)
    reliability.to_csv(TABLES / "measurement_reliability.csv", index=False, encoding="utf-8-sig")

    # The five-factor model preserves conceptually distinct forms of literacy.
    cfa_factors = {
        "Normative": recoded_items["normative_value"],
        "SubjectiveKnowledge": recoded_items["subjective_knowledge"],
        "Protective": recoded_items["protective_behavior"],
        "CriticalParticipation": recoded_items["critical_participation"],
        "EducationEvaluation": recoded_items["education_satisfaction"],
    }
    cfa_cols = sum(cfa_factors.values(), [])
    cfa_data = strict[cfa_cols].astype(float).copy()
    multi_desc = "\n".join(f"{factor} =~ " + " + ".join(items) for factor, items in cfa_factors.items())
    one_desc = "General =~ " + " + ".join(cfa_cols)
    cfa_fit_frames = []
    cfa_loading_frames = []
    for label, desc in [("five_factor", multi_desc), ("one_factor", one_desc)]:
        try:
            fit, loadings = fit_cfa(cfa_data, desc, label)
            cfa_fit_frames.append(fit)
            cfa_loading_frames.append(loadings)
        except Exception as exc:  # preserve a transparent failure artifact
            cfa_fit_frames.append(pd.DataFrame([{"specification": label, "error": repr(exc)}]))
    pd.concat(cfa_fit_frames, ignore_index=True).to_csv(TABLES / "cfa_model_fit.csv", index=False, encoding="utf-8-sig")
    if cfa_loading_frames:
        pd.concat(cfa_loading_frames, ignore_index=True).to_csv(TABLES / "cfa_standardized_parameters.csv", index=False, encoding="utf-8-sig")

    # Objective quiz is formative: report difficulty and corrected item-total association.
    objective_components = ["obj_q21_correct", "obj_q22_correct", "obj_q23_correct", "obj_q24_correct", "obj_q25_accuracy"]
    objective_rows = []
    for col in objective_components:
        remainder = strict[[c for c in objective_components if c != col]].mean(axis=1)
        rho, pvalue = stats.spearmanr(strict[col], remainder)
        objective_rows.append({
            "component": col,
            "mean_accuracy": strict[col].mean(),
            "sd": strict[col].std(ddof=1),
            "corrected_spearman": rho,
            "p_value": pvalue,
        })
    pd.DataFrame(objective_rows).to_csv(TABLES / "objective_quiz_item_audit.csv", index=False, encoding="utf-8-sig")

    key_vars = [
        "normative_value_score", "platform_regulation_opposition_score",
        "institutional_efficacy_score", "subjective_knowledge_score",
        "objective_knowledge_score", "algorithm_procedural_awareness",
        "protective_behavior_score", "critical_participation_score",
        "activity_participation_score", "platform_feedback_score",
        "knowledge_action_gap_score", "self_rating_score",
        "education_satisfaction_score", "teacher_evaluation_score",
        "governance_optimism_score",
    ]
    corr = strict[key_vars].corr(method="spearman")
    corr.to_csv(TABLES / "spearman_correlations.csv", encoding="utf-8-sig")

    primary_pairs = [
        ("subjective_knowledge_score", "objective_knowledge_score"),
        ("self_rating_score", "objective_knowledge_score"),
        ("subjective_knowledge_score", "protective_behavior_score"),
        ("normative_value_score", "protective_behavior_score"),
        ("platform_regulation_opposition_score", "critical_participation_score"),
    ]
    primary_rows = []
    for i, (x, y) in enumerate(primary_pairs):
        result = stats.spearmanr(strict[x], strict[y])
        low, high = cluster_bootstrap_spearman(strict, x, y, seed=SEED + i)
        primary_rows.append({
            "x": x,
            "y": y,
            "rho": result.statistic,
            "p_value": result.pvalue,
            "cluster_boot_ci_low": low,
            "cluster_boot_ci_high": high,
            "clusters": strict["enumerator_id"].nunique(),
        })
    pd.DataFrame(primary_rows).to_csv(TABLES / "primary_correlations.csv", index=False, encoding="utf-8-sig")

    # Rights recognition -> operational knowledge -> civic action funnel.
    algorithm_right_support = strict["q14_attitude_2"].isin([1, 2])
    algorithm_knows_operation = strict["q26_algorithm_switch_right"].eq(1)
    ever_feedback = strict["q33_platform_feedback"].isin([1, 2])
    privacy_priority = strict["q14_attitude_7"].isin([1, 2])
    privacy_policy_reading = strict["q29_protective_behavior_1"].isin([1, 2])
    self_good = strict["q37_self_rating"].isin([1, 2])
    self_knowledge_deficit = strict["q38_deficit_legal_knowledge"].eq(1)
    traditional_endorse = strict["q19_traditional_culture_value"].isin([1, 2])
    direct_course_support = strict["q48_dedicated_course_need"].isin([1, 2])
    dedicated_course_priority = strict["q47_expect_dedicated_course"].eq(1)

    finding_rows = [
        {"finding": "算法权利获得规范认同", "denominator": "all_strict", "n_denominator": len(strict), "percent": pct(algorithm_right_support)},
        {"finding": "知道如何关闭算法推荐", "denominator": "all_strict", "n_denominator": len(strict), "percent": pct(algorithm_knows_operation)},
        {"finding": "权利认同者中知道如何关闭", "denominator": "algorithm_right_supporters", "n_denominator": int(algorithm_right_support.sum()), "percent": pct(algorithm_knows_operation[algorithm_right_support])},
        {"finding": "权利认同者中同时会操作且有反馈经历", "denominator": "algorithm_right_supporters", "n_denominator": int(algorithm_right_support.sum()), "percent": pct((algorithm_knows_operation & ever_feedback)[algorithm_right_support])},
        {"finding": "隐私优先获得认同", "denominator": "all_strict", "n_denominator": len(strict), "percent": pct(privacy_priority)},
        {"finding": "总是或经常阅读隐私政策", "denominator": "all_strict", "n_denominator": len(strict), "percent": pct(privacy_policy_reading)},
        {"finding": "自评素养较好", "denominator": "all_strict", "n_denominator": len(strict), "percent": pct(self_good)},
        {"finding": "同时承认法律知识不足", "denominator": "self_rated_good", "n_denominator": int(self_good.sum()), "percent": pct(self_knowledge_deficit[self_good])},
        {"finding": "认同传统法律文化仍有价值", "denominator": "all_strict", "n_denominator": len(strict), "percent": pct(traditional_endorse)},
        {"finding": "传统文化认同者将其列为核心能力", "denominator": "traditional_endorsers", "n_denominator": int(traditional_endorse.sum()), "percent": pct(strict.loc[traditional_endorse, "q17_priority_traditional_culture"].eq(1))},
        {"finding": "传统文化认同者将其列为治理前三因素", "denominator": "traditional_endorsers", "n_denominator": int(traditional_endorse.sum()), "percent": pct(strict.loc[traditional_endorse, "q18_factor_traditional_culture"].eq(1))},
        {"finding": "直接提问时支持专门课程/讲座", "denominator": "all_strict", "n_denominator": len(strict), "percent": pct(direct_course_support)},
        {"finding": "直接支持者在教育期盼多选中仍选专门课程", "denominator": "direct_course_supporters", "n_denominator": int(direct_course_support.sum()), "percent": pct(dedicated_course_priority[direct_course_support])},
    ]
    top_findings = pd.DataFrame(finding_rows)
    top_findings.to_csv(TABLES / "descriptive_paradoxes.csv", index=False, encoding="utf-8-sig")

    # Paired framing contrasts. The items are not identical, so tests are descriptive diagnostics.
    framing = pd.DataFrame([
        {
            "contrast": "dedicated_course_direct_vs_priority",
            "direct_yes_pct": pct(direct_course_support),
            "priority_yes_pct": pct(dedicated_course_priority),
            "both_yes_pct": pct(direct_course_support & dedicated_course_priority),
            "direct_yes_priority_no_n": int((direct_course_support & ~dedicated_course_priority).sum()),
            "direct_no_priority_yes_n": int((~direct_course_support & dedicated_course_priority).sum()),
            "mcnemar_exact_p": stats.binomtest(
                int((direct_course_support & ~dedicated_course_priority).sum()),
                n=int((direct_course_support ^ dedicated_course_priority).sum()),
                p=0.5,
            ).pvalue,
        }
    ])
    framing.to_csv(TABLES / "framing_contrasts.csv", index=False, encoding="utf-8-sig")

    # Information-channel profiles: four mutually exclusive source combinations.
    school = strict["q16_source_school"].eq(1)
    platform = strict["q16_source_platform"].eq(1)
    strict = strict.assign(
        source_profile=np.select(
            [school & platform, school & ~platform, ~school & platform],
            ["both", "school_only", "platform_only"],
            default="neither",
        )
    )
    channel = strict.groupby("source_profile")[[
        "subjective_knowledge_score", "objective_knowledge_score",
        "normative_value_score", "protective_behavior_score",
        "critical_participation_score", "knowledge_action_gap_score",
    ]].agg(["mean", "std", "count"])
    channel.to_csv(TABLES / "information_channel_profiles.csv", encoding="utf-8-sig")

    # How much quality screening moves substantive estimates.
    outcome_cols = [
        "subjective_knowledge_score", "objective_knowledge_score",
        "normative_value_score", "platform_regulation_opposition_score",
        "protective_behavior_score", "critical_participation_score",
        "education_satisfaction_score", "teacher_evaluation_score",
        "governance_optimism_score",
    ]
    quality_shift = pd.DataFrame({
        "variable": outcome_cols,
        "full_mean": [full[c].mean() for c in outcome_cols],
        "strict_mean": [strict[c].mean() for c in outcome_cols],
    })
    quality_shift["strict_minus_full"] = quality_shift["strict_mean"] - quality_shift["full_mean"]
    quality_shift.to_csv(TABLES / "quality_screening_shift.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_strict": len(strict),
        "subjective_objective_spearman": float(stats.spearmanr(strict["subjective_knowledge_score"], strict["objective_knowledge_score"]).statistic),
        "algorithm_right_support_pct": pct(algorithm_right_support),
        "algorithm_knows_operation_pct": pct(algorithm_knows_operation),
        "privacy_priority_pct": pct(privacy_priority),
        "privacy_policy_reading_pct": pct(privacy_policy_reading),
        "traditional_endorse_pct": pct(traditional_endorse),
        "direct_course_support_pct": pct(direct_course_support),
        "dedicated_course_priority_pct": pct(dedicated_course_priority),
        "measurement_note": "Likert CFA used DWLS on ordinal scores as an exploratory approximation (not full WLSMV); objective quiz is formative and ceiling-limited.",
    }
    (TABLES / "descriptive_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
