"""Audit, de-identify, recode, and export the survey microdata.

The original XLSX remains unchanged. Exact IP addresses, second-level timestamps,
enumerator names, and raw open-text responses are never written to clean outputs.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import (
    COLUMN_NAMES,
    DATA_CLEAN,
    LIKERT_MATRIX_COLS,
    ROOT,
    SCALE_ITEMS,
    VALUE_LABELS,
    ensure_dirs,
)


DECLINE_TEXT = {
    "", "(空)", "无", "没有", "暂无", "没", "no", "NO", "No", "无。", "没有。", "暂无。",
    "没什么", "暂时没有", "暂时没有。", "无建议", "无建议。", "不知道", "不清楚",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_sources() -> tuple[Path, Path]:
    xlsx = list(ROOT.glob("372658699_*问卷_*.xlsx"))
    docx = list(ROOT.glob("372658699_statics.docx"))
    if len(xlsx) != 1 or len(docx) != 1:
        raise RuntimeError(f"Expected one source XLSX and DOCX; found {xlsx!r}, {docx!r}")
    return xlsx[0], docx[0]


def reverse_1_to_5(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return 6 - frame[cols].astype(float)


def longest_run(values: np.ndarray) -> int:
    if len(values) == 0:
        return 0
    best = run = 1
    for a, b in zip(values[:-1], values[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return int(best)


def build_codebook(original_headers: list[str]) -> pd.DataFrame:
    rows = []
    for i, (name, header) in enumerate(zip(COLUMN_NAMES, original_headers)):
        if name in {"ip_raw", "submitted_at_raw", "q52_open_suggestion_raw"}:
            privacy = "direct/quasi identifier; removed from clean outputs"
        elif name in {"political_status", "ethnicity", "q34_peer_vpn"}:
            privacy = "sensitive; restricted microdata"
        else:
            privacy = "restricted microdata"
        rows.append({
            "column_index_0based": i,
            "variable": name,
            "original_question": header,
            "value_labels": json.dumps(VALUE_LABELS.get(name, {}), ensure_ascii=False),
            "privacy_class": privacy,
        })
    return pd.DataFrame(rows)


def main() -> None:
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    ensure_dirs([DATA_CLEAN])
    xlsx_path, docx_path = find_sources()

    # Crucial: literal "N/A" means a platform source detail, not a missing value.
    raw = pd.read_excel(xlsx_path, sheet_name=0, keep_default_na=False, dtype=object)
    if raw.shape != (974, 183):
        raise AssertionError(f"Unexpected source shape: {raw.shape}")
    original_headers = list(raw.columns)
    raw.columns = COLUMN_NAMES

    # All closed-response fields should be integer-coded.
    closed_cols = COLUMN_NAMES[6:-1]
    for col in closed_cols:
        raw[col] = pd.to_numeric(raw[col], errors="raise").astype("int16")

    submitted = pd.to_datetime(raw["submitted_at_raw"], errors="raise")
    duration = pd.to_numeric(raw["duration_raw"].astype(str).str.extract(r"(\d+)", expand=False), errors="raise").astype("int32")
    ip_counts = raw["ip_raw"].astype(str).value_counts()
    response_hash = raw[closed_cols].astype(str).agg("|".join, axis=1)

    matrix = raw[LIKERT_MATRIX_COLS].astype(float)
    matrix_nunique = matrix.nunique(axis=1)
    matrix_sd = matrix.std(axis=1)
    matrix_longstring = matrix.apply(lambda r: longest_run(r.to_numpy()), axis=1)

    audit = pd.DataFrame(index=raw.index)
    audit["participant_id"] = [f"R{i:04d}" for i in range(1, len(raw) + 1)]
    audit["attention_pass"] = raw["q30_attention_check"].eq(3)
    audit["speed_pass_120s"] = duration.ge(120)
    audit["nonstraight_pass"] = matrix_nunique.gt(1)
    audit["strict_valid"] = audit[["attention_pass", "speed_pass_120s", "nonstraight_pass"]].all(axis=1)
    audit["attention_only_valid"] = audit["attention_pass"]
    audit["duration_sec"] = duration
    audit["matrix_unique_values"] = matrix_nunique.astype("int16")
    audit["matrix_sd"] = matrix_sd
    audit["matrix_longstring"] = matrix_longstring.astype("int16")
    audit["shared_ip"] = raw["ip_raw"].astype(str).map(ip_counts).gt(1)
    audit["same_second_submission"] = submitted.duplicated(keep=False)
    audit["exact_response_duplicate"] = response_hash.duplicated(keep=False)
    audit["q25_liability_contradiction"] = raw["q25_deepfake_no_liability"].eq(1) & raw[["q25_deepfake_civil", "q25_deepfake_admin", "q25_deepfake_criminal"]].any(axis=1)
    audit["law_major_measure_disagreement"] = raw["discipline"].eq(3).ne(raw["q13_law_student"].eq(1))
    audit["early_undergrad_claims_graduating"] = raw["degree_level"].eq(1) & raw["grade"].isin([1, 2]) & raw["q13_graduating"].eq(1)
    audit["degree_tier_soft_conflict"] = (raw["degree_level"].eq(4) & raw["university_tier"].eq(1)) | (raw["degree_level"].isin([2, 3]) & raw["university_tier"].eq(5))

    clean = pd.DataFrame(index=raw.index)
    clean["participant_id"] = audit["participant_id"]
    clean["submission_date"] = submitted.dt.strftime("%Y-%m-%d")
    clean["submission_period"] = pd.cut(
        submitted.dt.hour,
        bins=[-1, 5, 11, 17, 23],
        labels=["night", "morning", "afternoon", "evening"],
    ).astype(str)
    clean["duration_sec"] = duration
    clean["source"] = raw["source"].astype(str)
    clean[closed_cols] = raw[closed_cols]
    clean = pd.concat([clean, audit.drop(columns=["participant_id", "duration_sec"])], axis=1)

    # Recode all reflective scores so larger values consistently mean more of the construct.
    for col in SCALE_ITEMS["normative_value"]:
        clean[f"r_{col}"] = 6 - clean[col]
    # The two negatively worded Q14 items already run from problematic agreement (1) to opposition (5).
    for col in SCALE_ITEMS["platform_regulation_opposition"]:
        clean[f"r_{col}"] = clean[col]
    clean["normative_value_score"] = clean[[f"r_{c}" for c in SCALE_ITEMS["normative_value"]]].mean(axis=1)
    clean["platform_regulation_opposition_score"] = clean[[f"r_{c}" for c in SCALE_ITEMS["platform_regulation_opposition"]]].mean(axis=1)
    clean["institutional_efficacy_score"] = 6 - clean["q14_attitude_8"]

    for scale in ["subjective_knowledge", "protective_behavior", "critical_participation", "critical_reflection", "rule_participation", "education_satisfaction", "teacher_evaluation", "governance_optimism"]:
        items = SCALE_ITEMS[scale]
        recoded = reverse_1_to_5(clean, items)
        for c in items:
            clean[f"r_{c}"] = recoded[c]
        clean[f"{scale}_score"] = recoded.mean(axis=1)

    activity = 4 - clean[SCALE_ITEMS["activity_participation"]].astype(float)
    for c in SCALE_ITEMS["activity_participation"]:
        clean[f"r_{c}"] = activity[c]
    clean["activity_participation_score"] = activity.mean(axis=1)

    # Objective quiz: five equally weighted domains. Q25 receives one domain weight,
    # avoiding fourfold overweighting of the deepfake question.
    clean["obj_q21_correct"] = clean["q21_bigdata_rights"].eq(4).astype("int8")
    clean["obj_q22_correct"] = clean["q22_pipl_principle"].eq(2).astype("int8")
    clean["obj_q23_correct"] = clean["q23_unauthorized_sharing"].eq(2).astype("int8")
    clean["obj_q24_correct"] = clean["q24_ai_copyright"].eq(2).astype("int8")
    clean["obj_q25_accuracy"] = (
        clean["q25_deepfake_civil"]
        + clean["q25_deepfake_admin"]
        + clean["q25_deepfake_criminal"]
        + (1 - clean["q25_deepfake_no_liability"])
    ) / 4
    clean["objective_knowledge_score"] = clean[["obj_q21_correct", "obj_q22_correct", "obj_q23_correct", "obj_q24_correct", "obj_q25_accuracy"]].mean(axis=1)
    # Conservative core excludes Q21/Q25, whose legal framing is more context
    # dependent. It is used as a definition sensitivity because it has a strong
    # ceiling and is not a validated psychometric scale either.
    clean["objective_core_3_score"] = clean[["obj_q22_correct", "obj_q23_correct", "obj_q24_correct"]].mean(axis=1)
    clean["objective_fact_score_8"] = (
        clean["obj_q21_correct"]
        + clean["obj_q22_correct"]
        + clean["obj_q23_correct"]
        + clean["obj_q24_correct"]
        + clean["q25_deepfake_civil"]
        + clean["q25_deepfake_admin"]
        + clean["q25_deepfake_criminal"]
        + (1 - clean["q25_deepfake_no_liability"])
    ) / 8
    clean["algorithm_procedural_awareness"] = clean["q26_algorithm_switch_right"].map({1: 1.0, 2: 0.5, 3: 0.0})

    clean["ai_verification_score"] = 6 - clean["q32_ai_output_verification"]
    clean["platform_feedback_score"] = 5 - clean["q33_platform_feedback"]
    clean["policy_attention_score"] = 5 - clean["q35_policy_attention"]
    clean["knowledge_action_gap_score"] = clean["q36_knowledge_action_gap"].astype(float)
    clean["large_knowledge_action_gap"] = clean["q36_knowledge_action_gap"].isin([3, 4]).astype("int8")
    clean["self_rating_score"] = 6 - clean["q37_self_rating"]
    clean["textbook_adequacy_score"] = clean["q43_textbook_adequacy"].astype(float)
    clean["dedicated_course_need_score"] = 6 - clean["q48_dedicated_course_need"]
    clean["course_exposed"] = clean["course_exposure"].eq(1).astype("int8")

    open_text = raw["q52_open_suggestion_raw"].astype(str).str.strip()
    meaningful = ~open_text.isin(DECLINE_TEXT)
    clean["open_text_meaningful"] = meaningful.astype("int8")
    clean["open_text_length"] = open_text.where(meaningful, "").str.len().astype("int16")

    # No direct identifiers or original free text are exported.
    forbidden = {"ip_raw", "submitted_at_raw", "duration_raw", "source_detail", "q52_open_suggestion_raw", "response_no"}
    if forbidden.intersection(clean.columns):
        raise AssertionError(f"Forbidden fields leaked into clean data: {forbidden.intersection(clean.columns)}")

    strict = clean.loc[clean["strict_valid"]].reset_index(drop=True)
    attention = clean.loc[clean["attention_only_valid"]].reset_index(drop=True)
    if (len(clean), len(attention), len(strict)) != (974, 829, 806):
        raise AssertionError((len(clean), len(attention), len(strict)))

    codebook = build_codebook(original_headers)
    derived_codebook = pd.DataFrame([
        {"variable": "strict_valid", "formula": "attention_pass & speed_pass_120s & nonstraight_pass", "range": "0/1", "higher_means": "included in primary quality sample", "measurement_role": "quality rule"},
        {"variable": "normative_value_score", "formula": "mean(6-Q14_1,2,5,6,7)", "range": "1-5", "higher_means": "stronger normative endorsement", "measurement_role": "reflective scale"},
        {"variable": "platform_regulation_opposition_score", "formula": "mean(Q14_3,Q14_4)", "range": "1-5", "higher_means": "stronger opposition to platform autonomy/price discrimination", "measurement_role": "two-item reflective index"},
        {"variable": "institutional_efficacy_score", "formula": "6-Q14_8", "range": "1-5", "higher_means": "greater belief in current legal efficacy", "measurement_role": "single item"},
        {"variable": "subjective_knowledge_score", "formula": "mean(6-Q15_1..8)", "range": "1-5", "higher_means": "greater self-reported familiarity", "measurement_role": "reflective self-report scale"},
        {"variable": "protective_behavior_score", "formula": "mean(6-Q29_1..5)", "range": "1-5", "higher_means": "more frequent self-reported protection", "measurement_role": "reflective self-report scale"},
        {"variable": "critical_participation_score", "formula": "mean(6-Q30_1,2,4,5); excludes attention item", "range": "1-5", "higher_means": "more frequent reflection/participation", "measurement_role": "reflective composite"},
        {"variable": "critical_reflection_score", "formula": "mean(6-Q30_1,2)", "range": "1-5", "higher_means": "more frequent self-reported reflection", "measurement_role": "two-item reflective index"},
        {"variable": "rule_participation_score", "formula": "mean(6-Q30_4,5)", "range": "1-5", "higher_means": "more frequent rule attention/participation", "measurement_role": "two-item reflective index"},
        {"variable": "activity_participation_score", "formula": "mean(4-Q31_1..4)", "range": "1-3", "higher_means": "more activity participation", "measurement_role": "reflective self-report scale"},
        {"variable": "education_satisfaction_score", "formula": "mean(6-Q40_1..7)", "range": "1-5", "higher_means": "greater education satisfaction", "measurement_role": "reflective evaluation scale"},
        {"variable": "teacher_evaluation_score", "formula": "mean(6-Q44_1..4)", "range": "1-5", "higher_means": "more positive teacher evaluation", "measurement_role": "reflective evaluation scale"},
        {"variable": "governance_optimism_score", "formula": "mean(6-Q46_1..4)", "range": "1-5", "higher_means": "greater governance optimism", "measurement_role": "reflective orientation scale"},
        {"variable": "objective_knowledge_score", "formula": "mean(Q21-key,Q22-key,Q23-key,Q24-key,Q25-key accuracy)", "range": "0-1", "higher_means": "greater agreement with questionnaire scoring key", "measurement_role": "formative scenario short-test; not validated legal knowledge"},
        {"variable": "objective_core_3_score", "formula": "mean(Q22-key,Q23-key,Q24-key)", "range": "0-1", "higher_means": "greater agreement with questionnaire scoring key", "measurement_role": "definition sensitivity; ceiling-limited"},
        {"variable": "objective_fact_score_8", "formula": "mean(8 equally weighted keyed statements in Q21-Q25)", "range": "0-1", "higher_means": "greater agreement with questionnaire scoring key", "measurement_role": "definition sensitivity; not validated"},
        {"variable": "algorithm_procedural_awareness", "formula": "Q26: knows operation=1, heard=.5, unaware=0", "range": "0,.5,1", "higher_means": "greater self-reported awareness of how to disable recommendation", "measurement_role": "single self-report item; not a performance task"},
        {"variable": "platform_feedback_score", "formula": "5-Q33", "range": "1-4", "higher_means": "more reported platform-feedback experience", "measurement_role": "single self-report item"},
        {"variable": "knowledge_action_gap_score", "formula": "Q36", "range": "1-4", "higher_means": "larger self-reported knowledge-action gap", "measurement_role": "single self-report item"},
        {"variable": "self_rating_score", "formula": "6-Q37", "range": "1-5", "higher_means": "more favorable overall self-rating", "measurement_role": "single self-report item"},
        {"variable": "dedicated_course_need_score", "formula": "6-Q48", "range": "1-5", "higher_means": "greater stated need for a dedicated required course/lecture series", "measurement_role": "single item"},
        {"variable": "course_exposed", "formula": "Q10==course or lecture", "range": "0/1", "higher_means": "reported any course/lecture exposure", "measurement_role": "cross-sectional exposure; no timing/dose/content"},
    ])
    sample_flow = pd.DataFrame([
        {"sample": "全部提交", "n": len(clean), "excluded_from_previous": 0},
        {"sample": "通过注意力题", "n": len(attention), "excluded_from_previous": len(clean) - len(attention)},
        {"sample": "严格质量样本", "n": len(strict), "excluded_from_previous": len(attention) - len(strict)},
    ])
    quality_status = {
        "attention_pass": "pass",
        "speed_pass_120s": "pass",
        "nonstraight_pass": "pass",
        "strict_valid": "included",
        "shared_ip": "flag",
        "same_second_submission": "flag",
        "exact_response_duplicate": "flag",
        "q25_liability_contradiction": "flag",
        "law_major_measure_disagreement": "flag",
        "early_undergrad_claims_graduating": "flag",
        "degree_tier_soft_conflict": "flag",
    }
    quality_counts = pd.DataFrame([
        {
            "indicator": c,
            "true_means": quality_status[c],
            "n_true": int(audit[c].sum()),
            "percent_true": float(audit[c].mean() * 100),
        }
        for c in quality_status
    ])
    enumerator_quality = (
        clean.groupby("enumerator_id", as_index=False)
        .agg(
            n=("participant_id", "size"),
            attention_fail_rate=("attention_pass", lambda s: 1 - s.mean()),
            strict_pass_rate=("strict_valid", "mean"),
            median_duration_sec=("duration_sec", "median"),
            all_same_matrix_rate=("nonstraight_pass", lambda s: 1 - s.mean()),
        )
        .sort_values("enumerator_id")
    )
    attention_table = pd.crosstab(clean["enumerator_id"], clean["attention_pass"])
    chi2, p_value, dof, _ = stats.chi2_contingency(attention_table)
    cramers_v = float(np.sqrt(chi2 / (len(clean) * min(attention_table.shape[0] - 1, attention_table.shape[1] - 1))))
    enumerator_quality_summary = {
        "n_enumerator_clusters": int(clean["enumerator_id"].nunique()),
        "attention_fail_rate_min": float(enumerator_quality["attention_fail_rate"].min()),
        "attention_fail_rate_max": float(enumerator_quality["attention_fail_rate"].max()),
        "attention_pass_by_enumerator_chi2": float(chi2),
        "degrees_of_freedom": int(dof),
        "p_value": float(p_value),
        "cramers_v": cramers_v,
        "note": "Enumerator identifiers are pseudonymous collection-cluster IDs; no names are exported.",
    }

    # Restricted, de-identified microdata; do not publish because combinations remain unique.
    clean.to_parquet(DATA_CLEAN / "analysis_all_restricted.parquet", index=False)
    strict.to_parquet(DATA_CLEAN / "analysis_strict_restricted.parquet", index=False)
    with pd.ExcelWriter(DATA_CLEAN / "analysis_restricted.xlsx", engine="openpyxl") as writer:
        strict.to_excel(writer, sheet_name="strict_n806", index=False)
        clean.to_excel(writer, sheet_name="all_flagged_n974", index=False)
        sample_flow.to_excel(writer, sheet_name="sample_flow", index=False)
        quality_counts.to_excel(writer, sheet_name="quality_audit", index=False)
        enumerator_quality.to_excel(writer, sheet_name="enumerator_quality", index=False)
        codebook.to_excel(writer, sheet_name="codebook", index=False)
        derived_codebook.to_excel(writer, sheet_name="derived_codebook", index=False)

    codebook.to_csv(DATA_CLEAN / "variable_codebook.csv", index=False, encoding="utf-8-sig")
    derived_codebook.to_csv(DATA_CLEAN / "derived_variable_codebook.csv", index=False, encoding="utf-8-sig")
    sample_flow.to_csv(DATA_CLEAN / "sample_flow.csv", index=False, encoding="utf-8-sig")
    quality_counts.to_csv(DATA_CLEAN / "quality_audit.csv", index=False, encoding="utf-8-sig")
    enumerator_quality.to_csv(DATA_CLEAN / "enumerator_quality.csv", index=False, encoding="utf-8-sig")
    (DATA_CLEAN / "enumerator_quality_summary.json").write_text(
        json.dumps(enumerator_quality_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    provenance = {
        "source_files": {
            xlsx_path.name: {"sha256": sha256(xlsx_path), "rows": 974, "columns": 183},
            docx_path.name: {"sha256": sha256(docx_path)},
        },
        "cleaning_rule": "attention check == 3 AND duration >= 120 seconds AND 46 substantive Likert responses not all identical",
        "samples": {"all": 974, "attention_only": 829, "strict": 806},
        "direct_identifiers_removed": ["exact IP", "second-level timestamp", "raw open text"],
        "note": "Restricted microdata are de-identified but remain high-dimensional and must not be publicly released.",
    }
    (DATA_CLEAN / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = f"""# 清洗数据说明

本目录由 `analysis/00_clean_data.py` 从原始问卷生成，原文件未被修改。

- 全样本：974
- 仅通过注意力题：829
- 严格质量样本：806
- 严格规则：注意力题正确、作答时长不少于120秒、46个实质Likert题不全同值。

`analysis_restricted.xlsx`、两个 Parquet 文件均为**受限微观数据**。虽然已经移除精确IP、秒级时间戳和原始开放文本，但人口学组合仍高度唯一，不可作为公开附件发布。公开共享应限于汇总表、图形和经过小单元抑制的结果。

主要文件：

- `analysis_restricted.xlsx`：严格样本、全样本质量标记、流程、审计与代码本。
- `analysis_strict_restricted.parquet`：主分析样本。
- `analysis_all_restricted.parquet`：敏感性分析样本。
- `variable_codebook.csv`：变量名与原始题目对应。
- `provenance.json`：来源哈希与清洗规则。
"""
    (DATA_CLEAN / "README.md").write_text(readme, encoding="utf-8")

    summary = {
        "raw_n": len(clean),
        "attention_n": len(attention),
        "strict_n": len(strict),
        "duration_median": float(duration.median()),
        "duration_q1": float(duration.quantile(0.25)),
        "duration_q3": float(duration.quantile(0.75)),
        "meaningful_open_text": int(meaningful.sum()),
        "exact_duplicates": int(audit["exact_response_duplicate"].sum()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
