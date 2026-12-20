"""Shared schema and helpers for the digital rule-of-law survey analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_CLEAN = ROOT / "data_clean"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
OUTPUTS = ROOT / "outputs"


def _seq(prefix: str, n: int) -> list[str]:
    return [f"{prefix}_{i}" for i in range(1, n + 1)]


COLUMN_NAMES = [
    "response_no",
    "submitted_at_raw",
    "duration_raw",
    "source",
    "source_detail",
    "ip_raw",
    "enumerator_id",
    "gender",
    "ethnicity",
    "political_status",
    "hukou_type",
    "degree_level",
    "grade",
    "origin_region",
    "discipline",
    "course_exposure",
    "university_tier",
    "university_type",
    "q13_only_child",
    "q13_left_behind",
    "q13_graduating",
    "q13_law_student",
    "q13_legal_internship",
    "q13_legal_volunteer",
    "q13_rights_group",
    "q13_none",
    *_seq("q14_attitude", 8),
    *_seq("q15_subjective_knowledge", 8),
    "q16_source_school",
    "q16_source_platform",
    "q16_source_campaign",
    "q16_source_news",
    "q16_source_family_peers",
    "q16_source_books_articles",
    "q17_priority_legal_knowledge",
    "q17_priority_law_abiding",
    "q17_priority_critical_reflection",
    "q17_priority_rights_participation",
    "q17_priority_traditional_culture",
    "q18_factor_legal_system",
    "q18_factor_citizen_literacy",
    "q18_factor_algorithm_platform_governance",
    "q18_factor_education",
    "q18_factor_technology_law_integration",
    "q18_factor_traditional_culture",
    "q18_factor_other",
    "q19_traditional_culture_value",
    "q20_algorithm_power_view",
    "q21_bigdata_rights",
    "q22_pipl_principle",
    "q23_unauthorized_sharing",
    "q24_ai_copyright",
    "q25_deepfake_civil",
    "q25_deepfake_admin",
    "q25_deepfake_criminal",
    "q25_deepfake_no_liability",
    "q26_algorithm_switch_right",
    "q27_read_pipl",
    "q27_read_data_security_law",
    "q27_read_algorithm_ai",
    "q27_traditional_culture_digital",
    "q27_none",
    "q28_rights_response",
    *_seq("q29_protective_behavior", 5),
    "q30_algorithm_bias_reflection",
    "q30_ai_ethics_reflection",
    "q30_attention_check",
    "q30_unfair_terms_attention",
    "q30_rule_improvement_participation",
    *_seq("q31_activity", 4),
    "q32_ai_output_verification",
    "q33_platform_feedback",
    "q34_peer_unverified_forwarding",
    "q34_peer_cyberbullying",
    "q34_peer_vpn",
    "q34_peer_unattributed_ai_homework",
    "q34_peer_extreme_speech",
    "q34_peer_none",
    "q35_policy_attention",
    "q36_knowledge_action_gap",
    "q37_self_rating",
    "q38_deficit_legal_knowledge",
    "q38_deficit_value_commitment",
    "q38_deficit_law_abiding",
    "q38_deficit_critical_reflection",
    "q38_deficit_rights_capacity",
    "q38_deficit_traditional_culture",
    "q38_deficit_other",
    "q39_peer_problem_legal_knowledge",
    "q39_peer_problem_platform_alertness",
    "q39_peer_problem_misconduct",
    "q39_peer_problem_rights_awareness",
    "q39_peer_problem_technology_dependence",
    "q39_peer_problem_traditional_culture",
    "q39_peer_problem_other",
    *_seq("q40_education_satisfaction", 7),
    "q41_problem_outdated_content",
    "q41_problem_single_format",
    "q41_problem_teacher_frontier_knowledge",
    "q41_problem_school_priority",
    "q41_problem_student_interest",
    "q41_problem_collaboration",
    "q41_problem_traditional_culture",
    "q41_problem_other",
    *_seq("q42_perceived_influence", 6),
    "q43_textbook_adequacy",
    *_seq("q44_teacher_evaluation", 4),
    "q45_improve_real_life_link",
    "q45_improve_ai_content",
    "q45_improve_interaction",
    "q45_improve_practice",
    "q45_improve_interest",
    "q45_improve_digital_media",
    "q45_improve_case_teaching",
    "q45_improve_other",
    *_seq("q46_governance_optimism", 4),
    "q47_expect_ai_frontier",
    "q47_expect_experiential_teaching",
    "q47_expect_vr_short_video",
    "q47_expect_dedicated_course",
    "q47_expect_rights_service",
    "q47_expect_platform_cases",
    "q47_expect_traditional_culture",
    "q47_expect_other",
    "q48_dedicated_course_need",
    "q49_need_legal_knowledge",
    "q49_need_value_commitment",
    "q49_need_law_abiding",
    "q49_need_critical_reflection",
    "q49_need_rights_participation",
    "q49_need_traditional_culture",
    "q49_need_other",
    "q50_expect_rule_of_law_culture",
    "q50_expect_law_abiding_norm",
    "q50_expect_public_legal_services",
    "q50_expect_algorithm_transparency",
    "q50_expect_vulnerable_groups",
    "q50_expect_other",
    "q51_expect_curriculum_system",
    "q51_expect_teacher_training",
    "q51_expect_practice_base",
    "q51_expect_platform_collaboration",
    "q51_expect_student_evaluation",
    "q51_expect_other",
    "q52_open_suggestion_raw",
]

assert len(COLUMN_NAMES) == 183, len(COLUMN_NAMES)


VALUE_LABELS: dict[str, dict[int, str]] = {
    "gender": {1: "男", 2: "女"},
    "ethnicity": {1: "汉族", 2: "其他少数民族"},
    "political_status": {1: "中共党员/预备党员", 2: "共青团员", 3: "民主党派成员", 4: "群众"},
    "hukou_type": {1: "农业户口", 2: "非农户口", 3: "居民户口", 4: "不清楚"},
    "degree_level": {1: "本科生", 2: "硕士研究生", 3: "博士研究生", 4: "专科生"},
    "grade": {1: "一年级", 2: "二年级", 3: "三年级", 4: "四年级", 5: "五年级", 6: "延期毕业"},
    "origin_region": {1: "华东", 2: "华南", 3: "华中", 4: "华北", 5: "西北", 6: "西南", 7: "东北", 8: "港澳台", 9: "留学生"},
    "discipline": {1: "哲学", 2: "经济学", 3: "法学", 4: "教育学", 5: "文学", 6: "历史学", 7: "理学", 8: "工学", 9: "农学", 10: "医学", 11: "军事学", 12: "管理学", 13: "艺术学"},
    "course_exposure": {1: "修过课程或参加过讲座", 2: "未修过/未参加"},
    "university_tier": {1: "985院校", 2: "211院校（非985）", 3: "双一流（非985/211）", 4: "普通本科", 5: "高职/专科", 6: "其他"},
    "university_type": {1: "综合类", 2: "理工类", 3: "师范类", 4: "医药类", 5: "财经政法类", 6: "艺术体育类", 7: "其他"},
    "q20_algorithm_power_view": {1: "算法中立，不存在权力问题", 2: "存在权力但用户可自主对抗", 3: "权力强大，需法律规制", 4: "说不清楚"},
    "q21_bigdata_rights": {1: "知情权", 2: "自主选择权", 3: "公平交易权", 4: "以上都是"},
    "q22_pipl_principle": {1: "随意收集", 2: "告知并征得同意", 3: "只要不公开", 4: "完全禁止"},
    "q23_unauthorized_sharing": {1: "合法，可自由使用", 2: "违法，违反个人信息保护法", 3: "合法，只要无经济损失", 4: "不确定"},
    "q24_ai_copyright": {1: "完全属于使用者原创", 2: "可能涉及版权归属，需谨慎", 3: "没有法律风险", 4: "学校一定允许"},
    "q26_algorithm_switch_right": {1: "了解且知道如何操作", 2: "听说过但不了解具体内容", 3: "完全不了解"},
    "q28_rights_response": {1: "直接交涉", 2: "平台投诉举报", 3: "法律咨询/援助", 4: "报警或起诉", 5: "忍气吞声", 6: "网络曝光/人肉", 7: "其他"},
    "q33_platform_feedback": {1: "多次", 2: "一两次", 3: "没有但想过", 4: "没有也没想过"},
    "q35_policy_attention": {1: "经常", 2: "偶尔", 3: "很少", 4: "从不"},
    "q36_knowledge_action_gap": {1: "完全一致", 2: "基本一致", 3: "较大差距", 4: "很大差距"},
}


LIKERT_MATRIX_COLS = [
    *_seq("q14_attitude", 8),
    *_seq("q15_subjective_knowledge", 8),
    *_seq("q29_protective_behavior", 5),
    "q30_algorithm_bias_reflection",
    "q30_ai_ethics_reflection",
    "q30_unfair_terms_attention",
    "q30_rule_improvement_participation",
    *_seq("q40_education_satisfaction", 7),
    *_seq("q42_perceived_influence", 6),
    *_seq("q44_teacher_evaluation", 4),
    *_seq("q46_governance_optimism", 4),
]
assert len(LIKERT_MATRIX_COLS) == 46


SCALE_ITEMS = {
    "normative_value": ["q14_attitude_1", "q14_attitude_2", "q14_attitude_5", "q14_attitude_6", "q14_attitude_7"],
    "platform_regulation_opposition": ["q14_attitude_3", "q14_attitude_4"],
    "subjective_knowledge": _seq("q15_subjective_knowledge", 8),
    "protective_behavior": _seq("q29_protective_behavior", 5),
    "critical_participation": ["q30_algorithm_bias_reflection", "q30_ai_ethics_reflection", "q30_unfair_terms_attention", "q30_rule_improvement_participation"],
    "critical_reflection": ["q30_algorithm_bias_reflection", "q30_ai_ethics_reflection"],
    "rule_participation": ["q30_unfair_terms_attention", "q30_rule_improvement_participation"],
    "activity_participation": _seq("q31_activity", 4),
    "education_satisfaction": _seq("q40_education_satisfaction", 7),
    "teacher_evaluation": _seq("q44_teacher_evaluation", 4),
    "governance_optimism": _seq("q46_governance_optimism", 4),
}


def cronbach_alpha(frame: pd.DataFrame) -> float:
    """Cronbach's alpha, using complete rows and sample variances."""
    x = frame.dropna().astype(float).to_numpy()
    k = x.shape[1]
    if k < 2 or x.shape[0] < 3:
        return np.nan
    total = x.sum(axis=1)
    denom = np.var(total, ddof=1)
    if denom == 0:
        return np.nan
    return float(k / (k - 1) * (1 - np.var(x, axis=0, ddof=1).sum() / denom))


def zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    return (s - s.mean()) / s.std(ddof=1)


def ensure_dirs(paths: Iterable[Path] | None = None) -> None:
    for path in paths or (DATA_CLEAN, TABLES, FIGURES, OUTPUTS):
        path.mkdir(parents=True, exist_ok=True)

