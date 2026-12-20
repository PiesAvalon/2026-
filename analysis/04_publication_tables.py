"""Assemble publication-facing tables from reproducible analysis outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA_CLEAN, ROOT, TABLES


OUT = ROOT / "publication_tables"

LABELS = {
    "subjective_knowledge_score": "主观知识熟悉度",
    "objective_knowledge_score": "预设计分键法律情境短题",
    "algorithm_procedural_awareness": "自报算法关闭操作认知",
    "normative_value_score": "规范价值认同",
    "platform_regulation_opposition_score": "反对平台放任",
    "protective_behavior_score": "自报保护行为",
    "critical_participation_score": "批判参与复合题块",
    "platform_feedback_score": "自报平台反馈",
    "knowledge_action_gap_score": "自报知行差距（高=差距大）",
    "governance_optimism_score": "数字法治治理乐观",
}


def fmt_est(row: pd.Series) -> str:
    return f"{row['estimate']:+.3f} [{row['ci_low_hc3']:+.3f}, {row['ci_high_hc3']:+.3f}]"


def write_table(frame: pd.DataFrame, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f"{stem}.csv", index=False, encoding="utf-8-sig")
    (OUT / f"{stem}.md").write_text(frame.to_markdown(index=False), encoding="utf-8")


def table1_sample(strict: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(section, item, n, denominator=974, note=""):
        rows.append({
            "区块": section,
            "指标": item,
            "n": int(n),
            "%": f"{100*n/denominator:.1f}" if denominator else "—",
            "说明": note,
        })

    add("样本形成与质量", "全部完整提交", len(full), len(full), "平台闭合题均为强制作答")
    add("样本形成与质量", "注意力题失败", (~full["attention_pass"]).sum(), len(full), "主分析排除")
    add("样本形成与质量", "作答时长 <120 秒", (~full["speed_pass_120s"]).sum(), len(full), "主分析排除")
    add("样本形成与质量", "46 个实质矩阵题全部同值", (~full["nonstraight_pass"]).sum(), len(full), "主分析排除")
    add("样本形成与质量", "三项规则并集排除", (~full["strict_valid"]).sum(), len(full), "重叠异常只计一次")
    add("样本形成与质量", "严格质量样本", len(strict), len(full), "后续主分析样本")
    add("样本形成与质量", "共用 IP", full["shared_ip"].sum(), len(full), "校园/共享网络可能；仅标记，不删除")
    add("样本形成与质量", "完全相同答卷", full["exact_response_duplicate"].sum(), len(full), "未发现")
    add("样本形成与质量", "Q25责任选项逻辑矛盾", full["q25_liability_contradiction"].sum(), len(full), "作为错答/内容效度警示")

    add("严格样本结构", "女性", strict["gender"].eq(2).sum(), len(strict))
    add("严格样本结构", "本科生", strict["degree_level"].eq(1).sum(), len(strict))
    add("严格样本结构", "二年级", strict["grade"].eq(2).sum(), len(strict))
    add("严格样本结构", "985院校", strict["university_tier"].eq(1).sum(), len(strict))
    add("严格样本结构", "法学学科（Q9口径）", strict["discipline"].eq(3).sum(), len(strict))
    add("严格样本结构", "课程或讲座接触", strict["course_exposed"].eq(1).sum(), len(strict))
    add("严格样本结构", "独生子女", strict["q13_only_child"].eq(1).sum(), len(strict))
    add("严格样本结构", "留守经历", strict["q13_left_behind"].eq(1).sum(), len(strict))
    cluster_sizes = strict.groupby("enumerator_id").size()
    rows.append({"区块": "严格样本结构", "指标": "调查员簇", "n": len(cluster_sizes), "%": "—",
                 "说明": f"单簇 n={cluster_sizes.min()}–{cluster_sizes.max()}"})
    return pd.DataFrame(rows)


def table2_measurement(strict: pd.DataFrame) -> pd.DataFrame:
    rel = pd.read_csv(TABLES / "measurement_reliability.csv")
    rel = rel[rel["sample"].eq("strict_n806")].set_index("scale")
    specs = [
        ("规范价值认同", "normative_value", "反映性题块", "1–5"),
        ("反对平台放任", "platform_regulation_opposition", "两题指数", "1–5"),
        ("主观知识熟悉度", "subjective_knowledge", "反映性自报题块", "1–5"),
        ("自报保护行为", "protective_behavior", "反映性自报题块", "1–5"),
        ("批判参与复合题块", "critical_participation", "反映性复合题块", "1–5"),
        ("活动参与", "activity_participation", "反映性自报题块", "1–3"),
        ("教育满意度", "education_satisfaction", "环境评价题块", "1–5"),
        ("教师评价", "teacher_evaluation", "环境评价题块", "1–5"),
        ("治理乐观", "governance_optimism", "取向题块", "1–5"),
    ]
    rows = []
    for label, key, role, scale_range in specs:
        row = rel.loc[key]
        rows.append({
            "构念/指标": label, "测量角色": role, "题项数": int(row["items"]), "范围": scale_range,
            "M": f"{row['mean']:.3f}", "SD": f"{row['sd']:.3f}",
            "α": f"{row['cronbach_alpha']:.3f}",
            "ω": "—" if pd.isna(row["omega_total_1factor"]) else f"{row['omega_total_1factor']:.3f}",
            "关键限制": "—",
        })
    rows.extend([
        {
            "构念/指标": "预设计分键五领域短题", "测量角色": "形成性情境短题", "题项数": 5,
            "范围": "0–1", "M": f"{strict['objective_knowledge_score'].mean():.3f}",
            "SD": f"{strict['objective_knowledge_score'].std(ddof=1):.3f}", "α": "不适用", "ω": "不适用",
            "关键限制": f"未验证内容效度；满分率 {strict['objective_knowledge_score'].eq(1).mean()*100:.1f}%",
        },
        {
            "构念/指标": "自报算法关闭操作认知", "测量角色": "单项自报", "题项数": 1,
            "范围": "0/.5/1", "M": f"{strict['algorithm_procedural_awareness'].mean():.3f}",
            "SD": f"{strict['algorithm_procedural_awareness'].std(ddof=1):.3f}", "α": "不适用", "ω": "不适用",
            "关键限制": f"不是实际任务测试；{strict['q26_algorithm_switch_right'].eq(1).mean()*100:.1f}% 自报会操作",
        },
    ])
    return pd.DataFrame(rows)


def table2b_cfa() -> pd.DataFrame:
    fit = pd.read_csv(TABLES / "cfa_model_fit.csv")
    rows = []
    for spec, label in [("five_factor", "五个反映性题块"), ("one_factor", "单一共同因子")]:
        sub = fit[fit["specification"].eq(spec)].set_index("model")
        rows.append({
            "模型": label,
            "CFI": f"{sub.loc['CFI','Value']:.3f}",
            "TLI": f"{sub.loc['TLI','Value']:.3f}",
            "RMSEA": f"{sub.loc['RMSEA','Value']:.3f}",
            "SRMR": f"{sub['SRMR_manual'].iloc[0]:.3f}",
            "说明": "DWLS有序得分近似；不是完整WLSMV",
        })
    return pd.DataFrame(rows)


def table3_course() -> pd.DataFrame:
    models = pd.read_csv(TABLES / "course_association_models.csv")
    order = list(LABELS)
    rows = []
    for outcome in order:
        sub = models[models["outcome"].eq(outcome)].set_index("model")
        m2 = sub.loc["M2_enumerator_fe"]
        rows.append({
            "结果变量": LABELS[outcome],
            "M0 未调整 β[95%CI]": fmt_est(sub.loc["M0_unadjusted"]),
            "M1 协变量": fmt_est(sub.loc["M1_covariates"]),
            "M2 +调查员FE": fmt_est(m2),
            "M3 +日期FE": fmt_est(sub.loc["M3_enumerator_date_fe"]),
            "M2 Webb p（10簇，B=4,999）": f"{m2['p_wild_webb']:.4f}",
            "理论族 BH q": f"{m2['p_fdr_bh_wild']:.4f}",
            "10结果 BH q": f"{m2['p_fdr_bh_wild_all10']:.4f}",
        })
    return pd.DataFrame(rows)


def table_s_robustness() -> pd.DataFrame:
    primary = pd.read_csv(TABLES / "primary_endpoint_multiplicity.csv")
    critical = pd.read_csv(TABLES / "critical_participation_components.csv")
    rights = pd.read_csv(TABLES / "rights_capability_component_models.csv")
    controls = pd.read_csv(TABLES / "control_set_sensitivity.csv")
    rows = []
    for row in primary.itertuples():
        rows.append({
            "分析族": "共同主要终点", "规格/结果": row.endpoint,
            "估计": f"{row.estimate:+.3f} [{row.ci_low_hc3:+.3f}, {row.ci_high_hc3:+.3f}]",
            "Webb p": f"{row.p_wild_webb:.4f}", "校正/说明": f"BH q={row.p_fdr_bh_wild_primary3:.4f}",
        })
    for row in critical.itertuples():
        rows.append({
            "分析族": "批判参与拆分", "规格/结果": row.outcome,
            "估计": f"{row.estimate:+.3f} [{row.ci_low_hc3:+.3f}, {row.ci_high_hc3:+.3f}]",
            "Webb p": f"{row.p_wild_webb:.4f}", "校正/说明": f"两分量BH q={row.p_fdr_bh_wild:.4f}",
        })
    for row in rights[rights["sample"].eq("strict_n806")].itertuples():
        rows.append({
            "分析族": "权利—操作—反馈分解", "规格/结果": row.component,
            "估计": f"{100*row.estimate:+.1f} pp [{100*row.ci_low_hc3:+.1f}, {100*row.ci_high_hc3:+.1f}]",
            "Webb p": f"{row.p_wild_webb:.4f}", "校正/说明": f"全7模型BH q={row.p_fdr_bh_wild_all7:.4f}",
        })
    for _, row in controls[controls["outcome"].isin(["subjective_knowledge_score", "objective_knowledge_score", "platform_feedback_score"])].iterrows():
        rows.append({
            "分析族": "控制集敏感性", "规格/结果": f"{row['model']} / {LABELS[row['outcome']]}",
            "估计": fmt_est(row), "Webb p": "未重复检验", "校正/说明": "点估计/HC3敏感性",
        })
    return pd.DataFrame(rows)


def main() -> None:
    strict = pd.read_parquet(DATA_CLEAN / "analysis_strict_restricted.parquet")
    full = pd.read_parquet(DATA_CLEAN / "analysis_all_restricted.parquet")
    write_table(table1_sample(strict, full), "table1_sample_quality_profile")
    write_table(table2_measurement(strict), "table2_measurement")
    write_table(table2b_cfa(), "table2b_cfa_fit")
    write_table(table3_course(), "table3_course_associations")
    write_table(table_s_robustness(), "tableS_robustness")
    print(f"Saved publication tables to {OUT}")


if __name__ == "__main__":
    main()
