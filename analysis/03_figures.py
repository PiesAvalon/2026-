"""Create publication-grade figures for the digital rule-of-law survey paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from common import DATA_CLEAN, FIGURES, TABLES, ensure_dirs


# Required editable-text defaults. A Chinese-capable sans-serif is added below.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"

FONT_FILES = [
    Path("/mnt/c/Windows/Fonts/msyh.ttc"),
    Path("/mnt/c/Windows/Fonts/msyhbd.ttc"),
    Path("/mnt/c/Windows/Fonts/arial.ttf"),
]
for font_path in FONT_FILES:
    if font_path.exists():
        fm.fontManager.addfont(font_path)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
SKY = "#56B4E9"
PURPLE = "#7A5195"
DARK = "#3F3F3F"
MID = "#777777"
LIGHT = "#D9D9D9"
PALE_BLUE = "#DCEEF7"
PALE_ORANGE = "#F7E4DA"
SEED = 20260804

OUTCOME_LABELS = {
    "subjective_knowledge_score": "主观知识熟悉度",
    "objective_knowledge_score": "预设计分键短测验",
    "algorithm_procedural_awareness": "自报算法关闭操作认知",
    "normative_value_score": "规范价值认同",
    "platform_regulation_opposition_score": "反对平台放任",
    "protective_behavior_score": "保护行为",
    "critical_participation_score": "批判参与",
    "platform_feedback_score": "自报平台反馈",
    "knowledge_action_gap_score": "知行差距（负值=更小）",
    "governance_optimism_score": "治理乐观",
}

OUTCOME_ORDER = [
    "subjective_knowledge_score",
    "objective_knowledge_score",
    "algorithm_procedural_awareness",
    "normative_value_score",
    "platform_regulation_opposition_score",
    "governance_optimism_score",
    "protective_behavior_score",
    "critical_participation_score",
    "platform_feedback_score",
    "knowledge_action_gap_score",
]


def panel_label(ax, letter: str, x: float = -0.10, y: float = 1.04) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def percent_axis(ax) -> None:
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("受访者比例（%）")


def save_all(fig, stem: str, dpi_png: int = 450) -> None:
    ensure_dirs([FIGURES])
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{stem}.png", dpi=dpi_png, bbox_inches="tight", facecolor="white")
    fig.savefig(
        FIGURES / f"{stem}.tiff",
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def plot_ci(ax, y, estimate, low, high, color, marker="o", filled=True, lw=1.4, size=4.8):
    ax.plot([low, high], [y, y], color=color, lw=lw, solid_capstyle="round", zorder=2)
    ax.plot(
        estimate,
        y,
        marker=marker,
        markersize=size,
        markerfacecolor=color if filled else "white",
        markeredgecolor=color,
        markeredgewidth=0.9,
        linestyle="none",
        zorder=3,
    )


def figure1_capability_gaps(strict: pd.DataFrame) -> None:
    support = strict["r_q14_attitude_2"].ge(4)
    operation = strict["q26_algorithm_switch_right"].eq(1)
    feedback = strict["q33_platform_feedback"].le(2)
    supporters = strict.loc[support]
    n_support = len(supporters)

    steps = pd.DataFrame({
        "label": ["认同算法知情与选择权", "其中自报知道如何关闭推荐", "其中兼具自报操作与反馈"],
        "percent": [100.0, operation[support].mean() * 100, (operation & feedback)[support].mean() * 100],
        "n": [n_support, int(operation[support].sum()), int((operation & feedback)[support].sum())],
    })

    algorithm_norm = support.mean() * 100
    algorithm_practice = operation.mean() * 100
    privacy_norm = strict["r_q14_attitude_7"].ge(4).mean() * 100
    privacy_practice = strict["r_q29_protective_behavior_1"].ge(4).mean() * 100
    frame = pd.read_csv(TABLES / "framing_contrasts.csv").iloc[0]

    fig = plt.figure(figsize=(7.20, 4.25))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.05, 0.95], wspace=0.48, hspace=0.72)

    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(steps))[::-1]
    ax.plot(steps["percent"], y, color=MID, lw=1.2, zorder=1)
    markers = ["o", "^", "s"]
    colors = [BLUE, ORANGE, GREEN]
    for yi, row, marker, color in zip(y, steps.itertuples(), markers, colors):
        ax.plot(row.percent, yi, marker=marker, ms=8, mec=color, mfc=color, linestyle="none", zorder=3)
        ax.text(row.percent + (2 if row.percent < 85 else -2), yi + 0.16, f"{row.percent:.1f}%  ({row.n}/{n_support})",
                color=color, fontweight="bold", ha="left" if row.percent < 85 else "right", va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels(steps["label"])
    percent_axis(ax)
    ax.set_ylim(-0.55, 2.55)
    ax.set_title("权利认同者中三个自报指标的联合占比", loc="left", fontweight="bold")
    panel_label(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    labels = ["算法选择权", "隐私优先"]
    norms = [algorithm_norm, privacy_norm]
    practices = [algorithm_practice, privacy_practice]
    yy = np.arange(2)[::-1]
    for row_idx, (yi, norm, practice) in enumerate(zip(yy, norms, practices)):
        ax.plot([practice, norm], [yi, yi], color=LIGHT, lw=4, solid_capstyle="round")
        ax.plot(norm, yi, "o", mfc="white", mec=BLUE, mew=1.3, ms=6)
        ax.plot(practice, yi, "s", mfc=ORANGE, mec=ORANGE, ms=5.5)
        ax.text(norm + 2, yi + 0.10, f"{norm:.1f}", color=BLUE, ha="left")
        ax.text(practice - 2, yi - 0.19, f"{practice:.1f}", color=ORANGE, ha="right")
        gap_y = yi - 0.23 if row_idx == 0 else yi + 0.14
        ax.text((norm + practice) / 2, gap_y, f"差 {norm-practice:.1f} 个百分点", ha="center", color=DARK, fontsize=6.5)
    ax.set_yticks(yy)
    ax.set_yticklabels(labels)
    percent_axis(ax)
    ax.set_title("两类规范态度—自报实践指标差", loc="left", fontweight="bold")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", mfc="white", mec=BLUE, color="none", label="规范认同"),
        Line2D([0], [0], marker="s", mfc=ORANGE, mec=ORANGE, color="none", label="自报操作/实践"),
    ], loc="lower center", bbox_to_anchor=(0.5, -0.48), ncol=2)
    panel_label(ax, "b", x=-0.16)

    ax = fig.add_subplot(gs[1, 1])
    direct = float(frame["direct_yes_pct"])
    priority = float(frame["priority_yes_pct"])
    ax.plot([priority, direct], [0, 0], color=LIGHT, lw=5, solid_capstyle="round")
    ax.plot(direct, 0, "o", mfc="white", mec=BLUE, mew=1.3, ms=7)
    ax.plot(priority, 0, "s", mfc=ORANGE, mec=ORANGE, ms=6)
    ax.text(direct, 0.16, f"单独询问必要性\n{direct:.1f}%", ha="center", va="bottom", color=BLUE)
    ax.text(priority, -0.17, f"竞争性优先选择\n{priority:.1f}%", ha="center", va="top", color=ORANGE)
    ax.text(50, -0.72,
            f"必要但未列为优先：{int(frame['direct_yes_priority_no_n'])} 人；反向：{int(frame['direct_no_priority_yes_n'])} 人\n"
            "两题措辞、限选方式与比较集合不同；这里只作表达敏感性诊断。",
            ha="center", va="top", fontsize=6.5, color=DARK)
    ax.set_ylim(-1.05, 0.65)
    ax.set_yticks([])
    percent_axis(ax)
    ax.set_title("直接必要性认同高于竞争性优先选择", loc="left", fontweight="bold")
    panel_label(ax, "c", x=-0.16)

    fig.suptitle("规范认同、自报操作认知与报告反馈的横截面落差", x=0.01, ha="left", fontsize=10, fontweight="bold")
    save_all(fig, "fig1_capability_gaps")


def figure2_measurement() -> None:
    fit = pd.read_csv(TABLES / "cfa_model_fit.csv")
    params = pd.read_csv(TABLES / "cfa_standardized_parameters.csv")
    corr = pd.read_csv(TABLES / "primary_correlations.csv")

    latent_names = ["Normative", "SubjectiveKnowledge", "Protective", "CriticalParticipation", "EducationEvaluation"]
    latent_cn = ["规范认同", "主观知识", "保护行为", "批判参与", "教育评价"]
    matrix = np.eye(5)
    latent_rows = params[(params["specification"].eq("five_factor")) & (params["op"].eq("~~"))]
    for _, row in latent_rows.iterrows():
        if row["lval"] in latent_names and row["rval"] in latent_names:
            i, j = latent_names.index(row["lval"]), latent_names.index(row["rval"])
            matrix[i, j] = matrix[j, i] = float(row["Est. Std"])

    fig = plt.figure(figsize=(7.20, 5.35))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.83, 1.17], width_ratios=[1.0, 1.05], hspace=0.62, wspace=0.52)
    top = gs[0, :].subgridspec(1, 4, wspace=0.42)
    metrics = ["CFI", "TLI", "RMSEA", "SRMR"]
    titles = ["CFI ↑", "TLI ↑", "RMSEA ↓", "SRMR ↓"]
    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = fig.add_subplot(top[0, idx])
        if metric == "SRMR":
            vals = fit.groupby("specification")["SRMR_manual"].first()
        else:
            vals = fit.loc[fit["model"].eq(metric)].set_index("specification")["Value"]
        one, five = float(vals["one_factor"]), float(vals["five_factor"])
        ax.plot([one, five], [0, 0], color=LIGHT, lw=3.5, solid_capstyle="round")
        ax.plot(one, 0, "o", mfc="white", mec=MID, mew=1.1, ms=5.5)
        ax.plot(five, 0, "o", mfc=BLUE, mec=BLUE, ms=5.5)
        ax.text(one, -0.23, f"单因子\n{one:.3f}", ha="center", va="top", color=MID, fontsize=6.3)
        ax.text(five, 0.18, f"五因子\n{five:.3f}", ha="center", va="bottom", color=BLUE, fontsize=6.3)
        if metric in {"CFI", "TLI"}:
            ax.set_xlim(0.82, 1.005)
            ax.axvline(0.95, color=MID, ls="--", lw=0.8)
            ax.set_xticks([0.85, 0.90, 0.95, 1.00])
        else:
            ax.set_xlim(0, 0.155)
            ax.axvline(0.08, color=MID, ls="--", lw=0.8)
            ax.set_xticks([0, 0.05, 0.10, 0.15])
        ax.set_ylim(-0.48, 0.48)
        ax.set_yticks([])
        ax.set_title(title, fontweight="bold")
        ax.spines["left"].set_visible(False)
        if idx == 0:
            panel_label(ax, "a", x=-0.25, y=1.22)

    ax = fig.add_subplot(gs[1, 0])
    mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)
    shown = np.ma.array(matrix, mask=mask)
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=0.8, aspect="equal")
    for i in range(5):
        for j in range(i + 1):
            val = matrix[i, j]
            ax.text(j, i, "1" if i == j else f"{val:.2f}", ha="center", va="center",
                    color="white" if val > 0.5 else DARK, fontsize=6.8, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(5))
    ax.set_xticklabels(latent_cn, rotation=38, ha="right")
    ax.set_yticks(range(5))
    ax.set_yticklabels(latent_cn)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("五个反映性题块相关，但并非同一构念", loc="left", fontweight="bold")
    panel_label(ax, "b", x=-0.18)

    ax = fig.add_subplot(gs[1, 1])
    corr_labels = {
        ("subjective_knowledge_score", "objective_knowledge_score"): "主观知识—预设键短测验",
        ("self_rating_score", "objective_knowledge_score"): "总体自评—预设键短测验",
        ("subjective_knowledge_score", "protective_behavior_score"): "主观知识—保护行为",
        ("normative_value_score", "protective_behavior_score"): "规范认同—保护行为",
        ("platform_regulation_opposition_score", "critical_participation_score"): "反平台放任—批判参与",
    }
    corr["label"] = [corr_labels[(x, y)] for x, y in zip(corr["x"], corr["y"])]
    corr = corr.iloc[::-1].reset_index(drop=True)
    for yi, row in corr.iterrows():
        color = ORANGE if "短测验" in row["label"] else BLUE
        plot_ci(ax, yi, row["rho"], row["cluster_boot_ci_low"], row["cluster_boot_ci_high"], color,
                marker="o", filled=(row["cluster_boot_ci_low"] * row["cluster_boot_ci_high"] > 0))
        ax.text(row["cluster_boot_ci_high"] + 0.025, yi, f"ρ={row['rho']:.2f}", va="center", fontsize=6.4)
    ax.axvline(0, color=MID, ls="--", lw=0.8)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr["label"])
    ax.set_xlim(-0.28, 0.70)
    ax.set_xlabel("Spearman ρ（调查员簇 bootstrap 95% CI）")
    ax.set_title("主观熟悉感与短测验的相关弱且不精确", loc="left", fontweight="bold")
    panel_label(ax, "c", x=-0.20)

    fig.text(0.01, 0.985, "问卷反映性题块呈多维而非单因子结构", ha="left", va="top", fontsize=10, fontweight="bold")
    fig.text(0.01, 0.018, "注：DWLS 为有序得分近似；虚线仅为常用拟合参照。模型含教育评价题块，且不含反向态度题、单题指标与预设计分键短测验，因而不等于完整的数字法治素养验证模型。", fontsize=6.35, color=MID)
    save_all(fig, "fig2_measurement_structure")


def figure3_course_associations() -> None:
    models = pd.read_csv(TABLES / "course_association_models.csv")
    main = models[(models["sample"].eq("strict_n806")) & (models["model"].eq("M2_enumerator_fe"))].copy()
    main["order"] = main["outcome"].map({v: i for i, v in enumerate(OUTCOME_ORDER)})
    main = main.sort_values("order")
    calibration = pd.read_csv(TABLES / "calibration_models.csv").iloc[0]
    components = pd.read_csv(TABLES / "rights_capability_component_models.csv")

    fig = plt.figure(figsize=(7.20, 6.20))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.38, 0.92], height_ratios=[1.04, 0.96], wspace=0.52, hspace=0.60)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.90, bottom=0.17)

    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(main))[::-1]
    for yi, row in zip(y, main.itertuples()):
        robust = row.p_fdr_bh_wild_all10 < 0.05
        nominal = row.p_wild_webb < 0.05 and not robust
        if robust:
            color, marker, filled = BLUE, "o", True
        elif nominal:
            color, marker, filled = GREEN, "s", True
        else:
            color, marker, filled = MID, "o", False
        plot_ci(ax, yi, row.estimate, row.ci_low_hc3, row.ci_high_hc3, color, marker, filled, lw=1.25)
        ax.text(0.70, yi, f"pW={row.p_wild_webb:.3f}  q10={row.p_fdr_bh_wild_all10:.3f}", va="center", fontsize=5.9,
                color=color if (robust or nominal) else MID)
    ax.axvline(0, color=DARK, ls="--", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([OUTCOME_LABELS[o] for o in main["outcome"]])
    ax.set_xlim(-0.45, 0.96)
    ax.set_xlabel("课程/讲座接触的调整后关联（标准差）")
    ax.set_title("十项结果的关联谱", loc="left", fontweight="bold")
    ax.axhspan(6.5, 9.5, color=PALE_BLUE, alpha=0.35, zorder=0)
    ax.axhspan(3.5, 6.5, color="#F1F1F1", alpha=0.55, zorder=0)
    ax.axhspan(-0.5, 3.5, color="#E5F4EF", alpha=0.35, zorder=0)
    ax.text(-0.43, 9.35, "知识", fontsize=6.3, color=BLUE)
    ax.text(-0.43, 6.35, "取向", fontsize=6.3, color=MID)
    ax.text(-0.43, 3.35, "实践", fontsize=6.3, color=GREEN)
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", mec=BLUE, mfc=BLUE, label="Webb + 10结果 BH q<.05"),
        Line2D([0], [0], marker="s", color="none", mec=GREEN, mfc=GREEN, label="仅 Webb p<.05"),
        Line2D([0], [0], marker="o", color="none", mec=MID, mfc="white", label="其余结果"),
    ]
    panel_label(ax, "a", x=-0.18)

    ax = fig.add_subplot(gs[0, 1])
    selected = main.set_index("outcome")
    contrast_rows = [
        ("主观知识", selected.loc["subjective_knowledge_score", "estimate"], selected.loc["subjective_knowledge_score", "ci_low_hc3"], selected.loc["subjective_knowledge_score", "ci_high_hc3"], BLUE),
        ("预设计分键短题", selected.loc["objective_knowledge_score", "estimate"], selected.loc["objective_knowledge_score", "ci_low_hc3"], selected.loc["objective_knowledge_score", "ci_high_hc3"], ORANGE),
        ("二者斜率之差", calibration["estimate"], calibration["ci_low_hc3"], calibration["ci_high_hc3"], PURPLE),
    ]
    yy = np.arange(3)[::-1]
    for yi, (label, est, lo, hi, color) in zip(yy, contrast_rows):
        plot_ci(ax, yi, est, lo, hi, color, "o", True, lw=1.4, size=5.5)
        ax.text(hi + 0.025, yi, f"{est:+.2f}", va="center", color=color, fontsize=6.5)
    ax.axvline(0, color=DARK, ls="--", lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels([r[0] for r in contrast_rows])
    ax.set_xlim(-0.32, 0.88)
    ax.set_ylim(-0.65, 2.35)
    ax.set_xlabel("标准差")
    ax.set_title("主观熟悉度与预设计分键短题的课程关联相差约半个标准差", loc="left", fontweight="bold")
    ax.text(-0.30, -0.53, f"差异 Webb p={calibration['p_wild_webb']:.4f}；短测验 TOST p=.052，未建立等效于零",
            fontsize=5.9, color=MID, va="center")
    panel_label(ax, "b", x=-0.22)

    ax = fig.add_subplot(gs[1, 1])
    comp_order = ["normative_support", "self_reported_operation", "reported_feedback", "joint_three_component"]
    comp_labels = ["权利认同", "自报会关闭推荐", "自报有平台反馈", "三要素联合构型"]
    comp = components.loc[components["sample"].eq("strict_n806")].set_index("component").loc[comp_order]
    yy = np.arange(4)[::-1]
    for yi, (_, row), label in zip(yy, comp.iterrows(), comp_labels):
        color = GREEN if label in {"自报有平台反馈", "三要素联合构型"} else MID
        plot_ci(
            ax, yi, row["estimate"] * 100, row["ci_low_hc3"] * 100, row["ci_high_hc3"] * 100,
            color, marker="s" if color == GREEN else "o", filled=row["p_wild_webb"] < 0.05,
            lw=1.2, size=4.8,
        )
        p_label = "pW<.001" if row["p_wild_webb"] < 0.001 else f"pW={row['p_wild_webb']:.3f}"
        ax.text(26.2, yi, p_label, va="center", ha="right", fontsize=5.8, color=color,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3, "alpha": 0.88}, zorder=5)
    ax.axvline(0, color=DARK, ls="--", lw=0.8)
    ax.set_xlim(-7, 27)
    ax.set_yticks(yy)
    ax.set_yticklabels(comp_labels)
    ax.set_xlabel("课程/讲座接触的调整后概率差（百分点）")
    ax.set_title("三要素联合构型的关联主要来自反馈项", loc="left", fontweight="bold")
    ax.text(0.02, -0.31, "全体严格样本 N=806；自报操作不是实际任务测试。点/线为 LPM 与 HC3 95% CI。",
            transform=ax.transAxes, fontsize=6.2, color=MID, va="top")
    panel_label(ax, "c", x=-0.22)

    fig.suptitle("课程/讲座接触与主观熟悉度的关联最清晰", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0.14, 0.070),
               ncol=3, fontsize=6.1, handletextpad=0.3, columnspacing=0.8)
    fig.text(0.01, 0.012,
             "注：点为含人口、学科、院校及调查员固定效应的横截面关联；线为 HC3 95% CI，仅描述估计精度，不承担小簇显著性判定。pW 为 10 个调查员簇、Webb 权重、零假设约束的 4,999 次 wild bootstrap；q10 为十项结果整体 BH 校正。\n课程/讲座无时序、剂量或内容信息；自报操作不是任务测试；所有结果均非因果效应。",
             fontsize=5.7, color=MID, linespacing=1.25)
    save_all(fig, "fig3_course_associations")


def figure4_robustness() -> None:
    multiverse = pd.read_csv(TABLES / "sample_multiverse.csv")
    objective = pd.read_csv(TABLES / "objective_definition_sensitivity.csv")
    aipw = pd.read_csv(TABLES / "aipw_sensitivity.csv")
    models = pd.read_csv(TABLES / "course_association_models.csv")
    loo = pd.read_csv(TABLES / "leave_one_enumerator_out.csv")

    main = models[(models["sample"].eq("strict_n806")) & (models["model"].eq("M2_enumerator_fe"))].set_index("outcome")
    sample_order = ["strict_n806", "attention_n829", "strict_longstring_lt20", "strict_unique_ip_only", "full_n974"]
    sample_labels = ["严格 N=806", "仅注意力 N=829", "更严长串 N=726", "唯一IP N=762", "未筛选 N=974"]
    obj_order = ["objective_core_3_score", "objective_knowledge_score", "objective_fact_score_8"]
    obj_labels = ["预设键核心3题", "预设键五领域", "预设键8事实"]

    fig, axes = plt.subplots(2, 2, figsize=(7.20, 6.25))
    fig.subplots_adjust(wspace=0.62, hspace=0.68, left=0.16, right=0.98, top=0.91, bottom=0.10)

    ax = axes[0, 0]
    offsets = {"subjective_knowledge_score": 0.10, "objective_knowledge_score": -0.10}
    colors = {"subjective_knowledge_score": BLUE, "objective_knowledge_score": ORANGE}
    markers = {"subjective_knowledge_score": "o", "objective_knowledge_score": "s"}
    for outcome in offsets:
        frame = multiverse[multiverse["outcome"].eq(outcome)].set_index("sample").loc[sample_order]
        yy = np.arange(5)[::-1] + offsets[outcome]
        for y, (sample, row) in zip(yy, frame.iterrows()):
            plot_ci(ax, y, row["estimate"], row["ci_low_hc3"], row["ci_high_hc3"], colors[outcome],
                    markers[outcome], filled=(sample != "full_n974"), lw=1.0, size=4.2)
    ax.axvline(0, color=DARK, ls="--", lw=0.8)
    ax.set_yticks(np.arange(5)[::-1])
    ax.set_yticklabels(sample_labels)
    ax.set_xlim(-0.48, 0.91)
    ax.set_xlabel("课程接触的调整后关联（SD）")
    ax.set_title("样本定义多宇宙", loc="left", fontweight="bold")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color=BLUE, label="主观知识", mfc=BLUE),
        Line2D([0], [0], marker="s", color=ORANGE, label="预设计分键短测验", mfc=ORANGE),
    ], loc="lower right")
    panel_label(ax, "a", x=-0.24)

    ax = axes[0, 1]
    pred_info = [("course_exposed", "课程/讲座接触", BLUE, "o"), ("subjective_knowledge_z", "主观知识", ORANGE, "s")]
    base_y = np.arange(3)[::-1]
    for pred, label, color, marker in pred_info:
        frame = objective[objective["predictor"].eq(pred)].set_index("outcome").loc[obj_order]
        offset = 0.11 if pred == "course_exposed" else -0.11
        for yi, (_, row) in zip(base_y + offset, frame.iterrows()):
            plot_ci(ax, yi, row["estimate"], row["ci_low_hc3"], row["ci_high_hc3"], color, marker, True, lw=1.1, size=4.5)
    ax.axvline(0, color=DARK, ls="--", lw=0.8)
    ax.set_yticks(base_y)
    ax.set_yticklabels(obj_labels)
    ax.set_xlim(-0.34, 0.31)
    ax.set_xlabel("调整后关联（SD）")
    ax.set_title("预设计分键指标定义敏感性", loc="left", fontweight="bold")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color=BLUE, mfc=BLUE, label="课程接触"),
        Line2D([0], [0], marker="s", color=ORANGE, mfc=ORANGE, label="主观知识"),
    ], loc="lower left")
    for yi, ceiling in zip(base_y, [76.7, 39.8, 39.8]):
        ax.text(0.295, yi, f"满分率 {ceiling:.1f}%", ha="right", va="center", fontsize=6.0, color=MID)
    panel_label(ax, "b", x=-0.27)

    ax = axes[1, 0]
    compare_outcomes = ["subjective_knowledge_score", "objective_knowledge_score", "algorithm_procedural_awareness", "platform_feedback_score"]
    yy = np.arange(4)[::-1]
    aipw_idx = aipw.set_index("outcome")
    for yi, outcome in zip(yy, compare_outcomes):
        ols = main.loc[outcome]
        dr = aipw_idx.loc[outcome]
        ax.plot([ols["estimate"], dr["estimate_sd"]], [yi, yi], color=LIGHT, lw=2.8)
        ax.plot(ols["estimate"], yi, "o", mfc=BLUE, mec=BLUE, ms=5)
        ax.plot(dr["estimate_sd"], yi, "s", mfc="white", mec=PURPLE, mew=1.1, ms=5)
    ax.axvline(0, color=DARK, ls="--", lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels([OUTCOME_LABELS[o] for o in compare_outcomes])
    ax.set_xlim(-0.30, 0.58)
    ax.set_xlabel("标准化关联")
    ax.set_title("OLS 与交叉拟合 AIPW 保持核心排序", loc="left", fontweight="bold")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", mec=BLUE, mfc=BLUE, label="OLS 主模型"),
        Line2D([0], [0], marker="s", color="none", mec=PURPLE, mfc="white", label="AIPW 敏感性"),
    ], loc="lower right")
    ax.text(0.01, -0.32, "AIPW 区间基于 iid influence function；仅作模型敏感性，不是因果 ATE。", transform=ax.transAxes, fontsize=6.1, color=MID)
    panel_label(ax, "c", x=-0.24)

    ax = axes[1, 1]
    loo_outcomes = ["subjective_knowledge_score", "objective_knowledge_score", "algorithm_procedural_awareness", "platform_feedback_score"]
    yy = np.arange(4)[::-1]
    for yi, outcome in zip(yy, loo_outcomes):
        vals = loo.loc[loo["outcome"].eq(outcome), "estimate"].to_numpy()
        main_est = float(main.loc[outcome, "estimate"])
        ax.plot([vals.min(), vals.max()], [yi, yi], color=LIGHT, lw=4, solid_capstyle="round")
        ax.scatter(vals, np.full_like(vals, yi), s=9, facecolors="white", edgecolors=MID, linewidths=0.6, zorder=2)
        ax.plot(main_est, yi, marker="D", ms=5, mfc=BLUE, mec=BLUE, zorder=3)
    ax.axvline(0, color=DARK, ls="--", lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels([OUTCOME_LABELS[o] for o in loo_outcomes])
    ax.set_xlim(-0.20, 0.68)
    ax.set_xlabel("删除单个调查员后的点估计")
    ax.set_title("留一调查员后点估计方向保持一致", loc="left", fontweight="bold")
    ax.text(0.02, -0.28, "灰点/线为 10 个删除规格及其范围；蓝菱形为主模型。范围不是置信区间。",
            transform=ax.transAxes, fontsize=6.1, color=MID)
    panel_label(ax, "d", x=-0.27)

    fig.suptitle("核心反差跨样本、计分和估计器保持方向一致", x=0.01, ha="left", fontsize=10, fontweight="bold")
    save_all(fig, "fig4_robustness")


def figure_s1_quality(strict: pd.DataFrame, full: pd.DataFrame) -> None:
    flow = pd.read_csv(DATA_CLEAN / "sample_flow.csv")
    shift = pd.read_csv(TABLES / "quality_screening_shift.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.75), gridspec_kw={"width_ratios": [0.75, 1.25, 1.2]})
    fig.subplots_adjust(wspace=0.62, left=0.08, right=0.98, top=0.80, bottom=0.22)

    ax = axes[0]
    bars = ax.bar(np.arange(3), flow["n"], color=[MID, SKY, BLUE], width=0.62)
    for bar, n in zip(bars, flow["n"]):
        ax.text(bar.get_x() + bar.get_width()/2, n + 18, f"{int(n)}", ha="center", fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["全部提交", "注意力通过", "严格样本"], rotation=32, ha="right")
    ax.set_ylim(0, 1080)
    ax.set_ylabel("人数")
    ax.set_title("样本筛选", fontweight="bold")
    panel_label(ax, "a", x=-0.28)

    ax = axes[1]
    labels = {
        "subjective_knowledge_score": "主观知识", "objective_knowledge_score": "预设键短测验",
        "normative_value_score": "规范认同", "platform_regulation_opposition_score": "反平台放任",
        "protective_behavior_score": "保护行为", "critical_participation_score": "批判参与",
        "education_satisfaction_score": "教育满意", "teacher_evaluation_score": "教师评价",
        "governance_optimism_score": "治理乐观",
    }
    shift["label"] = shift["variable"].map(labels)
    full_sd = full[shift["variable"].tolist()].std(ddof=1)
    shift["standardized_shift"] = [
        row.strict_minus_full / full_sd[row.variable] for row in shift.itertuples()
    ]
    shift = shift.sort_values("standardized_shift")
    yy = np.arange(len(shift))
    colors = [ORANGE if x < 0 else BLUE for x in shift["standardized_shift"]]
    ax.hlines(yy, 0, shift["standardized_shift"], color=colors, lw=2)
    ax.scatter(shift["standardized_shift"], yy, c=colors, s=24)
    ax.axvline(0, color=DARK, lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels(shift["label"])
    ax.set_xlabel("严格样本均值 − 全样本均值（全样本SD）")
    ax.set_title("质量筛选后多项均值下降", fontweight="bold")
    panel_label(ax, "b", x=-0.27)

    ax = axes[2]
    enumerator = full.groupby("enumerator_id").agg(n=("participant_id", "size"), pass_rate=("attention_pass", "mean")).reset_index()
    enumerator["fail_rate"] = (1 - enumerator["pass_rate"]) * 100
    enumerator = enumerator.sort_values("fail_rate")
    yy = np.arange(len(enumerator))
    ax.barh(yy, enumerator["fail_rate"], color=SKY, edgecolor="white")
    for yi, row in zip(yy, enumerator.itertuples()):
        ax.text(row.fail_rate + 1, yi, f"n={row.n}", va="center", fontsize=5.9, color=MID)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"调查员 {int(x)}" for x in enumerator["enumerator_id"]])
    ax.set_xlim(0, max(55, enumerator["fail_rate"].max() + 10))
    ax.set_xlabel("注意力题失败率（%）")
    ax.set_title("调查员间质量差异不可忽略", fontweight="bold")
    panel_label(ax, "c", x=-0.27)

    fig.suptitle("质量筛选改变描述性基线", x=0.01, ha="left", fontsize=10, fontweight="bold")
    save_all(fig, "figS1_data_quality")


def figure_s2_information_sources() -> None:
    data = pd.read_csv(TABLES / "information_source_models.csv")
    source_order = ["q16_source_school", "q16_source_platform", "q16_source_campaign", "q16_source_news", "q16_source_family_peers", "q16_source_books_articles"]
    source_labels = ["学校课程", "网络平台", "普法宣传", "新闻媒体", "家庭同伴", "书籍论文"]
    outcome_order = ["subjective_knowledge_score", "objective_knowledge_score", "normative_value_score", "protective_behavior_score", "critical_participation_score", "platform_feedback_score"]
    outcome_labels = ["主观知识", "预设键短题", "规范认同", "保护行为", "批判参与", "自报平台反馈"]
    mat = data.pivot(index="outcome", columns="term", values="estimate").loc[outcome_order, source_order].to_numpy()
    qmat = data.pivot(index="outcome", columns="term", values="p_fdr_bh_all36").loc[outcome_order, source_order].to_numpy()

    fig, ax = plt.subplots(figsize=(7.20, 3.55))
    norm = mcolors.TwoSlopeNorm(vmin=-0.20, vcenter=0, vmax=0.40)
    im = ax.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            mark = "*" if qmat[i, j] < 0.05 else ""
            ax.text(j, i, f"{mat[i,j]:+.2f}{mark}", ha="center", va="center",
                    color="white" if abs(mat[i,j]) > 0.27 else DARK, fontsize=7)
    ax.set_xticks(range(6))
    ax.set_xticklabels(source_labels)
    ax.set_yticks(range(6))
    ax.set_yticklabels(outcome_labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("同时纳入六类来源后的调整后关联（SD）")
    ax.set_title("信息来源与结果的探索性关联存在异质", loc="left", fontsize=10, fontweight="bold")
    fig.text(0.09, 0.02, "注：* 表示 36 次探索性检验整体 BH q<.05；区间采用 HC3，未作 10 簇 wild-bootstrap，故仅作为探索性证据。", fontsize=6.4, color=MID)
    fig.subplots_adjust(left=0.14, right=0.92, top=0.84, bottom=0.18)
    save_all(fig, "figS2_information_sources")


def main() -> None:
    strict = pd.read_parquet(DATA_CLEAN / "analysis_strict_restricted.parquet")
    full = pd.read_parquet(DATA_CLEAN / "analysis_all_restricted.parquet")
    figure1_capability_gaps(strict)
    figure2_measurement()
    figure3_course_associations()
    figure4_robustness()
    figure_s1_quality(strict, full)
    figure_s2_information_sources()
    print(f"Saved 6 figure sets to {FIGURES}")


if __name__ == "__main__":
    main()
