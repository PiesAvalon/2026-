"""Accessible subgroup comparisons for the short findings report.

These are descriptive, exploratory comparisons in the strict-quality sample.
They do not estimate causal effects and are not population-weighted.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from common import DATA_CLEAN, FIGURES, TABLES, ensure_dirs


OUTCOMES = {
    "normative_value_score": "规范认同（1-5）",
    "subjective_knowledge_score": "主观熟悉（1-5）",
    "objective_knowledge_score": "情境短题（0-1）",
    "algorithm_procedural_awareness": "算法操作认知（0-1）",
    "protective_behavior_score": "保护行为（1-5）",
    "critical_participation_score": "批判参与（1-5）",
    "platform_feedback_score": "平台反馈（1-4）",
}

FONT_FILES = [
    Path("/mnt/c/Windows/Fonts/msyh.ttc"),
    Path("/mnt/c/Windows/Fonts/msyhbd.ttc"),
]
for font_path in FONT_FILES:
    if font_path.exists():
        fm.fontManager.addfont(font_path)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
    "font.size": 7.4,
    "axes.titlesize": 8.4,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#7A5195"
MID = "#777777"
LIGHT = "#D9D9D9"


def save_all(fig: plt.Figure, stem: str) -> None:
    for suffix, kwargs in {
        "svg": {},
        "pdf": {},
        "png": {"dpi": 450},
        "tiff": {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}},
    }.items():
        fig.savefig(FIGURES / f"{stem}.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def main() -> None:
    ensure_dirs([TABLES, FIGURES])
    data = pd.read_parquet(DATA_CLEAN / "analysis_strict_restricted.parquet").copy()
    data["law_group"] = np.where(data["discipline"].eq(3), "法学", "非法学")
    data["course_group"] = np.where(data["course_exposed"].eq(1), "上过课/讲座", "未上过/未参加")

    tier = data.loc[data["university_tier"].isin([1, 2, 4])].copy()
    tier["tier_group"] = np.where(tier["university_tier"].isin([1, 2]), "985/211", "普通本科")
    undergrad = data.loc[data["degree_level"].eq(1) & data["grade"].isin([1, 2, 3, 4])].copy()
    undergrad["grade_group"] = undergrad["grade"].map({1: "大一", 2: "大二", 3: "大三", 4: "大四"})

    specs = [
        ("专业", data, "law_group", ["非法学", "法学"]),
        ("课程接触", data, "course_group", ["未上过/未参加", "上过课/讲座"]),
        ("院校层次", tier, "tier_group", ["普通本科", "985/211"]),
        ("本科年级", undergrad, "grade_group", ["大一", "大二", "大三", "大四"]),
    ]

    mean_rows: list[dict] = []
    contrast_rows: list[dict] = []
    for dimension, frame, group_col, order in specs:
        for outcome, label in OUTCOMES.items():
            for group in order:
                values = frame.loc[frame[group_col].eq(group), outcome].dropna().astype(float)
                mean_rows.append({
                    "dimension": dimension,
                    "group": group,
                    "outcome": outcome,
                    "outcome_label": label,
                    "n": len(values),
                    "mean": values.mean(),
                    "sd": values.std(ddof=1),
                })
            if len(order) == 2:
                low = frame.loc[frame[group_col].eq(order[0]), outcome].dropna().astype(float)
                high = frame.loc[frame[group_col].eq(order[1]), outcome].dropna().astype(float)
                test = stats.ttest_ind(high, low, equal_var=False)
                pooled_sd = np.sqrt(((len(high) - 1) * high.var(ddof=1) + (len(low) - 1) * low.var(ddof=1)) /
                                    (len(high) + len(low) - 2))
                contrast_rows.append({
                    "dimension": dimension,
                    "contrast": f"{order[1]} - {order[0]}",
                    "outcome": outcome,
                    "outcome_label": label,
                    "n_reference": len(low),
                    "n_focal": len(high),
                    "reference_mean": low.mean(),
                    "focal_mean": high.mean(),
                    "raw_difference": high.mean() - low.mean(),
                    "standardized_difference": (high.mean() - low.mean()) / pooled_sd,
                    "p_welch": float(test.pvalue),
                })

    means = pd.DataFrame(mean_rows)
    contrasts = pd.DataFrame(contrast_rows)
    contrasts["q_bh_within_contrast"] = contrasts.groupby("dimension")["p_welch"].transform(
        lambda x: multipletests(x, method="fdr_bh")[1]
    )
    means.to_csv(TABLES / "group_difference_means.csv", index=False, encoding="utf-8-sig")
    contrasts.to_csv(TABLES / "group_difference_contrasts.csv", index=False, encoding="utf-8-sig")

    # A compact reader-facing figure: exact raw means are printed beside each point.
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.45))
    panels = [
        ("专业", "法学与非法学", BLUE),
        ("课程接触", "上过课/讲座与未接触", ORANGE),
        ("院校层次", "985/211与普通本科", GREEN),
        ("本科年级", "本科一年级至四年级", PURPLE),
    ]
    outcome_order = list(OUTCOMES)
    short_labels = [OUTCOMES[x].split("（")[0] for x in outcome_order]
    full_sd = data[outcome_order].std(ddof=1)
    full_mean = data[outcome_order].mean()

    for idx, (ax, (dimension, title, color)) in enumerate(zip(axes.flat, panels)):
        subset = means.loc[means["dimension"].eq(dimension)].copy()
        groups = subset["group"].drop_duplicates().tolist()
        offsets = np.linspace(-0.18, 0.18, len(groups))
        for offset, group in zip(offsets, groups):
            group_rows = subset.loc[subset["group"].eq(group)].set_index("outcome").loc[outcome_order]
            z = (group_rows["mean"] - full_mean) / full_sd
            y = np.arange(len(outcome_order))[::-1] + offset
            marker = "o" if offset <= 0 else "s"
            ax.plot(z, y, marker=marker, ms=4.2, lw=1.0, color=color, alpha=0.52 if offset <= 0 else 1.0,
                    label=f"{group} (n={int(group_rows['n'].iloc[0])})")
            if dimension != "本科年级":
                for xv, yv, raw in zip(z, y, group_rows["mean"]):
                    ax.text(xv + (0.025 if xv >= 0 else -0.025), yv, f"{raw:.2f}", va="center",
                            ha="left" if xv >= 0 else "right", fontsize=5.8, color=color)
        ax.axvline(0, color=LIGHT, lw=0.9)
        ax.set_yticks(np.arange(len(outcome_order))[::-1])
        ax.set_yticklabels(short_labels if idx % 2 == 0 else [])
        ax.set_xlim(-0.72, 0.72)
        ax.set_xlabel("相对全样本均值（标准差）")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=6.2)
        ax.text(-0.12, 1.04, "abcd"[idx], transform=ax.transAxes, fontweight="bold", fontsize=9)

    fig.subplots_adjust(left=0.17, right=0.98, top=0.91, bottom=0.17, hspace=0.78, wspace=0.24)
    fig.suptitle("分组差异并非同向：专业、课程、院校与年级各自作用于不同指标",
                 x=0.02, ha="left", fontsize=10, fontweight="bold")
    fig.text(0.02, 0.015,
             "注：a-c点旁为各组原始均值；横轴仅用于统一不同量尺。均为严格样本的描述性比较，未加权、未作因果解释。院校比较排除双一流（非985/211）、高职/专科与其他；年级仅含本科一至四年级。",
             fontsize=6.2, color=MID)
    save_all(fig, "fig5_group_differences")


if __name__ == "__main__":
    main()
