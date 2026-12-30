# -*- coding: utf-8 -*-
# 依赖: pandas, numpy, matplotlib
# 功能: 分组堆叠柱(类型构成) + 改进率折线(右轴)，并优化上方标题与图例的布局

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# === 基本配置 ===
from .archive import OUT, DATA

OUT.mkdir(exist_ok=True)
csv_path = DATA / "diagnostics/grouped.csv"
baseline_label = "Baseline"
proposed_label = "Collision-aware"

# 列名(与你的CSV一致)
COL_ALGO = "Algorithm"
COL_AGENT = "Agent Number"
COL_COV = "Coverage Ratio"
COL_FF = "Avg F-F Collision"
COL_FH = "Avg F-H Collision (pair-based)"
COL_HH = "Avg H-H Collision"
COLS_TYPES = [COL_FF, COL_FH, COL_HH]
TYPE_LABELS = ["F–F", "F–H", "H–H"]
TYPE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]  # 蓝/橙/绿

# === 读取 & 构造横轴 ===
df = pd.read_csv(csv_path)
df[COL_ALGO] = df[COL_ALGO].str.strip()
df["Param"] = df[COL_AGENT].astype(str) + " | Cov=" + df[COL_COV].apply(lambda x: f"{float(x):.2f}")
df["__AgentOrder"] = df[COL_AGENT]
df["__CovOrder"] = df[COL_COV]
param_order = (
    df[["Param", "__AgentOrder", "__CovOrder"]]
    .drop_duplicates()
    .sort_values(["__AgentOrder", "__CovOrder"])
)["Param"].tolist()


# === 取出两算法在三类型上的矩阵 ===
def pivot_by(col):
    return df.pivot(index="Param", columns=COL_ALGO, values=col).reindex(param_order)


ff_piv = pivot_by(COL_FF)
fh_piv = pivot_by(COL_FH)
hh_piv = pivot_by(COL_HH)

# 校验两算法列是否存在
for need in [baseline_label, proposed_label]:
    for piv, name in [(ff_piv, COL_FF), (fh_piv, COL_FH), (hh_piv, COL_HH)]:
        if need not in piv.columns:
            raise ValueError(
                f"在 {name} 的透视表中找不到算法列 '{need}'，请检查CSV中的 Algorithm 列。"
            )


# === 计算改进率折线：(Baseline - CA)/Baseline * 100% ===
def reduction_pct_arr(b, p):
    b = np.asarray(b, dtype=float)
    p = np.asarray(p, dtype=float)
    out = np.zeros_like(b)
    mask = b > 0
    out[mask] = (b[mask] - p[mask]) / b[mask] * 100.0
    out[out < 0] = 0.0  # 负值置零(可按需删去)
    return out


red_ff = reduction_pct_arr(ff_piv[baseline_label].values, ff_piv[proposed_label].values)
red_fh = reduction_pct_arr(fh_piv[baseline_label].values, fh_piv[proposed_label].values)
red_hh = reduction_pct_arr(hh_piv[baseline_label].values, hh_piv[proposed_label].values)

# === 绘图 ===
x = np.arange(len(param_order))
bar_w = 0.38

fig, ax_bar = plt.subplots(figsize=(16, 10))

# Baseline 堆叠 (保持不变)
b_ff = ff_piv[baseline_label].values
b_fh = fh_piv[baseline_label].values
b_hh = hh_piv[baseline_label].values
b0 = ax_bar.bar(x - bar_w / 2, b_ff, width=bar_w, color=TYPE_COLORS[0])
b1 = ax_bar.bar(x - bar_w / 2, b_fh, width=bar_w, bottom=b_ff, color=TYPE_COLORS[1])
b2 = ax_bar.bar(x - bar_w / 2, b_hh, width=bar_w, bottom=b_ff + b_fh, color=TYPE_COLORS[2])

# Collision-aware 堆叠（★修改为斜向阴影，不再使用透明度区分）
p_ff = ff_piv[proposed_label].values
p_fh = fh_piv[proposed_label].values
p_hh = hh_piv[proposed_label].values
p0 = ax_bar.bar(
    x + bar_w / 2,
    p_ff,
    width=bar_w,
    color=TYPE_COLORS[0],
    hatch="///",
    edgecolor="black",
    linewidth=0.4,
)
p1 = ax_bar.bar(
    x + bar_w / 2,
    p_fh,
    width=bar_w,
    bottom=p_ff,
    color=TYPE_COLORS[1],
    hatch="///",
    edgecolor="black",
    linewidth=0.4,
)
p2 = ax_bar.bar(
    x + bar_w / 2,
    p_hh,
    width=bar_w,
    bottom=p_ff + p_fh,
    color=TYPE_COLORS[2],
    hatch="///",
    edgecolor="black",
    linewidth=0.4,
)

# ★修改 ②：左轴名称
ax_bar.set_ylabel("Total Collisions", fontsize=15)

ax_bar.set_xlabel("Agent Number | Coverage Ratio", fontsize=15)
ax_bar.set_xticks(x, param_order, rotation=30, ha="right", fontsize=9)
ax_bar.grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.6)

# 右轴：改进折线
ax_line = ax_bar.twinx()

(line_ff,) = ax_line.plot(
    x, red_ff, marker="o", linewidth=2.2, label="F–F Relative Improvement (%)"
)
(line_fh,) = ax_line.plot(
    x, red_fh, marker="s", linewidth=2.2, label="F–H Relative Improvement (%)"
)
(line_hh,) = ax_line.plot(
    x, red_hh, marker="^", linewidth=2.2, label="H–H Relative Improvement (%)"
)

# ★修改 ①：右轴名称 “Relative Improvement”
ax_line.set_ylabel("Relative Improvement (%)", fontsize=15)

ax_line.set_ylim(0, max(60, np.nanmax([red_ff, red_fh, red_hh]) * 1.2))

# === 顶部标题 + 双图例 ===
title_txt = "Collision Type Distribution and Relative Improvement"
ax_bar.set_title(title_txt, pad=60, fontsize=18)


# 图例2：算法 & 折线 + ★补充柱状图颜色含义
legend_algs = [
    Patch(facecolor=TYPE_COLORS[0], label="Baseline F–F"),
    Patch(facecolor=TYPE_COLORS[0], hatch="///", edgecolor="black", label="CA F–F"),
    Patch(facecolor=TYPE_COLORS[1], label="Baseline F–H"),
    Patch(facecolor=TYPE_COLORS[1], hatch="///", edgecolor="black", label="CA F–H"),
    Patch(facecolor=TYPE_COLORS[2], label="Baseline H–H"),
    Patch(facecolor=TYPE_COLORS[2], hatch="///", edgecolor="black", label="CA H–H"),
]

legend_lines = [line_ff, line_fh, line_hh]

leg2 = ax_bar.legend(
    handles=legend_algs + legend_lines,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.08),
    ncol=5,
    frameon=False,
    fontsize=13,
)


# 留出标题与图例空间

# fig.subplots_adjust(top=0.6)

fig.tight_layout()

# plt.tight_layout()
out_path = OUT / "appendix_C2.pdf"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved figure to: {out_path.resolve()}")

# ===============================
# 精简版图（IEEE风格）：三类碰撞的总体减少比例
# ===============================

# 汇总所有配置下的碰撞数量
base_ff_total = ff_piv[baseline_label].sum()
base_fh_total = fh_piv[baseline_label].sum()
base_hh_total = hh_piv[baseline_label].sum()

prop_ff_total = ff_piv[proposed_label].sum()
prop_fh_total = fh_piv[proposed_label].sum()
prop_hh_total = hh_piv[proposed_label].sum()


# 计算总体 reduction (%)
def reduction(b, p):
    if b <= 0:
        return 0
    return (b - p) / b * 100


red_ff_total = reduction(base_ff_total, prop_ff_total)
red_fh_total = reduction(base_fh_total, prop_fh_total)
red_hh_total = reduction(base_hh_total, prop_hh_total)

reductions = [red_ff_total, red_fh_total, red_hh_total]
labels = ["F–F", "F–H", "H–H"]

# IEEE风格颜色：强调前两类飞行冲突，弱化H-H
bar_colors = ["#2F5D8A", "#6F8FAF", "#B8BEC7"]

# 字体与样式
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.linewidth": 0.8,
        "savefig.dpi": 300,
    }
)

fig2, ax = plt.subplots(figsize=(3.6, 2.8))  # 更接近双栏论文尺寸

x = np.arange(len(labels))
bars = ax.bar(x, reductions, width=0.62, color=bar_colors, edgecolor="black", linewidth=0.6)

# 柱顶数值
for bar, val in zip(bars, reductions):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.8,
        f"{val:.1f}%",
        ha="center",
        va="bottom",
        fontsize=10,
    )

# 轴标签（不需要标题，交给论文caption）
ax.set_ylabel("Reduction (%)")
ax.set_xticks(x)
ax.set_xticklabels(labels)

# 范围
ax.set_ylim(0, max(reductions) * 1.22)

# 细灰横向网格
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, color="0.7")
ax.xaxis.grid(False)

# IEEE常见风格：去掉上边框和右边框
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# 保留左下边框并稍微变细
ax.spines["left"].set_linewidth(0.8)
ax.spines["bottom"].set_linewidth(0.8)

fig2.tight_layout()

out_path2 = OUT / "appendix_C1.pdf"
plt.savefig(out_path2, bbox_inches="tight")
plt.close()

print(f"Saved simplified IEEE-style figure to: {out_path2.resolve()}")
