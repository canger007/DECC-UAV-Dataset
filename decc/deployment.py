"""Deployment results from the map-level before/after APF observations."""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mpltern  # noqa: F401 -- registers the ternary projection
from .archive import OUT, runs

USE_WINSOR = True
LOW_Q, HIGH_Q = 0.05, 0.95
EPS = 1e-12
COLORMAP = "viridis"
METHOD_SHAPE = {"DECC-UAV": "s", "Baseline": "o"}
STAGE_FILL = {"after_pf": "filled", "before_pf": "hollow"}


def extract_coverage(epos_folder: str) -> float:
    """
    Extract coverage ratio like 0.3 / 0.4 / 0.5 from folder name.
    Works for patterns like:
      EPOS_random_200_0.3
      EPOS_random_2400_0.5_01
    """
    s = str(epos_folder)
    m = re.search(r"_(0\.\d+)(?:_|$)", s)
    if m:
        return float(m.group(1))
    m2 = re.search(r"(0\.\d+)", s)
    return float(m2.group(1)) if m2 else np.nan


def winsor_bounds(x: pd.Series, low_q=0.05, high_q=0.95):
    return float(x.quantile(low_q)), float(x.quantile(high_q))


def minmax_to_unit(x: pd.Series, lo: float, hi: float) -> pd.Series:
    x_clip = x.clip(lo, hi)
    return (x_clip - lo) / (hi - lo + EPS)


def build_shares(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build ternary shares (S_share, E_share, Q_share) from raw metrics.

    Safety score:
        C~ = log(1 + collisions)
        S* = 1 - minmax(C~)
    Energy score:
        E* = 1 - minmax(hover_duration)
    Sensing score:
        Q* = minmax(task_completion_pct)
    Shares:
        S = S*/(S*+E*+Q*), etc. so S+E+Q=1
    """
    out = df.copy()
    out["coverage"] = out["epos_folder"].apply(extract_coverage)

    C = out["number_of_collisions"].astype(float)
    H = out["total_hover_duration"].astype(float)
    T = out["task_completion_pct"].astype(float)

    C_log = np.log1p(C)

    if USE_WINSOR:
        c_lo, c_hi = winsor_bounds(pd.Series(C_log), LOW_Q, HIGH_Q)
        h_lo, h_hi = winsor_bounds(pd.Series(H), LOW_Q, HIGH_Q)
        t_lo, t_hi = winsor_bounds(pd.Series(T), LOW_Q, HIGH_Q)
    else:
        c_lo, c_hi = float(C_log.min()), float(C_log.max())
        h_lo, h_hi = float(H.min()), float(H.max())
        t_lo, t_hi = float(T.min()), float(T.max())

    C_norm = minmax_to_unit(pd.Series(C_log), c_lo, c_hi)
    S_star = 1.0 - C_norm

    H_norm = minmax_to_unit(pd.Series(H), h_lo, h_hi)
    E_star = 1.0 - H_norm

    Q_star = minmax_to_unit(pd.Series(T), t_lo, t_hi)

    den = (S_star + E_star + Q_star) + EPS
    out["S_share"] = S_star / den
    out["E_share"] = E_star / den
    out["Q_share"] = Q_star / den

    return out


def marker_style(method: str, stage: str):
    shape = METHOD_SHAPE.get(method, "o")
    fill = STAGE_FILL.get(stage, "filled")
    return shape, (fill == "hollow")


def pareto_front_2d(df: pd.DataFrame, xcol: str, ycol: str) -> pd.DataFrame:
    """
    Pareto front for:
      minimize xcol, maximize ycol

    Algorithm:
      1) sort by x ascending, then y descending
      2) scan; keep a point if its y is strictly greater than the best y so far
    Returns Pareto points sorted by x ascending (deduplicated for plotting).
    """
    d = df[[xcol, ycol]].copy()
    d = d.dropna()
    d = d.sort_values([xcol, ycol], ascending=[True, False]).reset_index(drop=True)

    best_y = -np.inf
    keep_idx = []
    for i, y in enumerate(d[ycol].to_numpy()):
        if y > best_y + 1e-12:
            keep_idx.append(i)
            best_y = y

    front = d.iloc[keep_idx].copy()

    # Optional: if multiple points share identical x, keep the max y (already ensured by sorting)
    front = front.drop_duplicates(subset=[xcol], keep="first")
    front = front.sort_values(xcol).reset_index(drop=True)
    return front


def plot_main_ternary(df: pd.DataFrame, out_png: str, out_pdf: str = None):
    fig = plt.figure(figsize=(12.0, 7.8))  # wider to avoid colorbar blocking labels
    ax = fig.add_subplot(projection="ternary")
    # ============================================================
    ax.set_tlabel("Safety", fontsize=15)
    ax.set_llabel("Energy Efficiency", fontsize=15)
    ax.set_rlabel("Sensing Efficiency", fontsize=15)

    # Color each vertex label and its clockwise edge with the same color.
    # This makes the correspondence between each vertex objective and its visual guide clearer.
    axis_colors = {
        "safety": "#4C78A8",  # blue
        "energy": "#F58518",  # orange
        "sensing": "#54A24B",  # green
    }

    # Color vertex labels
    ax.taxis.label.set_color(axis_colors["safety"])
    ax.laxis.label.set_color(axis_colors["energy"])
    ax.raxis.label.set_color(axis_colors["sensing"])

    # Color the clockwise edge of each vertex.
    # In mpltern, the visible triangle sides are usually named:
    #   "tside", "lside", "rside"
    # The mapping below follows the clockwise-edge rule:
    #   top vertex    -> right side
    #   left vertex   -> top side
    #   right vertex  -> left side
    clockwise_edge_color_map = {
        "lside": axis_colors["safety"],
        "rside": axis_colors["energy"],
        "tside": axis_colors["sensing"],
    }

    for spine_name, color in clockwise_edge_color_map.items():
        if spine_name in ax.spines:
            ax.spines[spine_name].set_color(color)
            ax.spines[spine_name].set_linewidth(1.6)

    # ============================================================

    cov = df["coverage"].astype(float)
    cov_min, cov_max = float(np.nanmin(cov)), float(np.nanmax(cov))
    norm = plt.Normalize(vmin=cov_min, vmax=cov_max)
    cmap = plt.get_cmap(COLORMAP)

    for (method, stage), d in df.groupby(["method", "stage"]):
        shape, hollow = marker_style(method, stage)
        colors = cmap(norm(d["coverage"].astype(float)))

        if hollow:
            ax.scatter(
                d["S_share"],
                d["E_share"],
                d["Q_share"],
                marker=shape,
                s=70,
                alpha=0.95,
                facecolors="none",
                edgecolors=colors,
                linewidths=1.2,
                label=f"{method} | {'Before APF' if hollow else 'After APF'}",
            )
        else:
            ax.scatter(
                d["S_share"],
                d["E_share"],
                d["Q_share"],
                marker=shape,
                s=70,
                alpha=0.90,
                c=colors,
                edgecolors="black",
                linewidths=0.4,
                label=f"{method} | {'Before APF' if hollow else 'After APF'}",
            )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.10)  # slightly thinner and farther
    cbar.set_label("Coverage ratio", rotation=90)

    ax.grid(True, linewidth=0.8, alpha=0.6)
    from matplotlib.patches import Ellipse

    focus = df[(df.method == "DECC-UAV") & (df.stage == "before_pf") & (df.coverage == 0.5)][
        ["S_share", "E_share", "Q_share"]
    ].to_numpy()
    xy = ax.transData.inverted().transform(ax.transTernaryAxes.transform(focus))
    low, high = xy.min(axis=0), xy.max(axis=0)
    ax.add_patch(
        Ellipse(
            (high + low) / 2,
            *(1.45 * (high - low) + 0.055),
            edgecolor="#943e30",
            fill=False,
            linewidth=1.4,
            linestyle="--",
        )
    )
    ax.legend(loc="upper right", frameon=True, ncols=1)

    fig.tight_layout()
    fig.savefig(out_png)
    if out_pdf:
        fig.savefig(out_pdf)
    plt.close(fig)


# =========================
# 4) Plot: Auxiliary 2D (+ Pareto)
# =========================
def plot_aux_with_pareto(
    df: pd.DataFrame,
    xcol: str,
    ycol: str,
    xlabel: str,
    ylabel: str,
    out_png: str,
    out_pdf: str = None,
    pareto_label: str = "Pareto front (min x, max y)",
):
    fig, ax = plt.subplots(figsize=(8.6, 6.6))

    cov = df["coverage"].astype(float)
    cov_min, cov_max = float(np.nanmin(cov)), float(np.nanmax(cov))
    norm = plt.Normalize(vmin=cov_min, vmax=cov_max)
    cmap = plt.get_cmap(COLORMAP)

    # Scatter points
    for (method, stage), d in df.groupby(["method", "stage"]):
        shape, hollow = marker_style(method, stage)
        colors = cmap(norm(d["coverage"].astype(float)))

        if hollow:
            ax.scatter(
                d[xcol],
                d[ycol],
                marker=shape,
                s=70,
                alpha=0.95,
                facecolors="none",
                edgecolors=colors,
                linewidths=1.2,
                label=f"{method} | {'Before APF' if hollow else 'After APF'}",
            )
        else:
            ax.scatter(
                d[xcol],
                d[ycol],
                marker=shape,
                s=70,
                alpha=0.90,
                c=colors,
                edgecolors="black",
                linewidths=0.4,
                label=f"{method} | {'Before APF' if hollow else 'After APF'}",
            )

    # Pareto front (global over all points)
    front = pareto_front_2d(df, xcol=xcol, ycol=ycol)

    # Highlight Pareto points (bigger, black edge)
    ax.scatter(
        front[xcol],
        front[ycol],
        s=120,
        marker="D",  # diamond highlight
        facecolors="none",
        edgecolors="black",
        linewidths=1.6,
        zorder=6,
        label="Pareto-optimal",
    )

    # Connect Pareto points
    ax.plot(
        front[xcol].to_numpy(),
        front[ycol].to_numpy(),
        linewidth=2.0,
        color="black",
        alpha=0.9,
        zorder=5,
        label=pareto_label,
    )

    # Colorbar for coverage
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Coverage ratio", rotation=90)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linewidth=0.8, alpha=0.6)
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(out_png)
    if out_pdf:
        fig.savefig(out_pdf)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = runs()
    df["epos_folder"] = "EPOS_" + df.case_name
    values = ["number_of_collisions", "total_hover_duration", "task_completion_pct"]
    data = build_shares(
        df.groupby(["epos_folder", "stage", "method"], as_index=False)[values].mean()
    )
    data.to_csv(OUT / "fig7_points.csv", index=False)
    plot_main_ternary(data, OUT / "fig7c.png", OUT / "fig7c.pdf")
    for letter, x, label in [
        ("a", values[0], "Potential collision events"),
        ("b", values[1], "Total hover duration"),
    ]:
        plot_aux_with_pareto(
            data,
            x,
            values[2],
            label,
            "Sensing efficiency (%)",
            OUT / f"fig7{letter}.png",
            OUT / f"fig7{letter}.pdf",
            pareto_label="Pareto front",
        )


if __name__ == "__main__":
    main()
