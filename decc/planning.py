from __future__ import annotations

import csv
import math

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
from .archive import OUT as OUT_DIR, runs

OUT_PATH = OUT_DIR / "fig4.pdf"
COVERAGES = [0.3, 0.4, 0.5, 0.6, 0.7]
METHOD_ROWS = ["DECC-UAV", "Baseline", "Improvement"]
EPS = 1e-6


def load_before_pf_raw():
    frame = runs().query("stage == 'before_pf'")
    grouped = frame.groupby(["method", "coverage"]).mean(numeric_only=True)
    return {
        key: {"collision_risk": row.risk_of_collision, "average_energy": row.duration_per_uav}
        for key, row in grouped.iterrows()
    }


def load_sensing_efficiency():
    frame = runs().query("stage == 'before_pf'")
    return frame.groupby(["method", "coverage"]).task_completion_pct.mean().to_dict()


def log_normalize(values: np.ndarray) -> np.ndarray:
    max_value = float(np.nanmax(values))
    if max_value <= 0:
        return np.zeros_like(values)
    return np.log(values + 1.0) / math.log(max_value + 1.0)


def relative_improvement(
    decc: np.ndarray,
    baseline: np.ndarray,
    *,
    higher_is_better: bool,
) -> np.ndarray:
    if higher_is_better:
        return (decc - baseline) / baseline * 100.0
    return (baseline - decc) / baseline * 100.0


def build_metrics() -> dict[str, dict[str, np.ndarray | bool | str]]:
    raw = load_before_pf_raw()
    sensing = load_sensing_efficiency()

    sensing_efficiency = np.array(
        [
            [sensing[("DECC-UAV", coverage)] for coverage in COVERAGES],
            [sensing[("Baseline", coverage)] for coverage in COVERAGES],
        ],
        dtype=float,
    )
    collision_risk = np.array(
        [
            [raw[("DECC-UAV", coverage)]["collision_risk"] * 100.0 for coverage in COVERAGES],
            [raw[("Baseline", coverage)]["collision_risk"] * 100.0 for coverage in COVERAGES],
        ],
        dtype=float,
    )
    average_energy = np.array(
        [
            [raw[("DECC-UAV", coverage)]["average_energy"] for coverage in COVERAGES],
            [raw[("Baseline", coverage)]["average_energy"] for coverage in COVERAGES],
        ],
        dtype=float,
    )

    # Aggregate Score is calculated from normalized versions of the three raw metrics.
    sensing_norm = log_normalize(sensing_efficiency)
    collision_norm = log_normalize(collision_risk / 100.0)
    energy_norm = log_normalize(average_energy)
    comprehensive = sensing_norm / ((collision_norm + EPS) * (energy_norm + EPS))
    comprehensive_norm = log_normalize(comprehensive)

    metric_specs = {
        "Sensing Efficiency": (sensing_norm, True, "{:.2f}"),
        "Potential Collision Risk": (collision_norm, False, "{:.2f}"),
        "Average Energy Consumption": (energy_norm, False, "{:.2f}"),
        "Aggregate Score": (comprehensive_norm, True, "{:.2f}"),
    }

    results: dict[str, dict[str, np.ndarray | bool | str]] = {}
    for title, (values, higher_is_better, fmt) in metric_specs.items():
        improvement = relative_improvement(
            values[0],
            values[1],
            higher_is_better=higher_is_better,
        )
        matrix = np.vstack([values, improvement])
        results[title] = {
            "matrix": matrix,
            "higher_is_better": higher_is_better,
            "fmt": fmt,
        }
    return results


def format_cell(value: float, *, is_improvement: bool, fmt: str) -> str:
    if is_improvement:
        return f"{value:+.1f}%"
    return fmt.format(value)


def add_cell_grid(ax: plt.Axes, nrows: int) -> None:
    ax.set_xticks(np.arange(-0.5, len(COVERAGES), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
    ax.grid(which="minor", color="#7d7d7d", linestyle="-", linewidth=1.2)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_color("#7d7d7d")
        spine.set_linewidth(1.1)


PRINT_WARM_COLORS = ["#fff8dc", "#ffebcf", "#ffdbbd", "#f8bfa6", "#db747d"]


def metric_colormap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("print_yellow_to_red", PRINT_WARM_COLORS)


def cell_text_color(rgba) -> str:
    rgb = np.asarray(rgba[:3])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = float(linear @ np.array([0.2126, 0.7152, 0.0722]))
    # Choose the higher-contrast text color on each cell, including dark print tones.
    return "black" if luminance > math.sqrt(0.0525) - 0.05 else "white"


def improvement_colormap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "purple_to_red_improvement",
        [
            (0.0, "#b39acc"),
            (0.25, "#e1d4eb"),
            *[(0.5 + index / 8, color) for index, color in enumerate(PRINT_WARM_COLORS)],
        ],
    )


def draw_metric(
    fig: plt.Figure,
    subplot_spec,
    title: str,
    matrix: np.ndarray,
    fmt: str,
    *,
    show_ylabel: bool,
) -> None:
    raw = matrix[:2]
    improvement = matrix[2]

    panel = subplot_spec.subgridspec(
        2,
        2,
        width_ratios=[24, 1],
        height_ratios=[2, 1],
        wspace=0.08,
        hspace=0.18,
    )
    ax_raw = fig.add_subplot(panel[0, 0])
    ax_imp = fig.add_subplot(panel[1, 0], sharex=ax_raw)
    cax_raw = fig.add_subplot(panel[0, 1])
    cax_imp = fig.add_subplot(panel[1, 1])

    raw_image = ax_raw.imshow(raw, cmap=metric_colormap(), vmin=0.0, vmax=1.0, aspect="auto")
    max_abs_improvement = max(1.0, float(np.max(np.abs(improvement))))
    improvement_norm = TwoSlopeNorm(
        vmin=-max_abs_improvement,
        vcenter=0.0,
        vmax=max_abs_improvement,
    )
    improvement_image = ax_imp.imshow(
        improvement[np.newaxis, :],
        cmap=improvement_colormap(),
        norm=improvement_norm,
        aspect="auto",
    )

    ax_raw.set_title(title, pad=12)
    ax_raw.set_xticks(range(len(COVERAGES)))
    ax_raw.tick_params(axis="x", labelbottom=False)
    ax_raw.set_yticks([0, 1])
    ax_raw.set_yticklabels(METHOD_ROWS[:2])
    ax_raw.set_ylabel("Method" if show_ylabel else "", labelpad=12)
    add_cell_grid(ax_raw, 2)

    ax_imp.set_xticks(range(len(COVERAGES)))
    ax_imp.set_xticklabels([f"{int(c * 100)}%" for c in COVERAGES])
    ax_imp.set_yticks([0])
    ax_imp.set_yticklabels([METHOD_ROWS[2]])
    ax_imp.set_xlabel("Coverage Ratio (%)", labelpad=10)
    add_cell_grid(ax_imp, 1)

    for row in range(raw.shape[0]):
        for col in range(raw.shape[1]):
            ax_raw.text(
                col,
                row,
                format_cell(float(raw[row, col]), is_improvement=False, fmt=fmt),
                ha="center",
                va="center",
                color=cell_text_color(raw_image.cmap(raw_image.norm(raw[row, col]))),
                fontsize=11.5,
            )
    for col in range(improvement.shape[0]):
        ax_imp.text(
            col,
            0,
            format_cell(float(improvement[col]), is_improvement=True, fmt=fmt),
            ha="center",
            va="center",
            color=cell_text_color(improvement_image.cmap(improvement_norm(improvement[col]))),
            fontsize=11.0,
        )

    raw_cbar = fig.colorbar(raw_image, cax=cax_raw)
    raw_cbar.ax.tick_params(labelsize=8)
    raw_cbar.outline.set_edgecolor("#b5b5b5")
    raw_cbar.outline.set_linewidth(0.8)

    imp_cbar = fig.colorbar(improvement_image, cax=cax_imp)
    imp_cbar.ax.tick_params(labelsize=8)
    imp_cbar.outline.set_edgecolor("#b5b5b5")
    imp_cbar.outline.set_linewidth(0.8)


def plot() -> None:
    metrics = build_metrics()
    OUT_DIR.mkdir(exist_ok=True)
    with (OUT_DIR / "fig4_values.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "row", *COVERAGES, "mean"])
        for metric, spec in metrics.items():
            for label, row in zip(METHOD_ROWS, spec["matrix"]):
                writer.writerow([metric, label, *row, row.mean()])
            print(f"{metric}, mean relative improvement: {spec['matrix'][2].mean():.3f}%")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 13.5,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(12.5, 8.6), constrained_layout=False)
    outer = fig.add_gridspec(2, 2, wspace=0.43, hspace=0.48)
    for index, (title, spec) in enumerate(metrics.items()):
        matrix = spec["matrix"]
        assert isinstance(matrix, np.ndarray)
        fmt = str(spec["fmt"])
        draw_metric(fig, outer[index], title, matrix, fmt, show_ylabel=index % 2 == 0)

    fig.subplots_adjust(left=0.12, right=0.95, top=0.93, bottom=0.09)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    plt.close(fig)
    print(OUT_PATH)


if __name__ == "__main__":
    plot()
