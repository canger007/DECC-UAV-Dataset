from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


from .archive import OUT, MAIN

OUTPUT = OUT / "fig5.pdf"
QA = OUT / "matched"
METHODS = ("Baseline", "DECC-UAV")
METRICS = ("efficiency", "risk", "energy")
TOLERANCE_PP = 1.0
BIN_EDGES = np.arange(40, 71, 5)
BOOTSTRAPS = 20000


def read_method(method):
    records = {}
    with (MAIN / "runs.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] != method:
                continue
            if row["stage"] != "before_pf":
                continue
            key = (row["case_name"], int(row["source_run_id"]))
            if key in records:
                raise ValueError(f"Duplicate experiment key: {key}")
            if float(row["num_drones"]) != 128:
                raise ValueError(f"Unexpected UAV count: {key}")
            records[key] = np.array(
                [
                    100.0 - float(row["undersensing_pct"]),
                    float(row["risk_of_collision"]) * 100.0,
                    (float(row["total_duration_of_flights"]) + float(row["total_hover_duration"]))
                    / 128.0,
                ]
            )
            if not np.all(np.isfinite(records[key])):
                raise ValueError(f"Non-finite metrics: {key}")
    return records


def load_pairs():
    baseline, decc = map(read_method, METHODS)
    if baseline.keys() != decc.keys():
        raise ValueError("Methods do not cover identical scenario/run keys")
    return [(key, np.stack([baseline[key], decc[key]])) for key in sorted(baseline)]


def summarize(pairs, tolerance):
    matched = [
        (key, values)
        for key, values in pairs
        if abs(values[0, 0] - values[1, 0]) <= tolerance + 1e-9
    ]
    result = []
    rng = np.random.default_rng(20260922)
    for low, high in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        selected = [(key, values) for key, values in matched if low <= values[:, 0].mean() < high]
        grouped = {}
        for key, values in selected:
            grouped.setdefault(key[0], []).append(values)
        if not grouped:
            result.append({"low": int(low), "high": int(high), "pairs": 0, "scenarios": 0})
            continue
        # Repeated runs are averaged within each scenario-bin; scenarios then get equal weight.
        scenario_means = np.stack([np.mean(values, axis=0) for values in grouped.values()])
        average = scenario_means.mean(axis=0)
        n = len(scenario_means)
        ci = None
        reduction_ci = None
        if n > 1:
            # The same scenario draws are used for both methods to preserve pairing.
            sampled = scenario_means[rng.integers(0, n, size=(BOOTSTRAPS, n))].mean(axis=1)
            ci = np.quantile(sampled, [0.025, 0.975], axis=0)
            reduction_samples = (sampled[:, 0, 1:] - sampled[:, 1, 1:]) / sampled[:, 0, 1:] * 100
            reduction_ci = np.quantile(reduction_samples, [0.025, 0.975], axis=0)
        result.append(
            {
                "low": int(low),
                "high": int(high),
                "pairs": len(selected),
                "scenarios": n,
                "mean": average.tolist(),
                "ci": None if ci is None else ci.tolist(),
                "reduction_pct": (
                    (average[0, 1:] - average[1, 1:]) / average[0, 1:] * 100
                ).tolist(),
                "reduction_ci": None if reduction_ci is None else reduction_ci.tolist(),
                "max_pair_gap_pp": max(abs(v[0, 0] - v[1, 0]) for _, v in selected),
                "scenario_names": list(grouped),
            }
        )
    return matched, result


def plot(summary):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.16, wspace=0.28)
    colors = ("#386b91", "#be553c")
    markers = ("s", "o")
    line_styles = ("--", "-")
    labels = [f"{row['low']}-{row['high']}%" for row in summary]
    for ax, metric_index, title, ylabel in zip(
        axes,
        (1, 2),
        ("(a) Collision risk", "(b) Energy Consumption"),
        ("Collision risk (%)", "Energy Consumption (%)"),
    ):
        ax.set_title(title, pad=12)
        top = max(
            np.asarray(row["ci"])[1, :, metric_index].max()
            if row["ci"] is not None
            else np.asarray(row["mean"])[:, metric_index].max()
            for row in summary
        )
        ax.set_ylim(0, 100 if metric_index == 2 else top * 1.12)
        ax.set_xlim(-0.55, len(summary) - 0.45)
        ax.set_xticks(range(len(summary)), labels)
        ax.set_xlabel("Sensing efficiency (%)", labelpad=8)
        ax.set_ylabel(ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        for method in range(2):
            ax.plot(
                range(len(summary)),
                [row["mean"][method][metric_index] for row in summary],
                color=colors[method],
                linestyle=line_styles[method],
                linewidth=1.5,
                zorder=2,
            )
        for i, row in enumerate(summary):
            average = np.asarray(row["mean"])
            ci = None if row["ci"] is None else np.asarray(row["ci"])
            for method in range(2):
                value = average[method, metric_index]
                error = (
                    None
                    if ci is None
                    else np.array(
                        [
                            [value - ci[0, method, metric_index]],
                            [ci[1, method, metric_index] - value],
                        ]
                    )
                )
                ax.errorbar(
                    i,
                    value,
                    yerr=error,
                    fmt=markers[method],
                    color=colors[method],
                    markersize=6.5,
                    markerfacecolor="white" if row["scenarios"] == 1 else colors[method],
                    markeredgewidth=1.2,
                    capsize=3,
                    elinewidth=1.2,
                    zorder=3,
                )
    for ax in axes:
        ax.legend(
            [
                Line2D(
                    [],
                    [],
                    marker=markers[i],
                    color=colors[i],
                    linestyle=line_styles[i],
                    markersize=6.4,
                )
                for i in range(2)
            ],
            METHODS,
            loc="lower right",
            bbox_to_anchor=(0.985, 0.039),
            ncol=2,
            fontsize=9.5,
            handlelength=1.8,
            handletextpad=0.65,
            columnspacing=1.6,
            borderpad=0.25,
            borderaxespad=0.2,
            frameon=False,
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUTPUT,
        metadata={
            "Title": "Safety and energy at matched sensing efficiency",
            "Creator": Path(__file__).name,
        },
    )
    fig.savefig(QA / "preview.png", dpi=180)
    plt.close(fig)


def main():
    pairs = load_pairs()
    # Both methods share one reference maximum, computed before matching or binning.
    energy_reference = max(float(values[:, 2].max()) for _, values in pairs)
    if energy_reference <= 0:
        raise ValueError("Energy normalization requires a positive reference maximum")
    for _, values in pairs:
        values[:, 2] = values[:, 2] / energy_reference * 100.0
    matched, summary = summarize(pairs, TOLERANCE_PP)
    assert len(pairs) == 420 and len(matched) == 58
    assert [s["pairs"] for s in summary] == [1, 6, 16, 10, 8, 13]
    assert [s["scenarios"] for s in summary] == [1, 4, 8, 4, 5, 8]
    assert all(s["max_pair_gap_pp"] <= TOLERANCE_PP + 1e-9 for s in summary)
    plot(summary)
    sensitivity = {}
    for tolerance in (0.0, 2.0):
        selected, bins = summarize(pairs, tolerance)
        sensitivity[str(tolerance)] = {
            "matched_pairs_all_efficiencies": len(selected),
            "bins": bins,
        }
    report = {
        "methods": METHODS,
        "metric_order": METRICS,
        "tolerance_pp": TOLERANCE_PP,
        "bootstrap_draws": BOOTSTRAPS,
        "bootstrap_seed": 20260922,
        "energy_normalization": {
            "formula": "100 * mean_duration_per_UAV / global_before_pf_maximum",
            "reference_maximum": energy_reference,
            "reference_records": 2 * len(pairs),
            "scope": "Both methods; all before_pf records before matching or binning",
        },
        "pairs_before_matching": len(pairs),
        "matched_pairs_all_efficiencies": len(matched),
        "displayed_pairs": sum(s["pairs"] for s in summary),
        "bin_membership": "lower inclusive, upper exclusive; assigned by pair-mean SE",
        "summary": summary,
        "sensitivity": sensitivity,
    }
    (QA / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Matched {len(matched)} of {len(pairs)} pairs, {report['displayed_pairs']} displayed")


if __name__ == "__main__":
    main()
