"""Map examples, outdoor planning data and the two paper tables."""

import ast
import json

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from .archive import DATA, MAIN, METHODS, OUT, demands


def maps():
    df = demands()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.55), layout="constrained")
    cmap = LinearSegmentedColormap.from_list(
        "slots", ["#ffffff", "#c2dbe7", "#86b6cc", "#528cae", "#2d6387", "#163b5d"]
    )
    for ax, ratio in zip(axes, [0.3, 0.7]):
        demand = df.loc[f"random_2400_{ratio}_02"].to_numpy().reshape(16, 16)
        image = ax.pcolormesh(
            demand, cmap=cmap, vmin=0, vmax=50, edgecolors="#dddddd", linewidth=0.25
        )
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Coverage {ratio} ({np.count_nonzero(demand)} cells)")
    fig.colorbar(image, ax=axes, shrink=0.79, label="Sensing demand (slots)")
    fig.savefig(OUT / "fig3.pdf")
    plt.close(fig)


def outdoor():
    folder = DATA / "outdoor"
    individual = pd.read_csv(folder / "per_uav.csv")
    overall = pd.read_csv(folder / "overall.csv").set_index("method")
    totals = individual.groupby("method")[["distance_m", "battery_drop_pp"]].sum()
    np.testing.assert_allclose(totals, overall.loc[totals.index, totals.columns])
    totals.to_csv(OUT / "table5_totals.csv", float_format="%.1f")
    plans = pd.read_csv(folder / "generated-plans-Drone16cell.csv.gz", index_col=0)
    records = []
    for method, tag in zip(METHODS, ["Baseline", "CA"]):
        choices = pd.read_csv(folder / f"selected-plans-{tag}.csv").iloc[0]
        for j in range(4):
            agent = f"agent_{j}"
            idx = int(choices[f"agent-{j}"])
            order = ast.literal_eval(plans.loc[f"order_{idx}", agent])
            dwell = ast.literal_eval(plans.loc[f"plan_{idx}", agent])
            for step, cell in enumerate(order):
                records.append(
                    [
                        method,
                        j + 1,
                        idx,
                        int(plans.loc["station", agent]),
                        step + 1,
                        cell,
                        dwell[cell],
                    ]
                )
    pd.DataFrame(
        records, columns=["method", "uav", "plan", "station", "visit", "cell", "dwell"]
    ).to_csv(OUT / "outdoor_planned_visits.csv", index=False)


def communication():
    folder = DATA / "communication"
    audit = json.loads((folder / "bit_encoding_audit.json").read_text())
    summary = pd.read_csv(folder / "paired_summary.csv")
    rows = summary.iloc[:5].copy()
    for method in METHODS:
        log = json.loads((folder / f"{method}.json").read_text())
        check = json.loads((folder / f"{method}.validation.json").read_text())
        assert log["all_tasks_and_returns_completed"] and check["landing_events_verified"] == 128
        alloc = audit[method]["adaptive_encoded_bytes"]
        execution = sum(log["application_payload_bytes"].values())
        assert execution == log["total_application_payload_bytes"]
        values = [
            alloc / 1e6,
            execution / 1e6,
            (alloc + execution) / 1e6,
            (MAIN / f"{method}.agent_zlib").stat().st_size / 1e6,
            log["peak_live_state_intent_cache_bytes"] / 1e3,
        ]
        np.testing.assert_allclose(values, rows[method].to_numpy())
        rows[method] = values
    rows.to_csv(OUT / "table4.csv", index=False, float_format="%.6f")


def main():
    OUT.mkdir(exist_ok=True)
    maps()
    communication()
    outdoor()
    print("Demand maps, communication costs and outdoor totals checked.")


if __name__ == "__main__":
    main()
