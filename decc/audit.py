"""Compare planning records to direct cell-level accounting over archived choices."""

import numpy as np

from .archive import agents, demands, runs, selections, routes, OUT


def compare():
    maps = demands()
    vectors, orders, stations = routes()
    trace = selections()
    selected = trace[trace.Iteration == 14].copy()
    selected.rename(columns={"Run": "source_run_id"}, inplace=True)
    keys = ["method", "case_name", "source_run_id"]
    before = runs().query("stage == 'before_pf'")
    combined = before.merge(selected, on=keys, how="left", validate="one_to_one")
    covered = combined["agent-0"].notna()
    # Compact cell counts for two other interpretations of sensing.
    # Preserve repeated visits in the path reader. One slot of occupancy in the
    # original exporter corresponds to 20 seconds, or 1/3 of a demand unit.
    dwell = vectors.copy()
    for k, per_agent in orders.items():
        for agent, order in enumerate(per_agent):
            if len(order) != len(set(order)):
                dwell[agent, k] *= np.bincount(order, minlength=256).astype("u1")
    counts = np.stack(
        [v.reshape(160, 256, 96).sum(axis=2, dtype=np.uint8) for _, _, v in agents("DECC-UAV")]
    )
    direct, visits, occupancy = [], [], []
    for _, row in combined[covered].iterrows():
        choices = row[[f"agent-{a}" for a in range(128)]].to_numpy(dtype=int)
        candidate = vectors[np.arange(128), choices]
        demand = maps.loc[row.case_name].to_numpy()
        received = candidate.sum(axis=0)
        unserved = np.maximum(demand - received, 0).sum()
        direct.append(100.0 - round(float(unserved) / float(demand.sum()) * 100, 2))
        served = dwell[np.arange(128), choices].sum(axis=0)
        missing = np.maximum(demand.astype(float) - served, 0).sum()
        visits.append(100.0 - round(float(missing) / float(demand.sum()) * 100, 2))
        slots = counts[np.arange(128), choices].sum(axis=0)
        occupancy.append(np.minimum(demand * 3, slots).sum() * 100 / (3 * demand.sum()))
    result = combined[keys + ["task_completion_pct"]].copy()
    result["has_trace"] = covered
    result.loc[covered, "direct_cell_pct"] = direct
    result.loc[covered, "waypoint_pct"] = visits
    result.loc[covered, "occupancy_pct"] = occupancy
    result["difference_pp"] = (result.direct_cell_pct - result.task_completion_pct).round(6)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    df = compare()
    df.to_csv(OUT / "sensing_audit.csv", index=False, float_format="%.6f")
    print(df.groupby("method").difference_pp.agg(["count", "min", "mean", "max"]))
    for name in ["waypoint_pct", "occupancy_pct"]:
        gap = df[name] - df.task_completion_pct
        print(name, "differences above 0.01 pp:", (gap.abs() > 0.01).sum())
    print(f"{df.has_trace.sum()} selections available, {len(df) - df.has_trace.sum()} missing.")
    print(f"{(df.difference_pp.abs() > 0.01).sum()} differ by more than 0.01 percentage point.")


if __name__ == "__main__":
    main()
