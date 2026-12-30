"""Run the offline M-SET controller on one archived plan selection."""

import argparse
import json
import random
import sys
from contextlib import redirect_stdout

import numpy as np
from .archive import ROOT, METHODS, EXAMPLE, OUT, demands, runs, waypoints

sys.path.insert(0, str(ROOT / "mset"))
from cdca.src.Swarm_Control import Swarm_Control
from cdca.src.Potential_Fields_Collision_Avoidance import Potential_Fields_Collision_Avoidance
from experiments.MeasureSensing import MeasureSensing
from Convert_Target_toCsv import target_to_mission_csv


def measure(sensing, controller, paths):
    result = controller.get_offline_collision_stats()
    fields = ("sensing_mismatch_pct", "undersensing_pct", "oversensing_pct")
    result.update(zip(fields, sensing.measure_sensing(paths)))
    return {k: float(v) for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, default=METHODS[1])
    parser.add_argument("--case", default=EXAMPLE)
    parser.add_argument("--run", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--apf", action="store_true", help="Also run the stochastic controller")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    plans, _ = waypoints(args.method, args.case, args.run)
    folder = OUT / "replay" / args.case / args.method / f"run{args.run}_seed{args.seed}"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "mission.csv"
    target_to_mission_csv(demands().loc[args.case].to_numpy(), str(path), grid_width=16)
    sensing = MeasureSensing(str(path))
    with (folder / "controller.log").open("w", encoding="utf-8") as f, redirect_stdout(f):
        controller = Swarm_Control(plans, Potential_Fields_Collision_Avoidance(visualise=False))
        results = {"before_pf": measure(sensing, controller, plans)}
        if args.apf:
            controller.detect_potential_collisions()
            results["after_pf"] = measure(sensing, controller, controller.plans)
    df = runs()
    reference = df[
        (df.method == args.method) & (df.case_name == args.case) & (df.source_run_id == args.run)
    ].set_index("stage")
    differences = {
        stage: {
            k: round(value - float(reference.loc[stage, k]), 8)
            for k, value in row.items()
            if k in reference and abs(value - float(reference.loc[stage, k])) > 1e-8
        }
        for stage, row in results.items()
    }
    report = {
        "parameters": vars(args),
        "measured": results,
        "measured_minus_archive_nonzero": differences,
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(folder, differences)


if __name__ == "__main__":
    main()
