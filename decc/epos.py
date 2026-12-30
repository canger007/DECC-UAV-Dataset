"""Export the archived candidate libraries, optionally start an external I-EPOS."""

import argparse
import gzip
import pandas as pd
import shutil
import subprocess
from pathlib import Path

from .archive import EXAMPLE, METHODS, OUT, ROOT, agents, demands, targets, selections, DATA


def prepare(method, case, n=128):
    maps = demands()
    row = maps.index.get_loc(case)
    baseline = method == "Baseline"
    name = "Drone256cell" if baseline else "Drone256cell_CA"
    target = maps.iloc[row].to_numpy() if baseline else targets()[row].ravel()
    folder = OUT / "epos" / case / method
    if n != 128:
        folder = folder / f"preview-{n}"
    data = folder / "datasets" / name
    data.mkdir(parents=True, exist_ok=True)
    (folder / "log").mkdir(exist_ok=True)
    (folder / "conf").mkdir(exist_ok=True)
    for path in (ROOT / "epos/conf").glob("*"):
        shutil.copyfile(path, folder / "conf" / path.name)
    props = (ROOT / f"epos/configs/{method}.properties").read_text(encoding="utf-8")
    props = props.replace("numAgents=128", f"numAgents={n}")
    (folder / "conf/epos.properties").write_text(props, encoding="utf-8")
    goal = ",".join(str(float(x)) for x in target)
    (data / "current_target.target").write_text(goal + "\n", encoding="ascii")
    # DECC-UAV uses 0,1. The baseline uses integer-valued floating point text.
    for a, costs, plans in agents(method):
        if a >= n:
            break
        with (data / f"agent_{a}.plans").open("w", newline="\n", encoding="ascii") as f:
            for cost, plan in zip(costs, plans):
                if baseline:
                    values = ",".join(str(float(x)) for x in plan)
                else:
                    values = ",".join((plan + 48).tobytes().decode("ascii"))
                f.write(f"{float(cost)}:{values}\n")
    print(f"Exported {n} agents to {folder}")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default=EXAMPLE)
    parser.add_argument("--method", choices=METHODS, default=METHODS[0])
    parser.add_argument(
        "--preview", action="store_true", help="Export two agents for inspection only"
    )
    parser.add_argument("--jar", type=Path, help="Run this trusted I-EPOS jar after export")
    parser.add_argument("--trace", type=Path, help="Compiled trace classes directory")
    args = parser.parse_args()
    if args.jar and (not args.jar.is_file() or args.preview):
        parser.error("Use an existing jar without --preview")
    if args.trace and (not args.jar or not (args.trace / "agent/CostTrace.class").is_file()):
        parser.error("Provide --jar and a compiled trace directory")
    folder = prepare(args.method, args.case, 2 if args.preview else 128)
    if args.jar:
        import os

        cmd = ["java", "-Xmx6g"]
        if args.trace:
            cp = os.pathsep.join(str(p.resolve()) for p in (args.trace, args.jar))
            cmd += ["-cp", cp, "experiment.IEPOSExperiment"]
        else:
            cmd += ["-jar", str(args.jar.resolve())]
        subprocess.run(cmd, cwd=folder, check=True)
        history = selections()
        reference = history[
            (history.method == args.method) & (history.case_name == args.case) & (history.Run == 0)
        ].iloc[:, 2:]
        path = max(
            (folder / "output").glob("*/selected-plans.csv"), key=lambda f: f.stat().st_mtime_ns
        )
        if not reference.empty:
            frame = pd.read_csv(path)
            print(
                "All run-0 choices match archive:", frame.equals(reference.reset_index(drop=True))
            )
        else:
            print("No archived choices for comparison.")
        if args.trace and args.case == EXAMPLE:
            packet_file = DATA / "communication" / (args.method + "_EPOS.bin.gz")
            with gzip.open(packet_file) as a, (folder / "messages.bin").open("rb") as b:
                print("All serialized packets match archive:", a.read() == b.read())


if __name__ == "__main__":
    main()
