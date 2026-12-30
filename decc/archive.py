"""Readers for the experiment archive and its little-endian plan format."""

import ast
import csv
import gzip
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MAIN = DATA / "main"
OUT = ROOT / "outputs"
METHODS = ("Baseline", "DECC-UAV")
EXAMPLE = "random_2400_0.5_01"


def runs():
    df = pd.read_csv(MAIN / "runs.csv")
    df["coverage"] = df.case_name.str.split("_").str[2].astype(float)
    df["task_completion_pct"] = 100 - df.undersensing_pct
    df["duration_per_uav"] = (
        df.total_duration_of_flights + df.total_hover_duration
    ) / df.num_drones
    return df


def demands():
    return pd.read_csv(MAIN / "demand.csv", index_col=0)


def targets():
    with gzip.open(MAIN / "targets.u8.gz") as f:
        return np.frombuffer(f.read(), dtype="u1").reshape(-1, 256, 96)


def blocks(method):
    """Iterate over agent IDs, decoded bytes and record metadata."""
    dim, mode = {METHODS[0]: (256, 1), METHODS[1]: (24576, 0)}[method]
    with (MAIN / (method + ".agent_zlib")).open("rb") as f:
        for agent in range(128):
            idx, size = struct.unpack("<II", f.read(8))
            block = zlib.decompress(f.read(size))
            header = struct.unpack_from("<IIB", block)
            if idx != agent or header != (160, dim, mode):
                raise ValueError(f"Incorrect plan block for agent {agent}: {header}")
            width = dim if mode else dim // 8
            if len(block) != 9 + 160 * (8 + width):
                raise ValueError("Truncated or excess plan data")
            yield idx, block, width
        if f.read(1):
            raise ValueError("Unexpected plan data after agent 127")


def agents(method):
    """Yield one agent at a time. Avoid dense expansion of all occupancy plans."""
    for idx, block, width in blocks(method):
        entries = np.frombuffer(block, dtype=[("cost", "<f8"), ("vec", "u1", width)], offset=9)
        values = entries["vec"]
        if method == METHODS[1]:
            values = np.unpackbits(values, axis=1, bitorder="little")
        yield idx, entries["cost"], values


def routes():
    """Both methods index the same physical candidates."""
    vectors = np.stack([v for _, _, v in agents("Baseline")])
    with gzip.open(MAIN / "orders.csv.gz", "rt", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        stations = np.array(next(reader)[1:], dtype=int)
        orders = {
            int(row[0].split("_")[1]): [ast.literal_eval(s) for s in row[1:]] for row in reader
        }
    return vectors, orders, stations


def selections():
    return pd.read_csv(MAIN / "selections.csv.gz")


def waypoints(method, case=EXAMPLE, run=0):
    trace = selections()
    rows = trace[(trace.method == method) & (trace.case_name == case) & (trace.Run == run)]
    if rows.empty:
        raise ValueError(f"No archived selection for {method}, {case}, run {run}. See configs.csv")
    chosen = rows.sort_values("Iteration").iloc[-1]
    vectors, orders, stations = routes()
    plans = []
    for agent in range(128):
        plan = int(chosen[f"agent-{agent}"])
        values = vectors[agent, plan]
        points = [
            [[int(c) % 16, int(c) // 16], float(values[c])]
            for c in orders[plan][agent]
            if values[c] > 0
        ]
        plans.append(points or [[[0, 0], 0.0]])
    return plans, stations
