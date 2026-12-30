"""Independent message-log audit: bytes, hover service, speed, and landing."""

import sys

sys.dont_write_bytecode = True
import gzip, hashlib, json, struct
import numpy as np
from .archive import OUT, waypoints
from .mission import STATE, INTENT


def audit(result_path):
    result = json.loads(result_path.read_text(encoding="utf-8"))
    plans, _ = waypoints(result["method"], result["target"], result["run"])
    expected = np.zeros((128, 16, 16), np.int64)
    observed = np.zeros_like(expected)
    last_tick = np.full(128, -1, np.int64)
    last_xy = np.zeros((128, 2))
    landed = np.zeros(128, bool)
    maxspeed = 0
    for i, plan in enumerate(plans):
        for cell, minutes in plan:
            key = (i, int(cell[0]), int(cell[1]))
            expected[key] += round(minutes * 60 * result["hz"])
    counts = {k: 0 for k in ["state", "intent", "revision"]}
    sizes = counts.copy()
    digest = hashlib.sha256()
    with gzip.open(str(result_path.with_suffix("")) + ".messages.gz", "rb") as f:
        while True:
            header = f.read(5)
            if not header:
                break
            kind, length = struct.unpack("<BI", header)
            payload = f.read(length)
            assert len(payload) == length
            digest.update(header + payload)
            name = ["state", "intent", "revision"][kind]
            dtype = STATE if kind == 0 else INTENT
            data = np.frombuffer(payload, dtype=dtype)
            sizes[name] += len(payload)
            counts[name] += len(data)
            if kind:
                continue
            ids = data["id"]
            ticks = data["tick"].astype(np.int64)
            xy = np.column_stack((data["x"], data["y"]))
            phases = data["phase"]
            known = last_tick[ids] >= 0
            if known.any():
                elapsed = (ticks[known] - last_tick[ids[known]]) / result["hz"]
                assert (elapsed > 0).all()
                speeds = np.linalg.norm(xy[known] - last_xy[ids[known]], axis=1) / elapsed
                maxspeed = max(maxspeed, float(speeds.max()))
                assert np.all(speeds <= 8.5 + 1e-7)
            last_tick[ids] = ticks
            last_xy[ids] = xy
            hovering = phases == 2
            if hovering.any():
                cells = (xy[hovering] - 50) / 100
                assert np.allclose(cells, np.rint(cells), atol=1e-10)
                cells = np.rint(cells).astype(int)
                assert np.all(expected[ids[hovering], cells[:, 0], cells[:, 1]] > 0)
                np.add.at(observed, (ids[hovering], cells[:, 0], cells[:, 1]), 1)
            landed[ids[phases == 3]] = True
    assert counts == result["message_counts"] and sizes == result["application_payload_bytes"]
    assert digest.hexdigest() == result["message_log_sha256_uncompressed"]
    complete_hover = bool(np.array_equal(observed, expected))
    if result["all_tasks_and_returns_completed"]:
        assert complete_hover and landed.sum() == 128
    output = {
        "method": result["method"],
        "target": result["target"],
        "run": result["run"],
        "bytes_and_counts_verified": True,
        "hash_verified": True,
        "all_requested_hover_verified_from_messages": complete_hover,
        "landing_events_verified": int(landed.sum()),
        "maximum_speed_observed_m_s": maxspeed,
        "note": "Independent log check of bytes, task-point hover durations and speed. Swept-segment safety is checked at every simulator step; this audit does not independently repeat all pairwise separation checks.",
    }
    result_path.with_name(result_path.stem + ".validation.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    paths = sorted((OUT / "mission").glob("*_priority_guard2.json"))
    if not paths:
        sys.exit("Run python -m decc.mission with --priority first")
    for path in paths:
        audit(path)
