"""Paired kinematic mission simulator with serialized ideal neighbor messaging.

Same repaired continuous APF + swept-segment stop guard for both allocations.
This is a new simulation, not a reconstruction of old published APF outcomes.
Ground queues and instantaneous takeoff/landing are explicit abstractions.
"""

import sys

sys.dont_write_bytecode = True
import argparse, gzip, hashlib, json, struct
from pathlib import Path
import numpy as np
from numba import njit
from .archive import OUT, waypoints

STATE = np.dtype([("id", "<u4"), ("tick", "<u4"), ("x", "<f8"), ("y", "<f8"), ("phase", "u1")])
INTENT = np.dtype([("id", "<u4"), ("tick", "<u4"), ("vx", "<f8"), ("vy", "<f8")])
assert STATE.itemsize == 25 and INTENT.itemsize == 24


@njit(cache=True)
def geometry(pos, active, radius):
    n = len(active)
    adj = np.zeros((n, n), np.bool_)
    for i in range(n):
        if not active[i]:
            continue
        for j in range(i):
            if active[j] and np.sum((pos[i] - pos[j]) ** 2) <= radius * radius:
                adj[i, j] = True
                adj[j, i] = True
    return adj


@njit(cache=True)
def apf_velocity(pos, goal, phase, adj, noise, dt, speed, priority):
    n = len(phase)
    velocity = np.zeros((n, 2))
    for i in range(n):
        if phase[i] != 1:
            continue
        delta = goal[i] - pos[i]
        length = np.sqrt(np.sum(delta * delta))
        if length <= speed * dt:
            velocity[i] = delta / dt
            continue
        force = delta / length
        for j in range(n):
            if not adj[i, j]:
                continue
            # Lower ID has right of way among moving UAVs. Hovering UAVs
            # remain obstacles for everyone; the stop guard always applies.
            if priority and phase[j] == 1 and i < j:
                continue
            diff = (pos[i] - pos[j]) * (13.33 / 100)
            r2 = np.sum(diff * diff)
            if r2 > 1e-18:
                force += np.minimum(2.5, np.maximum(-2.5, diff * 6.25 / r2))
        force += noise[i]
        norm = np.sqrt(np.sum(force * force))
        if norm > 1e-12:
            velocity[i] = speed * force / norm
    return velocity


@njit(cache=True)
def separation(pos, velocity, active, dt, threshold):
    n = len(active)
    bad = np.zeros((n, n), np.bool_)
    minimum = 1e100
    for i in range(n):
        if not active[i]:
            continue
        for j in range(i):
            if not active[j]:
                continue
            rel = pos[i] - pos[j]
            dv = (velocity[i] - velocity[j]) * dt
            denom = np.sum(dv * dv)
            fraction = 0.0
            if denom > 1e-25:
                fraction = min(1.0, max(0.0, -np.sum(rel * dv) / denom))
            distance = np.sqrt(np.sum((rel + fraction * dv) ** 2))
            minimum = min(minimum, distance)
            if distance < threshold - 1e-8:
                bad[i, j] = True
                bad[j, i] = True
    return bad, minimum


@njit(cache=True)
def pair_distance(p, q, v, w, dt):
    relative = p - q
    change = (v - w) * dt
    denom = np.sum(change * change)
    fraction = 0.0 if denom < 1e-25 else min(1.0, max(0.0, -np.sum(relative * change) / denom))
    return np.sqrt(np.sum((relative + fraction * change) ** 2))


@njit(cache=True)
def feasible_stops(pos, velocity, bad, dt, safety):
    stops = np.zeros(len(pos), np.bool_)
    zero = np.zeros(2)
    for i in range(len(pos)):
        for j in range(i):
            if not bad[i, j]:
                continue
            if (
                np.any(velocity[i])
                and pair_distance(pos[i], pos[j], zero, velocity[j], dt) >= safety - 1e-8
            ):
                stops[i] = True
            elif (
                np.any(velocity[j])
                and pair_distance(pos[i], pos[j], velocity[i], zero, dt) >= safety - 1e-8
            ):
                stops[j] = True
            else:
                if np.any(velocity[i]):
                    stops[i] = True
                if np.any(velocity[j]):
                    stops[j] = True
    return np.flatnonzero(stops)


def self_test():
    p = np.array([[-1.0, 0.0], [1.0, 0.0]])
    v = np.array([[2.0, 0.0], [-2.0, 0.0]])
    bad, d = separation(p, v, np.ones(2, dtype=bool), 1.0, 0.25)
    assert bad[0, 1] and d == 0  # crossing between safe-looking endpoints
    bad, d = separation(p, np.zeros((2, 2)), np.ones(2, dtype=bool), 1.0, 0.25)
    assert not bad.any() and d == 2
    p = np.array([[0.0, 0.0], [25.0, 0.0]])
    v = np.array([[8.5, 0.0], [0.0, 8.5]])
    bad, _ = separation(p, v, np.ones(2, dtype=bool), 0.05, 25.0)
    assert np.array_equal(feasible_stops(p, v, bad, 0.05, 25.0), np.array([0]))
    for dtype in [STATE, INTENT]:
        a = np.zeros(2, dtype=dtype)
        a["id"] = [1, 127]
        a["tick"] = 123456
        assert np.array_equal(np.frombuffer(a.tobytes(), dtype=dtype), a)


class Wire:
    def __init__(self, prefix):
        self.stream = gzip.open(str(prefix) + ".messages.gz", "wb", compresslevel=1)
        self.sha = hashlib.sha256()
        self.count = {"state": 0, "intent": 0, "revision": 0}
        self.bytes = {k: 0 for k in self.count}
        self.deliveries = {k: 0 for k in self.count}

    def exchange(self, kind, ids, tick, values, phases, adj):
        dtype = STATE if kind == "state" else INTENT
        packet = np.empty(len(ids), dtype=dtype)
        packet["id"] = ids
        packet["tick"] = tick
        if kind == "state":
            packet["x"] = values[ids, 0]
            packet["y"] = values[ids, 1]
            packet["phase"] = phases[ids]
        else:
            packet["vx"] = values[ids, 0]
            packet["vy"] = values[ids, 1]
        payload = packet.tobytes()
        received = np.frombuffer(payload, dtype=dtype)
        assert np.array_equal(received, packet)
        # Archive framing is not charged as wireless application payload.
        block = (
            struct.pack("<BI", {"state": 0, "intent": 1, "revision": 2}[kind], len(payload))
            + payload
        )
        self.stream.write(block)
        self.sha.update(block)
        self.count[kind] += len(ids)
        self.bytes[kind] += len(payload)
        self.deliveries[kind] += int(adj[ids].sum()) * dtype.itemsize
        return received

    def close(self):
        self.stream.close()


def run(method, plans, stations, args):
    root = OUT / "mission"
    root.mkdir(parents=True, exist_ok=True)
    prefix = root / (
        f"{method}_{args.case}_run{args.run}_seed{args.seed}_{args.bases}bases"
        + ("_priority_guard2" if args.priority else "_guard2")
    )
    n = len(plans)
    hz = args.hz
    dt = 1 / hz
    speed = 8.5
    safety = 25.0
    radius = 50.0
    base16 = np.array([[(s // 4 * 2 + 1) * 200, (s % 4 * 2 + 1) * 200] for s in stations], float)
    bases = base16 if args.bases == 16 else np.where(base16 < 800, 0.0, 1600.0)
    goals = []
    dwells = []
    for plan, base in zip(plans, bases):
        goals.append(np.array([np.array(point) * 100 + 50 for point, dwell in plan] + [base]))
        dwells.append([int(round(dwell * 60 * hz)) for point, dwell in plan] + [0])
    pos = bases.copy()
    phase = np.zeros(n, dtype=np.uint8)  # 0 ground,1 fly,2 sense,3 landed
    route = np.zeros(n, dtype=np.int32)
    remaining = np.zeros(n, dtype=np.int64)
    serviced = np.zeros(n, dtype=np.int64)
    requested = np.array([sum(x) for x in dwells], np.int64)
    launch = np.full(n, np.nan)
    landing = np.full(n, np.nan)
    distance = np.zeros(n)
    wire = Wire(prefix)
    rng = np.random.default_rng(args.seed)
    guard_steps = guard_stops = 0
    min_sep = 1e100
    violations = 0
    peak_links = 0
    peak_cache = 0
    base_unique = np.unique(bases, axis=0)
    launched = np.zeros(n, bool)
    history = []
    for tick in range(int(args.seconds * hz)):
        now = tick * dt
        active = (phase == 1) | (phase == 2)
        # Release one waiting UAV per clear pad, same priority rule for both methods.
        for base in base_unique:
            waiting = np.flatnonzero((phase == 0) & np.all(bases == base, axis=1))
            if not len(waiting):
                continue
            if (
                active.any()
                and np.min(np.linalg.norm(pos[active] - base, axis=1)) < safety + 2 * speed * dt
            ):
                continue
            i = waiting[0]
            phase[i] = 1
            active[i] = True
            launch[i] = now
            launched[i] = True
        if np.all(phase == 3):
            break
        ids = np.flatnonzero(active)
        adj = geometry(pos, active, radius)
        received = wire.exchange("state", ids, tick, pos, phase, adj)
        perceived = pos.copy()
        perceived[received["id"], 0] = received["x"]
        perceived[received["id"], 1] = received["y"]
        targets = np.array([goals[i][route[i]] if phase[i] != 3 else bases[i] for i in range(n)])
        velocity = apf_velocity(
            perceived, targets, phase, adj, rng.normal(0, 0.05, (n, 2)), dt, speed, args.priority
        )
        senders = np.flatnonzero(active & adj.any(axis=1))
        intents = wire.exchange("intent", senders, tick, velocity, phase, adj)
        velocity[intents["id"], 0] = intents["vx"]
        velocity[intents["id"], 1] = intents["vy"]
        bad, _ = separation(perceived, velocity, active, dt, safety)
        if bad.any():
            guard_steps += 1
            for attempt in range(n + 1):
                if not bad.any():
                    break
                # First hold the larger-ID moving UAV. If stopping it does not
                # suffice, hold the other mover too. A stopped swarm is safe
                # whenever the current positions are safe.
                changed = feasible_stops(perceived, velocity, bad, dt, safety)
                if not len(changed):
                    raise AssertionError("Unsafe current state cannot be repaired by stopping")
                velocity[changed] = 0
                guard_stops += len(changed)
                revision = wire.exchange("revision", changed, tick, velocity, phase, adj)
                velocity[revision["id"], 0] = revision["vx"]
                velocity[revision["id"], 1] = revision["vy"]
                bad, _ = separation(perceived, velocity, active, dt, safety)
            assert not bad.any()
        bad, closest = separation(pos, velocity, active, dt, safety)
        violations += int(bad.sum() // 2)
        min_sep = min(min_sep, closest)
        assert not bad.any()
        distance += np.linalg.norm(velocity * dt, axis=1)
        pos += velocity * dt
        hovering = np.flatnonzero(phase == 2)
        remaining[hovering] -= 1
        serviced[hovering] += 1
        leave = hovering[remaining[hovering] == 0]
        route[leave] += 1
        phase[leave] = 1
        # Only flight agents that were flying throughout this interval arrive.
        arriving = np.flatnonzero((phase == 1) & (np.linalg.norm(pos - targets, axis=1) < 1e-8))
        arriving = np.setdiff1d(arriving, leave, assume_unique=True)
        landed = []
        for i in arriving:
            pos[i] = goals[i][route[i]]
            if route[i] == len(goals[i]) - 1:
                assert serviced[i] == requested[i]
                phase[i] = 3
                landing[i] = (tick + 1) * dt
                landed.append(i)
            elif dwells[i][route[i]] > 0:
                phase[i] = 2
                remaining[i] = dwells[i][route[i]]
            else:
                route[i] += 1
        if landed:
            wire.exchange(
                "state", np.array(landed), tick + 1, pos, phase, geometry(pos, active, radius)
            )
        links = int(adj.sum())
        peak_links = max(peak_links, links)
        # Distributed bounded cache: received state+intent per directed link,
        # own state+intent per airborne agent. Excludes simulation logger.
        peak_cache = max(peak_cache, (links + len(ids)) * (STATE.itemsize + INTENT.itemsize))
        if (tick + 1) % int(hz * 300) == 0:
            item = {
                "method": method,
                "seconds": (tick + 1) * dt,
                "landed": int(np.sum(phase == 3)),
                "airborne": int(np.sum((phase == 1) | (phase == 2))),
                "queued": int(np.sum(phase == 0)),
                "payload_MB": sum(wire.bytes.values()) / 1e6,
                "safety_holds": guard_stops,
            }
            history.append(item)
            print(json.dumps(item), flush=True)
    wire.close()
    complete = bool(np.all(phase == 3))
    end = (tick + 1) * dt
    result = {
        "method": method,
        "target": args.case,
        "run": args.run,
        "seed": args.seed,
        "bases": args.bases,
        "hz": hz,
        "speed_m_s": speed,
        "cell_m": 100,
        "hover_unit_seconds": 60,
        "separation_m": safety,
        "neighbor_radius_m": radius,
        "max_seconds": args.seconds,
        "all_tasks_and_returns_completed": complete,
        "landed": int(np.sum(phase == 3)),
        "end_seconds": float(np.nanmax(landing)) if complete else end,
        "sum_airborne_seconds": float(np.nansum(landing - launch)) if complete else None,
        "total_sensing_seconds_required": float(requested.sum() / hz),
        "total_sensing_seconds_completed": float(serviced.sum() / hz),
        "minimum_continuous_separation_m": min_sep,
        "separation_violation_pair_steps": violations,
        "safety_guard_steps": guard_steps,
        "safety_hold_commands": guard_stops,
        "message_counts": wire.count,
        "application_payload_bytes": wire.bytes,
        "total_application_payload_bytes": sum(wire.bytes.values()),
        "delivered_payload_bytes_50m": wire.deliveries,
        "peak_directed_neighbor_links": peak_links,
        "peak_live_state_intent_cache_bytes": peak_cache,
        "waypoint_storage_bytes": sum(g.nbytes + 8 * len(d) for g, d in zip(goals, dwells)),
        "flight_distance_m": float(distance.sum()),
        "launch_seconds": launch.tolist(),
        "landing_seconds": landing.tolist(),
        "unfinished_agents": [
            {
                "id": i,
                "phase": int(phase[i]),
                "route_index": int(route[i]),
                "remaining_hover_seconds": float(remaining[i] / hz),
                "distance_to_goal_m": float(np.linalg.norm(pos[i] - goals[i][route[i]])),
            }
            for i in range(n)
            if phase[i] != 3
        ],
        "progress": history,
        "message_log_sha256_uncompressed": wire.sha.hexdigest(),
        "scope": "New ideal distributed-protocol kinematic simulation of saved selected tasks. Continuous APF plus identical swept-segment stop guard. 25-byte state broadcasts and 24-byte neighbor intent/revision broadcasts are serialized, decoded, and used for control. Zero link delay/loss; instantaneous ground-air transition; no acceleration/battery model. Stored plan station mapping, optional nearest-corner merge. Bytes exclude radio headers; gzip only archives logs, not transmission. Live cache is encoded payload storage, not Python/RAM peak. Not historical benchmark results.",
    }
    result["fixed_id_priority_yielding"] = args.priority
    result["guard_version"] = "feasible-single-stop-then-both-v2"
    Path(str(prefix) + ".json").write_text(
        json.dumps(result, indent=2, allow_nan=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ["launch_seconds", "landing_seconds", "unfinished_agents", "progress"]
            }
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["Baseline", "DECC-UAV"], required=True)
    p.add_argument("--bases", type=int, choices=[4, 16], required=True)
    p.add_argument("--seconds", type=float, default=10800)
    p.add_argument("--hz", type=float, default=20)
    p.add_argument("--case", default="random_2400_0.5_01")
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261014)
    p.add_argument("--priority", action="store_true")
    args = p.parse_args()
    self_test()
    plans, stations = waypoints(args.method, args.case, args.run)
    run(args.method, plans, stations, args)


if __name__ == "__main__":
    main()
