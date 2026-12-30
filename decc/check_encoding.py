"""Independently regenerate occupancy and compare all target bytes to the archive."""

import numpy as np
from .archive import agents, routes, demands, targets
from .occupancy import occupancy


def encode_goals(values):
    """Reproduce the original conversion including its over-horizon branch."""
    counts = np.asarray(values, dtype=np.int32) * 3
    mask = np.arange(96) < counts[..., None]
    return np.where(counts[..., None] > 96, 2, mask).astype("u1")


def main():
    vectors, orders, stations = routes()
    total = 0
    mismatches = []
    for agent, _, values in agents("DECC-UAV"):
        for k, row in enumerate(values):
            plan = occupancy(stations[agent], orders[k][agent], vectors[agent, k])
            if not np.array_equal(plan.ravel(), row):
                mismatches.append((agent, k))
            total += 1
    print(f"{total} plans checked, {len(mismatches)} mismatches")
    if mismatches:
        raise ValueError(f"First differing (agent, plan) keys: {mismatches[:8]}")
    encoded = encode_goals(demands().to_numpy())
    np.testing.assert_array_equal(encoded, targets())
    print(
        f"{len(encoded)} targets checked. {(encoded.max(axis=(1, 2)) > 1).sum()} contain a value of 2."
    )


if __name__ == "__main__":
    main()
