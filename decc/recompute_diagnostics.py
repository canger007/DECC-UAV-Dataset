"""Appendix C. Reconstruct the 8x8 map summaries from final selections."""

import numpy as np
import pandas as pd
from .archive import DATA, OUT


def states(folder):
    rows = pd.read_csv(folder / "positions.csv.gz", index_col=0, dtype=str)
    rows = rows.loc[[f"drone_{j}_plan_{k}" for j in range(32) for k in range(80)]]
    series = "".join(rows.iloc[:, :64].to_numpy().ravel())
    active = np.frombuffer(series.encode("ascii"), dtype=np.uint8).reshape(32, 80, 64, -1) == 49
    # Consecutive stays of at least three slots are classified as hovering.
    triple = active[..., 2:] & active[..., 1:-1] & active[..., :-2]
    hover = np.zeros_like(active)
    for shift in range(3):
        hover[..., shift : shift + triple.shape[-1]] |= triple
    return active & ~hover, hover


def z(x):
    std = x.std(axis=-1, keepdims=True)
    return (x - x.mean(axis=-1, keepdims=True)) / np.where(std > 0, std, 1e-9)


def main():
    folder = DATA / "diagnostics"
    reference = pd.read_csv(folder / "by_map.csv.gz")
    records = pd.read_csv(folder / "last_selections.csv.gz")
    demand = pd.read_csv(folder / "demand.csv", index_col=0)
    library = pd.read_csv(folder / "plans.csv.gz").sort_values(["agent", "plan"])
    vectors = library.iloc[:, 3:].to_numpy().reshape(32, 80, 64)
    costs = library.cost.to_numpy().reshape(32, 80)
    flight, hover = states(folder)
    keys = ["method", "agents", "TargetFile"]
    result = []
    for key, block in records.groupby(keys, sort=False):
        method, n, target = key
        picks = block.iloc[:, 5 : 5 + n].to_numpy(dtype=int)
        indices = (np.arange(n), picks)
        provided = vectors[indices].sum(axis=1)
        goal = demand.loc[target].to_numpy()
        nf = flight[indices].sum(axis=1, dtype=np.uint8)
        nh = hover[indices].sum(axis=1, dtype=np.uint8)
        ff = (nf >= 2).sum() / len(block)
        exists = ((nf > 0) & (nh > 0)).sum() / len(block)
        pairs = (nf.astype("u2") * nh).sum() / len(block)
        hh = nh >= 2
        episodes = (hh[..., 0].sum() + (hh[..., 1:] & ~hh[..., :-1]).sum()) / len(block)
        rss = np.square(z(goal) - z(provided)).sum(axis=1).mean()
        completion = np.minimum(goal, provided).sum(axis=1).mean() * 100 / goal.sum()
        result.append(
            [
                *key,
                rss,
                ff,
                exists,
                pairs,
                episodes,
                ff + exists + episodes,
                ff + pairs + episodes,
                completion,
                costs[indices].sum(axis=1).mean(),
            ]
        )
    df = pd.DataFrame(result, columns=reference.columns)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "diagnostics_by_map.csv", index=False)
    delta = (df.set_index(keys) - reference.set_index(keys)).abs()
    print(f"{len(records)} final selections, {len(df)} map summaries")
    print("Maximum absolute differences from the archived summaries")
    print(delta.max())
    if (delta > 1e-8).any().any():
        raise ValueError("Diagnostic results differ from archived values")
    if len(df) != len(reference) or delta.isna().any().any():
        raise ValueError("Incomplete diagnostic archive")


if __name__ == "__main__":
    main()
