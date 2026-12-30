"""Replay the eight-UAV example and draw its snapshots and lower curves."""

import csv
from .archive import DATA as ARCHIVE, OUT as HERE
from . import sim8 as sim
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon
from matplotlib.font_manager import FontProperties

HERE.mkdir(exist_ok=True)
DATA = ARCHIVE / "replay"
target_file = DATA / "random_200_0.7_05.target"
target = np.loadtxt(target_file, delimiter=",").reshape(8, 8)
centres = np.array(sim.build_cell_coordinates())
pitch = np.array([centres[1, 0] - centres[0, 0], centres[8, 1] - centres[0, 1]])
origin = centres[0] - pitch / 2
assert target.sum() == 200 and target.max() <= 12
methods = [("DECC-UAV", "CA", 0), ("Baseline", "Baseline", 19)]
fractions = (0.25, 0.5, 0.75, 1.0)
metrics = ("completion", "total_energy", "collisions")


def replay(tag, run):
    tl = sim.simulate_one_algorithm(
        DATA / f"selected-plans-{tag}.csv",
        DATA / "generated-plans-Drone.csv.gz",
        target_file,
        run,
        sim.build_base_coords(),
    )
    # The original replay credits active UAVs at a cell centre while not moving.
    # Accumulate their contributions independently of the plotted completion data.
    points = np.asarray(tl["positions"])
    assert points.shape[1:] == (8, 2)
    hover = np.asarray(tl["active_states"]) & ~np.asarray(tl["moving_states"])
    t, uav = np.nonzero(hover)
    xy = points[t, uav]
    col, row = np.floor((xy - origin) / pitch).astype(int).T
    np.testing.assert_allclose(xy, centres[row * 8 + col])
    credits = np.zeros((len(points), 8, 8))
    np.add.at(credits, (t, row, col), sim.Drone.HOVER_UNIT)
    residual = np.maximum(0, target - credits.cumsum(axis=0)).round(9)
    np.testing.assert_allclose(
        1 - residual.sum((1, 2)) / target.sum(), tl["completion"], atol=1e-10
    )
    assert (np.diff(residual, axis=0) <= 0).all()
    assert (residual <= target).all() and (residual >= 0).all()
    tl["remaining"] = residual
    tl["frames"] = [max(0, int(f * len(points)) - 1) for f in fractions]
    # The recorded timeline begins AFTER the first movement. Prepend coordinates
    # to the drawing layer only. Nothing is inserted into the simulation timeline.
    chosen, num = sim.load_selected_plans(DATA / f"selected-plans-{tag}.csv", run)
    plans, ids = sim.load_generated_plans(DATA / "generated-plans-Drone.csv.gz", num, chosen)
    homes = centres[np.array([0, 7, 56, 63])[ids]]
    np.testing.assert_allclose(points[-1], homes)
    assert np.bincount(ids).tolist() == [2, 2, 2, 2]
    tl["homes"] = homes
    tl["waypoints"] = []
    for j in range(num):
        # The last destination is the assigned base in the recorded run.
        targets = np.vstack([centres[[int(k) for k, amount in plans[j]]], homes[j]])
        moved = np.any(np.diff(np.vstack([homes[j], points[:, j]]), axis=0) != 0, axis=1)
        arrived = np.flatnonzero(moved & ~np.asarray(tl["moving_states"])[:, j])
        np.testing.assert_allclose(points[arrived, j], targets)
        tl["waypoints"].append(arrived)
    print(tag, len(points), "steps, final metrics", [float(tl[m][-1]) for m in metrics])
    return tl


traces = [replay(tag, run) for _, tag, run in methods]

with (HERE / "fig6_remaining.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        ["method", "run", "time_pct", "step", "steps", "completion", "remaining_total"]
        + [f"cell_{i}" for i in range(64)]
    )
    for (method, _, run), tl in zip(methods, traces):
        for f, idx in zip(fractions, tl["frames"]):
            grid = tl["remaining"][idx]
            writer.writerow(
                [
                    method,
                    run,
                    int(100 * f),
                    idx + 1,
                    len(tl["positions"]),
                    round(tl["completion"][idx], 7),
                    round(grid.sum(), 7),
                    *grid.ravel(),
                ]
            )

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "pdf.compression": 9,
        "path.simplify": False,
        "lines.solid_capstyle": "butt",
        "lines.solid_joinstyle": "round",
    }
)
W, H = 558, 624  # PDF points, same media box as Flight_trajectory_New.pdf
fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
ax.set_axis_off()
fp = FontProperties(family="DejaVu Sans")


def label(x, y, s, size, vertical=False, align="center"):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        fontproperties=fp,
        ha=align,
        va="center",
        rotation=90 if vertical else 0,
        color="black",
        zorder=12,
    )


def segment(x1, y1, x2, y2, color="black", width=0.75, **opts):
    ax.plot([x1, x2], [y1, y2], color=color, lw=width, **opts)


def rect(x, y, w, h, fill, edge="none", lw=0):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=lw))


def shade(units):
    return str(1 - float(units) / 12)


SIZE = 115
step = SIZE / 8
palette = np.asarray(sim.DRONE_COLORS) / 255.0
LW = 0.90


def make_legs(tl, idx):
    """Extract each actually flown portion, including any unfinished leg."""
    positions = np.asarray(tl["positions"])
    legs = []
    for j, home in enumerate(tl["homes"]):
        points = np.vstack([home, positions[: idx + 1, j]])
        start = 0
        for end in [int(a + 1) for a in tl["waypoints"][j] if a <= idx] + [idx + 1]:
            path = points[start : end + 1]
            start = end
            keep = np.r_[True, np.any(np.diff(path, axis=0) != 0, axis=1)]
            if keep.sum() < 2:
                continue
            pts = (path[keep] - origin) / pitch * step
            legs.append((j, pts))
    return legs


def choose_arrows(legs):
    # Locate an arrow on each leg, favoring clear space away from intersections,
    # endpoints, and the arrows on other legs, including overlapping return legs.
    starts = np.vstack([p[0] for j, p in legs])
    delta = np.vstack([p[-1] - p[0] for j, p in legs])
    lengths = np.linalg.norm(delta, axis=1)
    dirs = delta / lengths[:, None]
    ends = np.vstack([starts, starts + delta])
    placements = {}
    for i in np.argsort(lengths, kind="stable"):
        j, pts = legs[i]
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        L = arc[-1]
        size = min(4.6, L * 0.45)
        margin = min(5.25, L * 0.49)
        offsets = np.linspace(margin, L - margin, 95)
        xy = np.column_stack([np.interp(offsets, arc, c) for c in pts.T])
        distance = np.linalg.norm(xy[:, None] - ends, axis=-1).min(axis=1)
        line = xy[:, None] - starts
        along = (line * dirs).sum(axis=2).clip(0, lengths)
        near = np.linalg.norm(line - along[:, :, None] * dirs, axis=2)
        near[:, i] = np.inf
        # A coincident flight line cannot be avoided, but a separate arrow can.
        parallel = np.abs(dirs @ dirs[i]) > 0.9999
        near[:, parallel & (near.min(axis=0) < 0.25)] = np.inf
        clearance = near.min(axis=1)
        cost = (
            1.8 * abs(offsets / L - 0.60)
            + np.maximum(0, 5.8 - distance) * 2.0
            + np.maximum(0, 3.4 - clearance) * 1.45
        )
        if placements:
            prev = np.array([a[0] for a in placements.values()])
            sep = np.linalg.norm(xy[:, None] - prev, axis=2).min(axis=1)
            cost += np.maximum(0, 7.6 - sep) * 4
        k = np.argmin(cost)
        placements[i] = (xy[k], dirs[i], size)
    return placements


def arrow(pos, unit, length, color):
    n = np.array([-unit[1], unit[0]])
    triangle = pos + length * np.array(
        [0.56 * unit, -0.49 * unit + 0.43 * n, -0.49 * unit - 0.43 * n]
    )
    ax.add_patch(
        Polygon(
            triangle,
            closed=True,
            facecolor="white",
            edgecolor="white",
            lw=1.26,
            joinstyle="round",
            zorder=7,
        )
    )
    ink = np.asarray(mpl.colors.to_rgb(color))
    ink = ink * min(1, 0.35 / max(0.001, ink @ [0.299, 0.587, 0.114]))
    ax.add_patch(
        Polygon(
            triangle,
            closed=True,
            facecolor=ink,
            edgecolor="#171717",
            lw=0.35,
            joinstyle="round",
            zorder=7.1,
        )
    )


def station(pos):
    ax.add_patch(
        Rectangle(pos - 2.23, 4.46, 4.46, facecolor="white", edgecolor="white", lw=1.75, zorder=9)
    )
    ax.add_patch(
        Rectangle(
            pos - 2.14, 4.28, 4.28, facecolor="white", edgecolor="#151515", lw=0.97, zorder=9.1
        )
    )


def panel(tl, idx, x, y):
    for (r, c), units in np.ndenumerate(tl["remaining"][idx]):
        if units > 0:
            rect(x + step * c, y + step * r, step, step, shade(units))
    for k in range(9):
        offset = step * k
        segment(x, y + offset, x + SIZE, y + offset, "#979797", 0.45)
        segment(x + offset, y, x + offset, y + SIZE, "#979797", 0.45)

    def project(points):
        return (np.asarray(points) - origin) / pitch * step + [x, y]

    legs = make_legs(tl, idx)
    marks = choose_arrows(legs)
    assert len(marks) == len(legs)
    print(
        "step",
        idx + 1,
        "legs and arrows",
        len(legs),
        "smallest arrow",
        min(a[2] for a in marks.values()),
    )
    for i, (j, pts) in enumerate(legs):
        path = pts + [x, y]
        for w, color in [(LW + 1.03, "white"), (LW + 0.35, "#202020"), (LW, palette[j])]:
            ax.plot(*path.T, color=color, lw=w, zorder=4, solid_capstyle="round")
    for i, (j, pts) in enumerate(legs):
        point, direction, length = marks[i]
        arrow(point + [x, y], direction, length, palette[j])
    for point in sim.build_collision_points_until(tl, idx):
        ax.add_patch(
            Circle(project(point), 1.05, facecolor="red", edgecolor="white", lw=0.21, zorder=6)
        )
    for home in np.unique(tl["homes"], axis=0):
        station(project(home))
    for point, color, active in zip(
        project(tl["positions"][idx]), palette, tl["active_states"][idx]
    ):
        if active:
            ax.add_patch(
                Circle(point, 1.46, facecolor=color, edgecolor="white", lw=0.42, zorder=10)
            )


for row, ((name, _, _), tl) in enumerate(zip(methods, traces)):
    y = 15.7 + 125 * row
    label(12, y + 69 if row == 0 else y + 56, name, 7.3, True)
    for col, (f, idx) in enumerate(zip(fractions, tl["frames"])):
        x = 30.7 + 120 * col
        if not row:
            label(x + SIZE / 2, 9.4, f"{f:.0%}", 8.8)
        panel(tl, idx, x, y)

# Continuous vector grayscale key, shared by all eight panels.
sx, sy, sw, sh = 512.4, 21, 8.8, 229.2
for j in range(256):
    rect(sx, sy + j * sh / 256, sw, sh / 256 + 0.025, str(j / 255))
rect(sx, sy, sw, sh, "none", "black", 0.35)
for n in range(0, 13, 2):
    y = sy + sh * (1 - n / 12)
    segment(sx + sw, y, sx + sw + 2, y, width=0.35)
    if n in (0, 12):
        label(525, y, str(n), 6, align="left")
label(540.6, 135.6, "Remaining Sensing Demand", 9.6, True)
station(np.array([113.0, 271.0]))
label(120, 270.7, "Takeoff and landing site", 7.6, align="left")
segment(237, 271, 257, 271, color="#262626", width=LW)
arrow(np.array([248.0, 271.0]), np.array([1.0, 0.0]), 5.1, "#262626")
label(262, 270.7, "Flight direction", 7.6, align="left")
ax.add_patch(Circle((349, 271), 1.85, facecolor="#151515", edgecolor="white", lw=0.42, zorder=10))
label(355, 270.7, "Current UAV position", 7.6, align="left")

# Preserve the original axes, series, legend and blue/red palette.
left, right = 65.2, 523.8
curve_colors = ("#1f77b4", "#d62728")
charts = [
    ("Task completion", 289.8, 362.5, [0, 0.2, 0.4, 0.6], 336),
    ("Flight Energy", 402.6, 475.3, [0, 50, 100], 445.2),
    ("Collision Risk", 512.3, 582.7, [5, 10, 15, 20], 550.9),
]
for k, (title, top, bottom, ticks, ylabel) in enumerate(charts):
    series = [np.array(tl[metrics[k]]) for tl in traces]
    low, high = min(map(np.min, series)), max(map(np.max, series))

    def chart_y(val):
        return bottom - (bottom - top) * ((val - low) / (high - low) + 0.05) / 1.1

    label(27, ylabel, title, 10, True)
    for f in fractions[:-1]:
        x = left + (right - left) * f
        segment(x, top, x, bottom, "#bdbdbd", 0.78, linestyle=(0, (3, 1.8)))
    for values, color in zip(series, curve_colors):
        ax.plot(
            np.linspace(left, right, len(values)), chart_y(values), color=color, lw=1.7, zorder=7
        )
    segment(left, top, left, bottom)
    segment(left, bottom, right, bottom)
    for val in ticks:
        y = chart_y(val)
        segment(left - 2.8, y, left, y)
        label(left - 7, y, f"{val:g}", 6.7, align="right")
    if k != 1:
        for t in np.linspace(0, 1, 6):
            x = left + (right - left) * t
            segment(x, bottom, x, bottom + 2.8)
            if k == 2:
                label(x, 594.5, f"{t:.1f}", 6.7)
for x, color, (name, _, _) in zip((73.2, 206.4), curve_colors, methods):
    segment(x, 303.7, x + 35, 303.7, color, 1.65)
    label(x + 40.2, 303.1, name, 6.9, align="left")
label(293.5, 605.6, "Normalized Time", 8.4)

output = HERE / "fig6.pdf"
fig.savefig(
    output, format="pdf", metadata={"Title": "UAV trajectories and remaining sensing demand"}
)
fig.savefig(HERE / "trajectory.png", dpi=145)
plt.close(fig)

import pandas as pd

pd.testing.assert_frame_equal(
    pd.read_csv(HERE / "fig6_remaining.csv"), pd.read_csv(DATA / "remaining.csv")
)
print("All eight snapshots match the archived values.")
