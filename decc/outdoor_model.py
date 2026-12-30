"""Four-UAV plan replay. These are synthetic timelines, not GPS tracks."""

import math, json
import pandas as pd
import numpy as np

GRID_SIZE = 4
NUM_CELLS = GRID_SIZE * GRID_SIZE

# Auto-generated background map settings.
MAP_SIZE = 1200
MAP_MARGIN = 80


def load_target_vector(target_file):
    """Read target values from a comma-separated or CSV-style target file."""
    target = np.array(pd.read_csv(target_file, header=None)).flatten().astype(float)
    return target


def infer_grid_from_target(target_file):
    """Infer GRID_SIZE and NUM_CELLS from target length.

    The target length must be a perfect square, such as:
    - 16  -> 4×4
    - 64  -> 8×8
    - 100 -> 10×10
    """
    target = load_target_vector(target_file)
    num_cells = len(target)
    grid_size = int(math.sqrt(num_cells))

    if grid_size * grid_size != num_cells:
        raise ValueError(
            f"Target length is {num_cells}, which is not a perfect square. "
            "The map must be N×N, for example 16 for 4×4 or 64 for 8×8."
        )

    return grid_size, num_cells, target


def configure_grid_from_target(target_file):
    """Update global GRID_SIZE and NUM_CELLS according to the target file."""
    global GRID_SIZE, NUM_CELLS
    GRID_SIZE, NUM_CELLS, target = infer_grid_from_target(target_file)
    print(f"Detected map size: {GRID_SIZE}×{GRID_SIZE} ({NUM_CELLS} cells)")
    return target


def build_cell_coordinates(image_size=MAP_SIZE, margin=MAP_MARGIN):
    """Build center coordinates for the current GRID_SIZE×GRID_SIZE map."""
    coords = []
    usable = image_size - 2 * margin
    cell_w = usable / GRID_SIZE
    cell_h = usable / GRID_SIZE

    for i in range(NUM_CELLS):
        x = margin + cell_w / 2 + (i % GRID_SIZE) * cell_w
        y = margin + cell_h / 2 + (i // GRID_SIZE) * cell_h
        coords.append((int(round(x)), int(round(y))))

    return coords


def build_base_coords(image_size=MAP_SIZE, margin=MAP_MARGIN):
    """Build coordinate dict for the current map.

    All drones start from and return to the top-left cell in this version.
    The other corners are still provided for compatibility with older code.
    """
    coords = build_cell_coordinates(image_size=image_size, margin=margin)
    return {
        "cells": coords,
        "LT": coords[0],
        "RT": coords[GRID_SIZE - 1],
        "LB": coords[NUM_CELLS - GRID_SIZE],
        "RB": coords[NUM_CELLS - 1],
    }


def parse_list_str(x):
    if pd.isna(x):
        return []
    s = str(x).strip()
    if not s.startswith("["):
        try:
            return [int(float(s))]
        except:
            return []
    try:
        return json.loads(s)
    except:
        body = s.strip("[]")
        if not body:
            return []
        return [float(v) for v in body.split(",")]


# -------------------------
# Load selected-plans
# -------------------------
def load_selected_plans(file, run_id):
    df = pd.read_csv(file)
    df_run = df[df["Run"] == run_id]
    if df_run.empty:
        raise ValueError("Run not found in " + str(file))

    max_it = df_run["Iteration"].max()
    row = df_run[df_run["Iteration"] == max_it].iloc[0]

    agent_cols = sorted(
        [c for c in row.index if c.startswith("agent-")], key=lambda x: int(x.split("-")[1])
    )

    selected_idx = [int(row[c]) for c in agent_cols]
    N = len(selected_idx)
    return selected_idx, N


# -------------------------
# Load plan library
# -------------------------
def load_generated_plans(file, N, selected_idx):
    df = pd.read_csv(file)
    key_col = df.columns[0]

    # station row is optional in this version, because all drones start from LT.
    # If the file still contains a station row, it will be read for compatibility only.
    station_rows = df[df[key_col] == "station"]
    station_row = station_rows.iloc[0] if not station_rows.empty else None

    per_drone_plans = []
    station_idx_list = []

    for i in range(N):
        colname = f"agent_{i}"
        if colname not in df.columns:
            raise ValueError(f"Missing column {colname} in plan library file: {file}")

        if station_row is not None:
            station_id = int(float(station_row[colname]))
        else:
            station_id = 0
        station_idx_list.append(station_id)

        sidx = selected_idx[i]

        plan_vec = parse_list_str(df[df[key_col] == f"plan_{sidx}"][colname].iloc[0])
        order_vec = parse_list_str(df[df[key_col] == f"order_{sidx}"][colname].iloc[0])

        if len(plan_vec) != NUM_CELLS:
            raise ValueError(
                f"{colname} plan_{sidx} length should be {NUM_CELLS} "
                f"for a {GRID_SIZE}×{GRID_SIZE} map, but got {len(plan_vec)}."
            )

        # build visiting sequence:
        if not order_vec:
            order_vec = [c for c, v in enumerate(plan_vec) if abs(v) > 1e-9]

        used = set()
        plan = []
        for c in order_vec:
            c = int(c)
            if c < 0 or c >= NUM_CELLS:
                raise ValueError(
                    f"Invalid cell id {c} in order_{sidx} for {colname}. "
                    f"Cell id must be between 0 and {NUM_CELLS - 1}."
                )
            if c not in used and abs(plan_vec[c]) > 1e-9:
                plan.append([c, float(plan_vec[c])])
                used.add(c)

        for c, v in enumerate(plan_vec):
            if abs(v) > 1e-9 and c not in used:
                plan.append([c, float(v)])
                used.add(c)

        per_drone_plans.append(plan)

    return per_drone_plans, station_idx_list


# -------------------------
# Drone object with energy model
# -------------------------
class Drone:
    MOVE_ENERGY = 0.5  # 飞行能耗
    HOVER_ENERGY = 0.25  # 悬停能耗
    HOVER_UNIT = 0.2  # 每步采集的 sensing 值

    def __init__(self, id, x, y, speed, plan, coords):
        self.id = id
        self.x = x
        self.y = y
        self.speed = speed
        self.plan = plan.copy() + [[0, 0]]
        self.coords = coords

        self.dest_id = self.plan[0][0]
        self.dest_value = self.plan[0][1]
        self.dest_x, self.dest_y = self.coords[self.dest_id]

        self.isMoving = True
        self.isComplete = False

        self.trajectory = [(self.x, self.y)]
        self.energy = 0.0

    # Move step
    def move(self):
        self.trajectory.append((self.x, self.y))
        dist = math.dist((self.x, self.y), (self.dest_x, self.dest_y))

        if dist <= self.speed:
            self.x = self.dest_x
            self.y = self.dest_y

            # 如果这是最终返回起点的导航节点（sensing=0），则直接视为降落完成
            if self.dest_value <= 0 and len(self.plan) <= 2:
                self.plan.pop(0)
                self.isMoving = False
                self.isComplete = True
            else:
                self.isMoving = False
        else:
            a = math.atan2(self.dest_y - self.y, self.dest_x - self.x)
            self.x += int(self.speed * math.cos(a))
            self.y += int(self.speed * math.sin(a))

        # Flight energy
        self.energy += Drone.MOVE_ENERGY

    # Hover step
    def hover(self):
        self.dest_value -= Drone.HOVER_UNIT
        # self.energy += Drone.HOVER_ENERGY （不计算悬停能量）

        if self.dest_value <= 0:
            self.plan.pop(0)

            if len(self.plan) > 1:
                self.dest_id = self.plan[0][0]
                self.dest_value = self.plan[0][1]
                self.dest_x, self.dest_y = self.coords[self.dest_id]
                self.isMoving = True
            else:
                self.isComplete = True

    # Update step
    def step(self):
        if self.isComplete:
            return
        if self.isMoving:
            self.move()
        else:
            self.hover()


# -------------------------
# Simulation Engine
# -------------------------
def get_cell_index_from_position(x, y):
    """
    根据无人机当前位置 (x, y) 判断属于哪个 cell。
    当前版本会根据 target 自动适配 GRID_SIZE×GRID_SIZE 地图。

    cell 编号方式：
        对 4×4 地图为 0~15；对 8×8 地图为 0~63。
    """
    margin = MAP_MARGIN
    usable = MAP_SIZE - 2 * MAP_MARGIN

    cell_w = usable / GRID_SIZE
    cell_h = usable / GRID_SIZE

    col = int((x - margin) // cell_w)
    row = int((y - margin) // cell_h)

    # 防止越界
    row = max(0, min(GRID_SIZE - 1, row))
    col = max(0, min(GRID_SIZE - 1, col))

    return row * GRID_SIZE + col


def simulate_one_algorithm(selected_file, plans_file, target_file, run_id, base_coords, speed=75):
    # 读取选中的计划
    selected_idx, N = load_selected_plans(selected_file, run_id)

    # 读取计划库
    per_plans, station_ids = load_generated_plans(plans_file, N, selected_idx)

    # ------- 加入返回起点任务 -------
    # 本版本所有无人机都从左上角出发，并最终返回左上角 cell 0。
    # 因此不再根据 station_ids 决定返回点。
    for i in range(N):
        per_plans[i].append([0, 0])  # sensing=0 表示单纯导航回左上角起点

    # --- Load target. Its length is inferred in main() and must match current NUM_CELLS. ---
    target = load_target_vector(target_file)

    if len(target) != NUM_CELLS:
        raise ValueError(
            f"Target length should be {NUM_CELLS} for a {GRID_SIZE}×{GRID_SIZE} map, "
            f"but got {len(target)}. Please check target_file."
        )

    target = target.reshape(GRID_SIZE, GRID_SIZE)
    target_remaining = target.copy()
    target_total = target.sum()

    # ------- 起点位置 -------
    # 本版本所有无人机都从左上角出发。
    start_x, start_y = base_coords["LT"]

    drones = []
    for i in range(N):
        drones.append(Drone(i, start_x, start_y, speed, per_plans[i], base_coords["cells"]))

    # ------- 时间序列 -------
    timeline = {
        "positions": [],
        "moving_states": [],
        "active_states": [],
        "completion": [],
        "total_energy": [],
        "collisions": [],
    }

    total_steps = 0
    collisions_list = []

    while True:
        all_done = True
        positions = []

        # ===== STEP 1: 更新无人机 =====
        for d in drones:
            if not d.isComplete:
                all_done = False
            d.step()
            positions.append((d.x, d.y))

        moving_states = [d.isMoving for d in drones]
        active_states = [not d.isComplete for d in drones]

        # ===== STEP 2: 根据 hover 动作更新任务 =====
        sensed = np.zeros_like(target_remaining, dtype=float)

        for d in drones:
            if not d.isComplete and not d.isMoving:
                # hover 时采集 dest_id 对应的任务
                cid = d.dest_id
                r = cid // GRID_SIZE
                c = cid % GRID_SIZE
                sensed[r, c] += Drone.HOVER_UNIT

        target_remaining = np.maximum(0, target_remaining - sensed)

        # ===== STEP 3: 任务完成率 =====
        remaining = target_remaining.sum()
        completion = 1 - remaining / target_total if target_total > 0 else 1.0
        timeline["completion"].append(completion)

        # ===== STEP 4: 能耗 =====
        total_energy = sum(d.energy for d in drones)
        timeline["total_energy"].append(total_energy)

        # ===== STEP 5: 碰撞 =====
        # 规则：
        # 1) 已完成/已降落的无人机不参与统计
        # 2) 两架都在悬停 -> 不统计
        # 3) 飞行-飞行、飞行-悬停 -> 统计
        step_collisions = 0
        for i in range(N):
            if not active_states[i]:
                continue
            for j in range(i + 1, N):
                if not active_states[j]:
                    continue

                # 排除“双悬停”
                if (not moving_states[i]) and (not moving_states[j]):
                    continue

                dx = drones[i].x - drones[j].x
                dy = drones[i].y - drones[j].y
                if dx * dx + dy * dy < 4356:
                    step_collisions += 1

        collisions_list.append(step_collisions)
        timeline["collisions"].append(sum(collisions_list))

        # ===== STEP 6: 记录 =====
        timeline["positions"].append(positions)
        timeline["moving_states"].append(moving_states)
        timeline["active_states"].append(active_states)

        total_steps += 1
        if all_done:
            break
        if total_steps > 50000:
            print("WARNING: exceeded 50000 steps, force stop.")
            break

    return timeline


###########################################################################
# B. Trajectory GIF Generator
def timeline_to_dataframe(timeline, algorithm_name, total_time_minutes=30.0):
    """
    Convert one algorithm timeline into a tidy table.

    Output columns correspond to the three time-series curves shown in
    the summary figure:
        - Task Completion
        - Flight Energy
        - Collisions
    """
    T = len(timeline["completion"])
    time_minutes = np.linspace(0, total_time_minutes, T)

    return pd.DataFrame(
        {
            "Algorithm": algorithm_name,
            "Step": np.arange(T),
            "Time (min)": time_minutes,
            "Task Completion": timeline["completion"],
            "Flight Energy": timeline["total_energy"],
            "Collisions": timeline["collisions"],
        }
    )


def main():
    from .archive import DATA, OUT

    folder = DATA / "outdoor"
    target = folder / "Outdoor.target"
    plans = folder / "generated-plans-Drone16cell.csv.gz"
    configure_grid_from_target(target)
    coords = build_base_coords()
    frames = []
    for label, suffix in [("Collision-aware", "CA"), ("Baseline", "Baseline")]:
        selected = folder / f"selected-plans-{suffix}.csv"
        tl = simulate_one_algorithm(selected, plans, target, 0, coords)
        frames.append(timeline_to_dataframe(tl, label))
    result = pd.concat(frames, ignore_index=True)
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "outdoor_model.csv", index=False)
    expected = pd.read_csv(folder / "model_reference.csv")
    pd.testing.assert_frame_equal(result, expected, check_dtype=False, atol=1e-8)
    print(f"Validated {len(result)} model samples against the archived planning workbook.")


if __name__ == "__main__":
    main()
