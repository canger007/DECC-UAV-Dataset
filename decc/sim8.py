import math, json
import pandas as pd
import numpy as np
###########################################################################
# A. External Mode Simulation Engine (supports two algorithms A & B)
###########################################################################


# -------------------------
# Parse "[1,2,3]" strings
# -------------------------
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

    # station row
    station_row = df[df[key_col] == "station"].iloc[0]

    per_drone_plans = []
    station_idx_list = []

    for i in range(N):
        colname = f"agent_{i}"
        station_idx_list.append(int(float(station_row[colname])))

        sidx = selected_idx[i]

        plan_vec = parse_list_str(df[df[key_col] == f"plan_{sidx}"][colname].iloc[0])
        order_vec = parse_list_str(df[df[key_col] == f"order_{sidx}"][colname].iloc[0])

        # build visiting sequence:
        if not order_vec:
            order_vec = [c for c, v in enumerate(plan_vec) if abs(v) > 1e-9]

        used = set()
        plan = []
        for c in order_vec:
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
    根据无人机当前位置 (x,y) 判断属于哪个 cell
    （与 base.png 的坐标保持一致）
    """
    LEFT_MARGIN = 190
    RIGHT_MARGIN = 1250
    UP_MARGIN = 30
    DOWN_MARGIN = 1135

    c_edge = 8
    cell_w = (RIGHT_MARGIN - LEFT_MARGIN) / c_edge
    cell_h = (DOWN_MARGIN - UP_MARGIN) / c_edge

    col = int((x - LEFT_MARGIN) // cell_w)
    row = int((y - UP_MARGIN) // cell_h)

    # 防止越界
    row = max(0, min(7, row))
    col = max(0, min(7, col))

    return row * 8 + col


def simulate_one_algorithm(selected_file, plans_file, target_file, run_id, base_coords, speed=75):
    # 读取选中的计划
    selected_idx, N = load_selected_plans(selected_file, run_id)

    # 读取计划库
    per_plans, station_ids = load_generated_plans(plans_file, N, selected_idx)

    # ------- 加入返回起点任务 -------
    return_cells = {0: 0, 1: 7, 2: 56, 3: 63}
    for i in range(N):
        return_cid = return_cells[station_ids[i]]
        per_plans[i].append([return_cid, 0])  # sensing=0 表示单纯导航回起点

    # --- Load target (64-dim) ---
    target = np.array(pd.read_csv(target_file, header=None)).flatten().astype(float)
    target = target.reshape(8, 8)
    target_remaining = target.copy()
    target_total = target.sum()

    # ------- 起点位置 -------
    corners = [base_coords["LT"], base_coords["RT"], base_coords["LB"], base_coords["RB"]]

    drones = []
    for i in range(N):
        cx, cy = corners[station_ids[i]]
        drones.append(Drone(i, cx, cy, speed, per_plans[i], base_coords["cells"]))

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
                r = cid // 8
                c = cid % 8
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
###########################################################################

# Colors for drones (cycled)
DRONE_COLORS = [
    (0, 0, 255),
    (0, 200, 0),
    (255, 0, 0),
    (200, 100, 0),
    (200, 0, 200),
    (0, 200, 200),
    (120, 120, 0),
    (255, 0, 120),
]


def build_collision_points_until(timeline, t_index):
    """
    构造截至时间 t_index 的累计碰撞点
    """
    positions_list = timeline["positions"]
    moving_states_list = timeline.get("moving_states")
    active_states_list = timeline.get("active_states")

    collision_points = []

    for t in range(t_index + 1):
        positions = positions_list[t]
        moving_states = moving_states_list[t] if moving_states_list else [True] * len(positions)
        active_states = active_states_list[t] if active_states_list else [True] * len(positions)

        for i in range(len(positions)):
            if not active_states[i]:
                continue
            for j in range(i + 1, len(positions)):
                if not active_states[j]:
                    continue
                if (not moving_states[i]) and (not moving_states[j]):
                    continue

                dx = positions[i][0] - positions[j][0]
                dy = positions[i][1] - positions[j][1]
                if dx * dx + dy * dy < 25:
                    cx = (positions[i][0] + positions[j][0]) // 2
                    cy = (positions[i][1] + positions[j][1]) // 2
                    collision_points.append((cx, cy))

    return collision_points


def build_cell_coordinates():
    """
    Build center coordinates for 8×8 grid.
    These must match your base.png layout.
    """
    coords = []
    LEFT_MARGIN = 190
    RIGHT_MARGIN = 1250
    UP_MARGIN = 30
    DOWN_MARGIN = 1135

    c_edge = 8
    cell_w = (RIGHT_MARGIN - LEFT_MARGIN) / c_edge
    cell_h = (DOWN_MARGIN - UP_MARGIN) / c_edge

    for i in range(64):
        x = LEFT_MARGIN + cell_w / 2 + (i % c_edge) * cell_w
        y = UP_MARGIN + cell_h / 2 + (i // c_edge) * cell_h
        coords.append((x, y))

    return coords


def build_base_coords():
    """
    Build full coordinate dict:
    - LT, RT, LB, RB = 4 corner-based starting points
    - cells = list of 64 cell centers
    """
    coords = build_cell_coordinates()
    return {
        "cells": coords,
        "LT": coords[0],  # (0,0) cell
        "RT": coords[7],  # (0,7) cell
        "LB": coords[56],  # (7,0) cell
        "RB": coords[63],  # (7,7) cell
    }
