"""Offline grid occupancy encoder from the archived route conversion script."""

# This exporter used its own scaled grid and time step.
GRID_SIZE = 16
CELL_SIZE = 200
TIME_STEP = 20
MAP_LENGTH = GRID_SIZE * CELL_SIZE
NUM_CELLS = GRID_SIZE**2
import numpy as np


class Drone:
    def __init__(self, start_position, speed, tasks, drone_id, grid_size):
        self.start_position = start_position
        self.current_position = start_position
        self.speed = speed
        self.tasks = tasks
        self.task_index = 0
        self.time_in_current_task = 0
        self.drone_id = drone_id
        self.grid_size = grid_size
        self.current_pos_float = np.array(self.start_position, dtype=np.float64)

    def _to_float_coords(self, position):
        row, col = divmod(position, self.grid_size)
        return np.array(
            [col * CELL_SIZE + CELL_SIZE / 2, row * CELL_SIZE + CELL_SIZE / 2], dtype=np.float64
        )

    def _to_grid_position(self, coords):
        col, row = coords // CELL_SIZE
        return int(row) * self.grid_size + int(col)

    def move(self, time_step):
        if self.task_index < len(self.tasks):
            target, wait_time = self.tasks[self.task_index]
            wait_time *= 60  # Convert wait time from minutes to seconds
            target_coords = self._to_float_coords(target)
            direction = target_coords - self.current_pos_float
            distance = np.linalg.norm(direction)

            if distance > self.speed * time_step:
                direction = direction / distance
                self.current_pos_float += direction * self.speed * time_step
            else:
                self.current_pos_float = target_coords
                self.time_in_current_task += time_step
                if self.time_in_current_task >= wait_time:
                    self.task_index += 1
                    self.time_in_current_task = 0

            self.current_position = self._to_grid_position(self.current_pos_float)
            return self.current_position, self.drone_id
        return self.start_position, self.drone_id


def simulate(drones, grid_size, duration, time_step):
    num_steps = int(duration / time_step)
    drone_history = {
        drone.drone_id: np.zeros((num_steps, grid_size * grid_size), dtype=int) for drone in drones
    }
    for step in range(num_steps):
        current_time = step * time_step
        for drone in drones:
            position, drone_id = drone.move(time_step)
            if current_time % time_step < 1e-6:
                drone_history[drone_id][step, position] = 1
    return drone_history


def occupancy(station_id, order, demand):
    """Encode one library entry in cell-major order, zero-padding to 96 slots."""
    side = MAP_LENGTH / 4
    start = ((station_id // 4 + 0.5) * side, (station_id % 4 + 0.5) * side)
    tasks = [(int(c), float(demand[c])) for c in order]
    drone = Drone(start, 8.5, tasks, 0, GRID_SIZE)
    ticks = min(int(sum(t * 60 for _, t in tasks) / TIME_STEP), 96)
    result = np.zeros((256, 96), dtype=np.uint8)
    for tick in range(ticks):
        cell, _ = drone.move(TIME_STEP)
        result[cell, tick] = 1
    return result
