import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def generate_random_distribution(grid_size, total_value, region_ratio):
    num_regions = grid_size**2
    active_regions = int(num_regions * region_ratio)
    target = np.zeros(num_regions, dtype=int)
    indices = np.random.choice(num_regions, active_regions, replace=False)
    values = np.random.multinomial(total_value, np.ones(active_regions) / active_regions)
    target[indices] = values
    return target


def generate_uniform_distribution(grid_size, total_value, region_ratio):
    num_regions = grid_size**2
    active_regions = int(num_regions * region_ratio)
    target = np.zeros(num_regions, dtype=int)
    indices = np.random.choice(num_regions, active_regions, replace=False)
    values = np.full(active_regions, total_value // active_regions)
    remainder = total_value % active_regions
    if remainder > 0:
        values[:remainder] += 1
    target[indices] = values
    return target


def generate_center_weighted_distribution(
    grid_size, total_value, region_ratio, steepness, mode="decreasing"
):
    num_regions = grid_size**2
    active_regions = int(num_regions * region_ratio)
    center = (grid_size // 2, grid_size // 2)
    target = np.zeros((grid_size, grid_size), dtype=float)
    for i in range(grid_size):
        for j in range(grid_size):
            distance = np.sqrt((i - center[0]) ** 2 + (j - center[1]) ** 2)
            if mode == "decreasing":
                target[i, j] = np.exp(-steepness * distance)
            elif mode == "increasing":
                target[i, j] = 1 - np.exp(-steepness * distance)
    flat_target = target.flatten()
    indices = np.argsort(flat_target)[-active_regions:]
    weights = flat_target[indices]
    weights /= weights.sum()
    values = np.random.multinomial(total_value, weights)
    final_target = np.zeros(num_regions, dtype=int)
    final_target[indices] = values
    return final_target


def generate_center_distribution(
    grid_size, total_value, region_ratio, center_position=None, randomness=0.1
):
    if center_position is None:
        center_position = (grid_size // 2, grid_size // 2)
    x_center, y_center = center_position
    distances = np.zeros((grid_size, grid_size))
    for i in range(grid_size):
        for j in range(grid_size):
            distances[i, j] = np.sqrt((i - x_center) ** 2 + (j - y_center) ** 2)
    max_distance = distances.max()
    weights = 1 - (distances / max_distance)
    weights = np.clip(weights, 0, None)
    random_factors = 1 + randomness * (np.random.rand(grid_size, grid_size) - 0.5)
    weights = weights * random_factors
    total_cells = grid_size * grid_size
    non_zero_cells = int(total_cells * region_ratio)
    flat_weights = weights.flatten()
    sorted_indices = np.argsort(-flat_weights)
    selected_indices = sorted_indices[:non_zero_cells]
    selected_weights = flat_weights[selected_indices]
    task_values = (selected_weights / selected_weights.sum()) * total_value
    flat_grid = np.zeros_like(flat_weights)
    flat_grid[selected_indices] = task_values
    grid = flat_grid.reshape((grid_size, grid_size))
    integer_grid = np.floor(grid).astype(int)
    current_total = integer_grid.sum()
    error = total_value - current_total
    for idx in np.random.choice(selected_indices, size=abs(error), replace=False):
        if error > 0:
            integer_grid.flat[idx] += 1
        elif error < 0 and integer_grid.flat[idx] > 0:
            integer_grid.flat[idx] -= 1
    return integer_grid.flatten()


def save_target_file(target, filename):
    np.savetxt(f"{filename}.target", target.reshape(1, -1), fmt="%d", delimiter=",")


def generate_heatmap(target, grid_size, filename):
    heatmap = target.reshape(grid_size, grid_size)
    plt.figure(figsize=(6, 6))
    plt.imshow(heatmap, cmap="Blues", interpolation="nearest")
    plt.colorbar(label="Value")
    for i in range(grid_size):
        for j in range(grid_size):
            plt.text(j, i, int(heatmap[i, j]), ha="center", va="center", color="black", fontsize=8)
    plt.title(f"Heatmap of {filename}")
    plt.savefig(f"{filename}.png")
    plt.close()


def batch_generate_targets(output_root="generated_targets", save_heatmap=True):
    grid_size = 16
    total_value = 2400
    region_ratio = 0.7
    steepness = 0.5
    randomness = 0.2
    center_position = (4, 4)
    num_per_type = 10

    all_types = ["random"]

    for dist_type in all_types:
        folder = Path(output_root) / dist_type
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(1, num_per_type + 1):
            if dist_type == "random":
                target = generate_random_distribution(grid_size, total_value, region_ratio)
                name = f"random_{total_value}_{region_ratio}_{i:02d}"
            elif dist_type == "uniform":
                target = generate_uniform_distribution(grid_size, total_value, region_ratio)
                name = f"uniform_{total_value}_{region_ratio}_{i:02d}"
            elif dist_type == "center_decreasing":
                target = generate_center_weighted_distribution(
                    grid_size, total_value, region_ratio, steepness, mode="decreasing"
                )
                name = f"center_decreasing_{total_value}_{region_ratio}_{steepness}_{i:02d}"
            elif dist_type == "center_increasing":
                target = generate_center_weighted_distribution(
                    grid_size, total_value, region_ratio, steepness, mode="increasing"
                )
                name = f"center_increasing_{total_value}_{region_ratio}_{steepness}_{i:02d}"
            elif dist_type == "custom_center":
                target = generate_center_distribution(
                    grid_size, total_value, region_ratio, center_position, randomness
                )
                name = f"custom_center_{total_value}_{region_ratio}_{center_position[0]}_{center_position[1]}_{randomness}_{i:02d}"
            else:
                continue

            full_path = folder / name
            save_target_file(target, str(full_path))
            if save_heatmap:
                generate_heatmap(target, grid_size, str(full_path))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate a new random example demand grid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--coverage", type=float, default=0.5, choices=[0.3, 0.4, 0.5, 0.6, 0.7])
    args = parser.parse_args()
    np.random.seed(args.seed)
    folder = Path(__file__).resolve().parents[1] / "outputs/generated"
    folder.mkdir(parents=True, exist_ok=True)
    demand = generate_random_distribution(16, 2400, args.coverage)
    save_target_file(demand, folder / f"example_{args.coverage}_{args.seed}")
