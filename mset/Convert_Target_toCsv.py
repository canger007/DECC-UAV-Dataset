import os
import csv
from typing import List, Union


def read_target_64(target_path: str, num_cells: int = 64) -> List[float]:
    """
    读取 target 文件中的数值，返回长度为 num_cells 的 float 列表。

    兼容常见格式：
    - 每行一个数
    - 一行多个数（空格/逗号分隔）
    - 混合空白行

    Raises:
        ValueError: 数量不足或无法解析
    """
    values: List[float] = []
    with open(target_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 支持逗号或空白分隔
            parts = [p for p in line.replace(",", " ").split() if p]
            for p in parts:
                values.append(float(p))

    if len(values) < num_cells:
        raise ValueError(f"Target values < {num_cells}: got {len(values)} from {target_path}")
    if len(values) > num_cells:
        # 多出来的值直接截断，避免某些文件尾部有额外信息
        values = values[:num_cells]

    return values


def target_to_mission_csv(
    target_values: Union[List[float], str],
    mission_csv_path: str,
    grid_width: int = 8,
    z_value: float = 0.0,
    include_base: bool = False,
) -> str:
    """
    将 64 维 target 转为 MeasureSensing 需要的 mission_csv 格式：
    header: type,id,x,y,z,value
    每个 cell 一行：SENSE,<id>,<x>,<y>,<z>,<value>

    Args:
        target_values: 64 个数的列表，或 target 文件路径(str)
        mission_csv_path: 输出 csv 路径
        grid_width: 网格宽（8x8 默认 8）
        z_value: 写入的 z 值（MeasureSensing 不用 z，但列必须存在）
        include_base: 是否额外写 BASE 行（MeasureSensing 会跳过 BASE）

    Returns:
        mission_csv_path
    """
    # 允许直接传入文件路径
    if isinstance(target_values, str):
        target_list = read_target_64(target_values, num_cells=grid_width * grid_width)
    else:
        target_list = [float(v) for v in target_values]
        expected = grid_width * grid_width
        if len(target_list) != expected:
            raise ValueError(f"target_values length must be {expected}, got {len(target_list)}")

    os.makedirs(os.path.dirname(mission_csv_path) or ".", exist_ok=True)

    with open(mission_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["type", "id", "x", "y", "z", "value"])

        if include_base:
            # BASE 行对统计无影响，只是占位（可选）
            writer.writerow(["BASE", "base", 0, 0, z_value, 0])

        for cell_id, v in enumerate(target_list):
            x = cell_id % grid_width
            y = cell_id // grid_width
            writer.writerow(["SENSE", cell_id, float(x), float(y), float(z_value), float(v)])

    return mission_csv_path


if __name__ == "__main__":
    # 示例：把 target 文件转为 mission_csv
    target_path = "../Target/random(64cell)/random_200_0.3_01.target"  # 替换成你的 target 文件路径
    out_csv = "missions/random_200_0.3_01.csv"

    mission_path = target_to_mission_csv(target_path, out_csv)
    print(f"Mission CSV saved to: {mission_path}")
