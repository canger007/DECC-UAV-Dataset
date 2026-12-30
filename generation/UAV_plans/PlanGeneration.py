import argparse
import configparser
import random

import numpy as np
import pandas as pd
from pathlib import Path


from MapSetting import MapSetting
from RouteGeneration import RouteGeneration


def main(is_cost_based=False, is_multiple_stations=False):
    # 1. Set the configuration
    dataset_path = str(Path(__file__).resolve().parents[2] / "outputs" / "generated" / dataset_name)
    if not Path(dataset_path).exists():
        Path(dataset_path).mkdir(parents=True, exist_ok=True)

    plans_in_map_path = dataset_path

    # 2. set the map
    map_setting = MapSetting()
    map_setting.setting_default(256, stations_num, total_hover_time, map_length)  # 这行记得改
    # path_map = '../datasets/Map/transport/' + map_name + '.csv'
    # map_setting.setting_read(path_map)

    # 3. generate plans and grouping them
    if is_cost_based:
        plans_generation_and_grouping_normal(map_setting, plans_in_map_path)
    elif is_multiple_stations:
        plans_generation_for_multiple_stations(map_setting, plans_in_map_path)
    else:
        plans_generation_and_grouping_stations(map_setting, plans_in_map_path)

    return


def plans_generation_and_grouping_stations(map_setting, plans_in_map_path):
    energy_data = {}
    all_plans_data = {}

    for station_idx in range(stations_num):
        # 1. generate the plans given the start/end station
        data = generate_plans_for_sensing(map_setting, station_idx)
        generated_plans = pd.DataFrame(data)

        # output_path = dataset_path + '/all_plans.plans'
        # costs = []
        # with open(output_path, 'w', newline='', encoding='utf-8') as outputFile:
        #     for index, plan in generated_plans.iterrows():
        #         # write the cost of plan and write each dimension of the plan
        #         line = str(plan['cost']) + ':' + ','.join(map(str, plan['plan']))
        #         # write a line to the file
        #         outputFile.write(line + '\n')
        #         costs.append(plan['cost'])
        # outputFile.close()

        # 2. group the generated plans into different agents
        # calculate the rank of cost column, from low to high
        generated_plans["rank"] = generated_plans["cost"].rank(method="min", ascending=True)
        # check if all values are the same
        if generated_plans["rank"].nunique() == 1:
            # divide data into groups on average
            generated_plans["group"] = generated_plans["rank"] // (
                generated_plans.shape[0] // quantile_groups_num
            )
        else:
            # divide data into groups using quantile-based discretion function
            generated_plans["group"] = pd.qcut(
                generated_plans["rank"], quantile_groups_num, labels=False
            )
        # secondary grouping to all agents, and all old groups are equally grouped into the new ones
        generated_plans["agent_group"] = generated_plans.groupby("group").cumcount() % int(
            agents_num
        )

        # 3. store new groups in dataframe
        for a_idx in generated_plans["agent_group"].unique():
            plans_in_agent = generated_plans[generated_plans["agent_group"] == a_idx]
            agent_group_path = plans_in_map_path + "/agent_" + str(a_idx)
            if not Path(agent_group_path).exists():
                Path(agent_group_path).mkdir()

            # whether is cost-based or not (location-based)
            plans = plans_in_agent["plan"].tolist()
            costs = plans_in_agent["cost"].tolist()
            # construct the plans into the new format
            combined_plans = [f"{x}:{','.join(map(str, y))}" for x, y in zip(costs, plans)]
            # output into an agent file
            agent_path = agent_group_path + "/" + str(station_idx) + ".plans"
            with open(agent_path, "w", newline="", encoding="utf-8") as outputAgentFile:
                for line in combined_plans:
                    outputAgentFile.write(line + "\n")
            outputAgentFile.close()
            # store the energy row to the energy file
            energy_row = int(station_idx + a_idx * stations_num)
            complementary_num = plans_num - len(costs)
            energy_data[energy_row] = costs + [
                0 for i in range(complementary_num) if complementary_num > 0
            ]
            # write to all plans file
            for row in range(len(plans)):
                all_plans_data[row + len(plans) * energy_row] = plans[row]

    return


def plans_generation_for_multiple_stations(map_setting, plans_in_map_path):
    v_cells_data = pd.DataFrame(columns=[f"agent_{i}" for i in range(agents_num)])
    stations = []

    for a_idx in range(agents_num):
        station_idx = a_idx % stations_num
        stations.append(station_idx)
        data = generate_plans_for_sensing(map_setting, station_idx)

        generated_plans = pd.DataFrame(data)
        generated_plans = generated_plans.sort_values(by="cost", ascending=True)
        agent_group_path = plans_in_map_path + "/agent_" + str(a_idx) + ".plans"
        plans = generated_plans["plan"].tolist()
        costs = generated_plans["cost"].tolist()
        # construct the plans into the new format
        combined_plans = [f"{x * 5}:{','.join(map(str, y))}" for x, y in zip(costs, plans)]
        # output into an agent file
        with open(agent_group_path, "w", newline="", encoding="utf-8") as outputAgentFile:
            for line in combined_plans:
                outputAgentFile.write(line + "\n")
        outputAgentFile.close()

        visited_cells_order = generated_plans["visited_cells"].tolist()
        v_cells_data[f"agent_{a_idx}"] = visited_cells_order

    # output the departure/return station and the order of visited cells
    v_cells_data.loc["station"] = stations
    v_cells_path = plans_in_map_path + "/visited_cells_order.csv"
    v_cells_data.to_csv(v_cells_path, index=True)

    # output the target
    target_values = []
    for c_idx in range(cells_num):
        target_values.append(map_setting.cells[c_idx]["value"])
    target_string = ",".join(map(str, target_values))
    target_path = plans_in_map_path + "/sensing.target"
    with open(target_path, "w", newline="", encoding="utf-8") as outputTargetFile:
        outputTargetFile.write(target_string)
    outputTargetFile.close()


def plans_generation_and_grouping_normal(map_setting, plans_in_map_path):
    # 1. generate the plans given all start/end station
    data = generate_plans_for_sensing(map_setting)
    generated_plans = pd.DataFrame(data)

    # 2. sort the generated plans by costs
    generated_plans = generated_plans.sort_values(by="cost", ascending=True)

    # 3. store new groups in dataframe
    for a_idx in range(agents_num):
        agent_group_path = plans_in_map_path + "/agent_" + str(a_idx) + ".plans"

        plans = generated_plans["plan"].tolist()
        costs = generated_plans["cost"].tolist()
        # construct the plans into the new format
        combined_plans = [f"{x}:{','.join(map(str, y))}" for x, y in zip(costs, plans)]
        # output into an agent file
        with open(agent_group_path, "w", newline="", encoding="utf-8") as outputAgentFile:
            for line in combined_plans:
                outputAgentFile.write(line + "\n")
        outputAgentFile.close()

    return


def generate_plans_for_sensing(map_setting, station_idx=None):
    plans_all = {"plan": [], "cost": [], "visited_cells": []}
    if station_idx is None:
        station_idx = 0

    plans_num_to_generate = int(plans_num * quantile_groups_num)
    for i in range(plans_num_to_generate):
        if i == 0:
            print("Generating", plans_num_to_generate, "plans at station", station_idx)

        # num of visited cells: group, at most 4 visited cells
        group_num = int(plans_num_to_generate / max_visited_cells_num)
        visited_cells_num = int(i / group_num) + 1

        # find the route (visited cells and energy consumption) used in this plan
        drone_route = RouteGeneration()
        drone_route.find_route(station_idx, visited_cells_num, map_setting)
        plan_cost = drone_route.flight_time / 3600
        plan = drone_route.hover_time_arr
        visited_cells_order = drone_route.visited_cells

        # # plans have time information, prevent over-sensing and under-sensing
        # plan_dim_len = cells_num * total_hover_time
        # plan = np.zeros(plan_dim_len)
        # # the average time that a drone spends on each visited cell
        # length_of_timeslot = int(total_hover_time / visited_cells_num)
        # # the order that a drone visits a cell
        # visited_order = 0
        # for v_cell in drone_route.visited_cells:
        #     # the starting index in a dimension of a plan
        #     plan_dim_id_start = int(v_cell) * total_hover_time
        #     """
        #     For each visited cell, find the starting index of the plan (every # of timeslots), then find the
        #     order of the visited cell (average time spent on each cell, as the visited cell with former order
        #     will occupy the former time), and the average time spent on the current visited cell.
        #     """
        #     for slot in range(length_of_timeslot):
        #         plan[plan_dim_id_start + visited_order * length_of_timeslot + slot] += 1
        #     visited_order += 1

        plans_all["plan"].append(plan)
        plans_all["cost"].append(plan_cost)
        plans_all["visited_cells"].append(visited_cells_order)

    return plans_all


if __name__ == "__main__":
    config = configparser.ConfigParser()
    config.read(
        Path(__file__).resolve().parents[1] / "conf/generation.properties", encoding="utf-8"
    )

    dataset_name = config.get("plan", "dataset")
    plans_num = int(config.get("plan", "planNum"))
    agents_num = int(config.get("plan", "agentsNum"))
    total_hover_time = int(config.get("plan", "timeslots"))
    max_visited_cells_num = int(config.get("plan", "maxVisitedCells"))
    quantile_groups_num = int(config.get("plan", "groupsNum"))
    map_name = config.get("map", "mapName")
    cells_num = int(config.get("map", "cellsNum"))
    stations_num = int(config.get("map", "stationsNum"))
    map_length = int(config.get("map", "mapLength"))
    plan_dim_len = int(cells_num * total_hover_time)
    battery_capacity = int(config.get("power", "batteryCapacity"))

    parser = argparse.ArgumentParser(description="Generate a fresh 256-cell route library")
    parser.add_argument("--agents", type=int, default=agents_num)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.agents <= 128:
        parser.error("--agents must be between 1 and 128")
    random.seed(args.seed)
    np.random.seed(args.seed)
    agents_num = args.agents
    dataset_name = f"routes_{agents_num}_{args.seed}"
    main(False, True)
