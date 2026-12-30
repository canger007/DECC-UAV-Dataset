from pathlib import Path
import random

import numpy as np
import networkx as nx
import itertools
import configparser

from PowerConsumption import PowerConsumption


class RouteGeneration:
    def __init__(self):
        # output results
        self.visited_cells = None
        self.energy_consumption = None
        self.hover_time_arr = None
        self.distance_total = None  # meter
        self.flight_time = None  # second

        # plan information
        self.agent_id = None
        self.plan_id = None
        self.visited_cells_num = None

        # power information
        self.hover_power = None
        self.flight_power = None
        self.ground_speed = None

        # map information
        self.cells = None
        self.stations = None

    def find_route(self, station_idx, visited_cells_num, map_setting):
        """
        To find a route or trajectory of a drone, including the departure/destination, indexes and the order of visited
        cells, the hovering time over each visited cell, the traveling distance, and the total energy consumption on
        traveling these visited cell.
        :param station_idx: index of the charging (base) station
        :param visited_cells_num: the number of visited cells by the drone (agent)
        :param map_setting: the information of a sensing map
        :return:
        """

        self.cells = map_setting.cells
        self.stations = map_setting.stations

        # 1. start and end at the same charging station (departure and destination)
        station = self.stations[station_idx]

        # 2. find the indexes of visited cell randomly within the searching range
        self.visited_cells = []
        # find the searching range of a drone, that is, the indexes of cells close to the start/end charging station
        search_range_cells = map_setting.groups_station_coverage[station["id"]].copy()
        # choose the number of visited cells in a random way
        if len(search_range_cells) >= visited_cells_num:
            total_value = 0
            while total_value == 0:
                total_value = 0
                self.visited_cells = random.sample(search_range_cells, visited_cells_num)
                for v_cell_id in self.visited_cells:
                    total_value += self.cells[v_cell_id]["value"]

        else:
            print(
                f"The searching range is too small! We need f{visited_cells_num} "
                f"but only have f{len(search_range_cells)}"
            )
            return

        # 3. find the shortest path via visited cells using Dijkstra's algorithm based on TSP problem
        tsp_solution, distance_total = self.Dijkstra_shortest_path(station)
        shortest_route_indexes = [int(x) for x in tsp_solution[1:-1]]
        self.distance_total = distance_total
        self.visited_cells = shortest_route_indexes

        # 4. calculate the hovering time over visited cells (AVERAGE allocated)
        self.hover_time_arr = np.zeros(len(self.cells))
        self.hover_time_arr[shortest_route_indexes] = 24 / visited_cells_num
        # visited_cells_values = []
        # for v_cell_id in shortest_route_indexes:
        #     visited_cells_values.append(self.cells[v_cell_id]['value'])
        # visited_cells_values = np.array(visited_cells_values) * 24 / sum(visited_cells_values)
        # self.hover_time_arr[shortest_route_indexes] = visited_cells_values

        # 5. calculate the total energy consumption
        self.power_in_constant_params()
        # calculate the flight energy consumption
        self.flight_time = distance_total / self.ground_speed
        self.energy_consumption = self.flight_power * self.flight_time

    def find_route_delivery(self, visited_cells, map_setting, weight):
        self.cells = map_setting.cells
        self.stations = map_setting.stations

        # start and end at the same charging station (departure and destination)
        station = self.stations[0]

        # find the shortest path via visited cells using Dijkstra's algorithm based on TSP problem
        self.visited_cells = visited_cells

        tsp_solution, distance_total = self.Dijkstra_shortest_path(station)
        shortest_route_indexes = [int(x) for x in tsp_solution[1:-1]]
        hover_time_arr = np.zeros(len(self.cells))
        hover_time_arr[shortest_route_indexes] = 1

        # Update the output of the Route
        self.hover_time_arr = hover_time_arr
        self.distance_total = distance_total

        # calculate the total energy consumption
        self.power_in_constant_params(weight_mass=weight)
        self.flight_time = self.distance_total / self.ground_speed
        self.energy_consumption = self.flight_power * self.flight_time

    def power_in_constant_params(
        self, weight_mass=None, air_density=None, air_speed=None, ground_speed=None
    ):
        """
        To calculate the power consumption of hovering and flying by using the default (constant) parameters of
        ground speed, air density and air speed.
        :return:
        """
        power_consumption = PowerConsumption()
        config = configparser.ConfigParser()
        config.read(
            Path(__file__).resolve().parents[1] / "conf/generation.properties", encoding="utf-8"
        )
        power_consumption.set_params(config, weight_mass, air_density, air_speed, ground_speed)
        power_consumption.calc_power()
        self.hover_power = power_consumption.hover_power
        self.flight_power = power_consumption.flight_power
        self.ground_speed = power_consumption.ground_speed

    def Dijkstra_shortest_path(self, start):
        # Create a graph
        G = nx.Graph()
        # Define nodes and their coordinates, and add nodes to the graph
        points = {"station": (start["x"], start["y"])}
        for v_cell_id in self.visited_cells:
            cell = self.cells[v_cell_id]
            points[str(v_cell_id)] = (cell["x"], cell["y"])
        # Calculate pairwise distances between points and create a complete graph
        for p1, p2 in itertools.combinations(points.keys(), 2):
            distance = (
                (points[p1][0] - points[p2][0]) ** 2 + (points[p1][1] - points[p2][1]) ** 2
            ) ** 0.5
            G.add_edge(p1, p2, weight=distance)
        # Find the TSP solution using NetworkX, assume the first node is the start/end point
        tsp_solution = nx.approximation.traveling_salesman_problem(G, cycle=True)
        # Calculate the total distance of the TSP route
        total_distance = sum(
            G[point1][point2]["weight"]
            for point1, point2 in zip(tsp_solution[:-1], tsp_solution[1:])
        )

        return tsp_solution, total_distance
