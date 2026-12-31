"""Build the map, then plan the test cases.

    python planner/run.py                      # all ten cases, seed 0
    python planner/run.py --case tc_07 --seed 4

Writes output/map.npz and output/<case>/record.ttl (every candidate edge, as RDF).
"""
import argparse
import os
import random

from rdflib import Graph

import rrt
from course import (MAP_NAME, OUTPUT, PROJECTION, RECORD_NAME, RULES, load_cases,
                    load_scan, save_map, world_to_pixel)
from map_filter import filter_points


def build_map(path):
    coords, colors = filter_points(*load_scan())
    x_img, z_img = world_to_pixel(coords[:, 0], coords[:, 2], PROJECTION)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_map(path, x_img, z_img, colors)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", help="one test case id (default: all ten)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    args = parser.parse_args()

    map_path = os.path.join(OUTPUT, MAP_NAME)
    build_map(map_path)
    rules = Graph().parse(RULES, format="turtle")
    theta = rrt.read_theta(RULES)

    for case in load_cases(args.case):
        print(f"{case.id}: go to {case.goal_object}")
        folder = os.path.join(OUTPUT, case.id)
        os.makedirs(folder, exist_ok=True)
        # one generator per case, so a case gives the same path alone or in a batch
        rng = random.Random(f"{args.seed}:{case.id}")
        rrt.plan_case(case, rng, map_path, os.path.join(folder, RECORD_NAME), rules, theta)


if __name__ == "__main__":
    main()
