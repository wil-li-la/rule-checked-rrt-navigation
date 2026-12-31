"""What happens when the rules make the goal unreachable?

Run:  python tests/test_unreachable.py     (needs the course files)

Takes tc_05 ("go to the refrigerator") and adds a restricted zone, 1.2 m wide, around
the robot's start. No goal is inside it, so rule F2 forbids every way out. The planner
must say that there is no goal, write a record without a path, and not keep searching.
"""
import os
import random
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "planner"))

from rdflib import RDF, Graph

import rrt
from course import MAP_NAME, RECORD_NAME, RULES, load_cases
from run import build_map

if __name__ == "__main__":
    case = load_cases("tc_05")[0]
    x, z = case.start_world
    fence = type(case.restricted_zones[0])(
        "zone_fence", [(x - .6, z - .6), (x + .6, z - .6), (x + .6, z + .6), (x - .6, z + .6)])
    case = case._replace(restricted_zones=case.restricted_zones + [fence])
    rules = Graph().parse(RULES, format="turtle")
    with tempfile.TemporaryDirectory() as folder:
        map_path, record = os.path.join(folder, MAP_NAME), os.path.join(folder, RECORD_NAME)
        build_map(map_path)
        begin = time.time()
        result = rrt.plan_case(case, random.Random(0), map_path, record, rules, rrt.read_theta(RULES))
        seconds = time.time() - begin
        graph = Graph().parse(record, format="turtle")
    assert result["found"] is False
    assert not list(graph.subjects(RDF.type, rrt.HW2.PathEdge))
    assert not list(graph.subjects(RDF.type, rrt.HW2.Edge)), "it should stop before searching"
    print(f"PASS  no goal reported after {seconds:.1f} s, record written without a path")
