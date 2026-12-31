"""Success rate, path length and time of the RRT over many seeds, against A*.

    python tools/benchmark.py --seeds 30

Planning only, no simulator. Added after the coursework (December 2026).

A* searches the same map, under the same three rules, to the same goal point. Its grid
path is then shortened by cutting corners wherever the straight line still passes the
same edge checks as the RRT. The result is a near-shortest reference, not a proven
optimum. Times are CPU seconds of this process, so other programs do not distort them.

Writes experiments/benchmark/results.csv and summary.txt
"""
import argparse
import csv
import heapq
import io
import math
import os
import platform
import random
import statistics
import sys
import tempfile
import time
from contextlib import redirect_stdout

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "planner"))

import numpy as np
from rdflib import Graph

import rrt
from course import MAP_NAME, PROJECTION, RULES, load_cases, load_map, world_to_pixel
from geometry import edge_enters_egg, edge_enters_polygon, point_in_polygon
from run import build_map

OUT = os.path.join(ROOT, "experiments", "benchmark")


def edge_ok(case, clearance, theta, goal, a, b):
    """Rules F1, F2 and F3 for one straight edge, in plain Python."""
    if rrt.edge_clearance(clearance, a, b) < theta:
        return False
    if any(edge_enters_egg(a, b, person) for person in case.people):
        return False
    return not any(edge_enters_polygon(a, b, zone.polygon) for zone in case.restricted_zones
                   if not point_in_polygon(goal, zone.polygon))


def allowed_cells(case, clearance, theta, goal):
    X, Z = rrt.all_cell_centers()
    ok = clearance >= theta
    for person in case.people:
        ok &= ~rrt.egg_mask(person, X, Z)
    for zone in case.restricted_zones:
        if not point_in_polygon(goal, zone.polygon):
            ok &= ~rrt.polygon_mask(zone.polygon, X, Z)
    return ok


def a_star(ok, start, goal):
    """Shortest 8-connected cell path from start to goal, or None."""
    size = PROJECTION.size
    ok = ok.tolist()
    best = {start: 0.0}
    parent = {start: None}
    heap = [(math.dist(start, goal), start)]
    done = set()
    while heap:
        _, cell = heapq.heappop(heap)
        if cell == goal:
            path = []
            while cell is not None:
                path.append(cell)
                cell = parent[cell]
            return path[::-1]
        if cell in done:
            continue
        done.add(cell)
        x, z = cell
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nx, nz = x + dx, z + dz
                if not (dx or dz) or not (0 <= nx < size and 0 <= nz < size) or not ok[nz][nx]:
                    continue
                # a diagonal step touches both side cells, so both must be allowed
                if ok[z][nx] and ok[nz][x]:
                    cost = best[cell] + math.hypot(dx, dz)
                    if cost < best.get((nx, nz), math.inf):
                        best[(nx, nz)] = cost
                        parent[(nx, nz)] = cell
                        heapq.heappush(heap, (cost + math.dist((nx, nz), goal), (nx, nz)))
    return None


def shorten(points, ok):
    """From each point jump to the furthest later point that a legal straight edge reaches."""
    kept = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and not ok(points[i], points[j]):
            j -= 1
        kept.append(points[j])
        i = j
    return kept


def length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def reference(case, map_path, theta):
    """Near-shortest legal path to the goal the RRT also uses: (points, A* CPU seconds)."""
    x_img, z_img, colors = load_map(map_path)
    _occupied, goal_mask, clearance = rrt.build_grids(x_img, z_img, colors, case.goal_object)
    with redirect_stdout(io.StringIO()):
        goal, _ = rrt.choose_goal(case, goal_mask, clearance, theta, x_img, z_img, colors)
    begin = time.process_time()
    cells = a_star(allowed_cells(case, clearance, theta, goal),
                   world_to_pixel(*case.start_world), world_to_pixel(*goal))
    seconds = time.process_time() - begin
    points = [case.start_world] + [rrt.pixel_center(*c) for c in cells[1:-1]] + [goal]
    check = lambda a, b: edge_ok(case, clearance, theta, goal, a, b)
    points = shorten(points, check)
    illegal = sum(not check(a, b) for a, b in zip(points, points[1:]))
    return points, seconds, illegal


class ShaclTimer:
    """Stands in for the pyshacl module inside rrt.py and adds up the time spent in it."""
    def __init__(self, module):
        self.module, self.seconds, self.calls = module, 0.0, 0

    def validate(self, *args, **kwargs):
        begin = time.process_time()
        result = self.module.validate(*args, **kwargs)
        self.seconds += time.process_time() - begin
        self.calls += 1
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    seeds = parser.parse_args().seeds

    rules = Graph().parse(RULES, format="turtle")
    theta = rrt.read_theta(RULES)
    timer = rrt.pyshacl = ShaclTimer(rrt.pyshacl)
    rows, lines = [], []
    with tempfile.TemporaryDirectory() as tmp:
        map_path = os.path.join(tmp, MAP_NAME)
        with redirect_stdout(io.StringIO()):
            build_map(map_path)
            rrt.furniture_footprints()       # cached from here on, as in a batch run
        for case in load_cases():
            points, a_star_seconds, illegal = reference(case, map_path, theta)
            for seed in range(seeds):
                shacl_before, begin = timer.seconds, time.process_time()
                with redirect_stdout(io.StringIO()):
                    s = rrt.plan_case(case, random.Random(f"{seed}:{case.id}"), map_path,
                                      os.path.join(tmp, "record.ttl"), rules, theta)
                rows.append({
                    "case": case.id, "goal": case.goal_object, "seed": seed,
                    "found": int(s["found"]), "iterations": s["iterations"],
                    "candidates": s["candidates"], "path_length": round(s["path_length"], 3),
                    "cpu_seconds": round(time.process_time() - begin, 3),
                    "shacl_seconds": round(timer.seconds - shacl_before, 3),
                    "reference_length": round(length(points), 3),
                    "a_star_seconds": round(a_star_seconds, 3),
                    "reference_illegal_edges": illegal})
            print(f"{case.id} done", flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def ratio(r):
        return r["path_length"] / r["reference_length"]

    lines += [f"{seeds} seeds (0..{seeds - 1}) x 10 cases, iteration limit {rrt.MAX_ITERATIONS}, "
              "planning only (no simulator)",
              f"Python {platform.python_version()}, {platform.system()} {platform.machine()}; "
              "times are CPU seconds per run", "",
              "case   goal          found  RRT length m          ref m  RRT/ref  "
              "candidates       time s       A* s",
              "                            mean (min-max)               mean     "
              "median (max)     median (max)"]
    for case_id in dict.fromkeys(r["case"] for r in rows):
        group = [r for r in rows if r["case"] == case_id]
        ok = [r for r in group if r["found"]]
        lengths = [r["path_length"] for r in ok]
        tries = [r["candidates"] for r in group]
        cpu = [r["cpu_seconds"] for r in group]
        spread = f"{statistics.mean(lengths):.2f} ({min(lengths):.2f}-{max(lengths):.2f})"
        lines.append(
            f"{case_id}  {group[0]['goal']:12s}  {len(ok):2d}/{len(group):2d}  {spread:20s}  "
            f"{group[0]['reference_length']:5.2f}  {statistics.mean(map(ratio, ok)):7.2f}  "
            f"{f'{statistics.median(tries):.0f} ({max(tries)})':15s}  "
            f"{f'{statistics.median(cpu):.2f} ({max(cpu):.2f})':11s}  "
            f"{group[0]['a_star_seconds']:.2f}")
    ok = [r for r in rows if r["found"]]
    total = sum(r["cpu_seconds"] for r in rows)
    lines += ["",
              f"found: {len(ok)}/{len(rows)}",
              f"RRT length / reference length: mean {statistics.mean(map(ratio, ok)):.2f}, "
              f"median {statistics.median(map(ratio, ok)):.2f}, worst {max(map(ratio, ok)):.2f}",
              f"time per run: median {statistics.median(r['cpu_seconds'] for r in rows):.2f} s, "
              f"worst {max(r['cpu_seconds'] for r in rows):.2f} s",
              f"SHACL checks: {timer.calls} calls, {1000 * timer.seconds / timer.calls:.2f} ms each, "
              f"{100 * timer.seconds / total:.0f}% of all planning time",
              f"reference path edges that break a rule: "
              f"{sum(r['reference_illegal_edges'] for r in rows if r['seed'] == 0)}"]
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
