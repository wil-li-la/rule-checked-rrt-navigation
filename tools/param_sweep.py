"""How do the RRT step size and goal bias change the search?

Changes one setting at a time from the final planner (step 0.35 m, goal bias 0.15),
plans all 10 cases with several seeds, and records search effort and path quality.
Planning only: no Habitat driving here.

Run:  python tools/param_sweep.py <temp_dir> <out_dir>   (after planner/run.py)
Writes results.csv and summary.txt to <out_dir>. The recorded run is in
experiments/param_sweep/.
"""
import csv
import io
import os
import random
import sys
from contextlib import redirect_stdout

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "planner"))

from rdflib import Graph

import rrt as planner
from course import MAP_NAME, OUTPUT, RULES, load_cases

SEEDS = [0, 1, 2, 3, 4]
SETTINGS = [  # (label, step size, goal bias, max iterations)
    ("step 0.20", 0.20, 0.15, 5000),
    ("step 0.35 (final)", 0.35, 0.15, 5000),
    ("step 0.60", 0.60, 0.15, 5000),
    ("bias 0.00", 0.35, 0.00, 5000),
    ("bias 0.40", 0.35, 0.40, 5000),
    ("bias 0.80", 0.35, 0.80, 5000),
]


def main():
    tmp, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    cases = load_cases()
    rules = Graph().parse(RULES, format="turtle")
    theta = planner.read_theta(RULES)
    map_path = os.path.join(OUTPUT, MAP_NAME)

    rows = []
    for label, step, bias, max_it in SETTINGS:
        planner.STEP_SIZE, planner.GOAL_BIAS, planner.MAX_ITERATIONS = step, bias, max_it
        for seed in SEEDS:
            for case in cases:
                rng = random.Random(f"{seed}:{case.id}")   # same seeding as run.py
                record = os.path.join(tmp, f"{case.id}.ttl")
                with redirect_stdout(io.StringIO()):
                    s = planner.plan_case(case, rng, map_path, record, rules, theta)
                rows.append({"setting": label, "step": step, "bias": bias, "seed": seed,
                             "case": case.id, "found": int(s["found"]),
                             "iterations": s.get("iterations", 0),
                             "candidates": s.get("candidates", 0),
                             "accepted": s.get("accepted", 0),
                             "path_edges": s.get("path_edges", 0),
                             "path_length": round(s.get("path_length", 0.0), 3),
                             "time": round(s.get("time", 0.0), 2)})
        done = [r for r in rows if r["setting"] == label]
        print(f"{label:18s} found {sum(r['found'] for r in done)}/{len(done)}", flush=True)

    # extra: does a bigger iteration budget fix the narrow-passage failure (seed 4, tc_07)?
    planner.STEP_SIZE, planner.GOAL_BIAS = 0.35, 0.15
    extra = []
    for max_it in (5000, 20000):
        planner.MAX_ITERATIONS = max_it
        case = [c for c in cases if c.id == "tc_07"][0]
        with redirect_stdout(io.StringIO()):
            s = planner.plan_case(case, random.Random("4:tc_07"), map_path,
                                  os.path.join(tmp, "x.ttl"), rules, theta)
        extra.append(f"seed 4 tc_07, max iterations {max_it}: found={s['found']} "
                     f"iterations={s['iterations']} candidates={s['candidates']}")

    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [f"{len(SEEDS)} seeds x {len(cases)} cases per setting (planning only, no Habitat)",
             "", f"{'setting':18s} {'found':>7s} {'candidates':>10s} {'accept %':>8s} "
                 f"{'path m':>7s} {'path edges':>10s} {'time s':>7s}   (means over found runs)"]
    for label, *_ in SETTINGS:
        r = [x for x in rows if x["setting"] == label]
        ok = [x for x in r if x["found"]]
        mean = lambda k, xs: sum(x[k] for x in xs) / max(len(xs), 1)
        acc = 100 * sum(x["accepted"] for x in r) / max(sum(x["candidates"] for x in r), 1)
        lines.append(f"{label:18s} {len(ok):3d}/{len(r):3d} {mean('candidates', ok):10.0f} "
                     f"{acc:8.1f} {mean('path_length', ok):7.2f} {mean('path_edges', ok):10.1f} "
                     f"{mean('time', ok):7.2f}")
    lines += ["", "failed runs (setting, seed, case):"]
    lines += [f"  {x['setting']}, seed {x['seed']}, {x['case']}" for x in rows if not x["found"]]
    lines += ["", *extra]
    text = "\n".join(lines)
    open(os.path.join(out, "summary.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
