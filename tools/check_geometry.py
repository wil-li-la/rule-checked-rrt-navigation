"""Second opinion on the zone and personal-space facts (the course verifier skips them).

For every edge in every record, recompute which restricted zones and personal
spaces it enters with a DIFFERENT method than planner/geometry.py (dense point sampling
instead of exact geometry), and compare with what the record claims.
Obstacle clearance is measured again too, every 0.5 mm instead of every 10 mm.
Also check that no RRTTreeEdge enters a forbidden zone or a personal space,
and that containsGoal matches the goal node.

Run:  python tools/check_geometry.py   (after planner/run.py)
"""
import math
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "planner"))

import numpy as np
from rdflib import RDF, Graph, Namespace

import rrt
from course import MAP_NAME, OUTPUT, RECORD_NAME, RULES, load_cases, load_map

HW2 = Namespace("http://taica.course/hw2/ontology#")
SAMPLES = 2000   # points per edge
FINE_STEP = 0.0005   # metres between clearance samples


def name(node):
    return str(node).rsplit("#", 1)[-1]


def inside_polygon(xs, zs, polygon):
    """Vectorised even-odd test for many points (border hits are rare with sampling)."""
    inside = np.zeros(len(xs), dtype=bool)
    n = len(polygon)
    for i in range(n):
        x1, z1 = polygon[i]
        x2, z2 = polygon[(i + 1) % n]
        crosses = (z1 > zs) != (z2 > zs)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = x1 + (zs - z1) * (x2 - x1) / (z2 - z1)
        inside ^= crosses & (xs < x_cross)
    return inside


def inside_egg(xs, zs, person):
    phi = math.radians(person.phi)
    dx = xs - person.position[0]
    dz = zs - person.position[1]
    alpha = dx * math.cos(phi) + dz * math.sin(phi)
    beta = -dx * math.sin(phi) + dz * math.cos(phi)
    rho = np.where(alpha >= 0, person.f, person.b)
    return (alpha / rho) ** 2 + (beta / person.s) ** 2 <= 1.0


def point(graph, node):
    return float(graph.value(node, HW2.worldX)), float(graph.value(node, HW2.worldZ))


def main():
    cases = load_cases()
    t = np.linspace(0.0, 1.0, SAMPLES)
    all_ok = True
    theta = rrt.read_theta(RULES)
    scan = load_map(os.path.join(OUTPUT, MAP_NAME))
    accepted, too_close = 0, []     # (clearance, case, edge, on the path?)
    print(f"{'case':7s} {'edges':>6s} {'zone diff':>9s} {'person diff':>11s} "
          f"{'bad tree edges':>14s} {'containsGoal':>12s}")
    for case in cases:
        path = os.path.join(OUTPUT, case.id, RECORD_NAME)
        if not os.path.exists(path):
            print(f"{case.id:7s} no record")
            all_ok = False
            continue
        g = Graph().parse(path, format="turtle")
        run = g.value(predicate=RDF.type, object=HW2.PlanningRun)
        goal_node = g.value(run, HW2.hasGoalNode)
        if goal_node is None:
            print(f"{case.id:7s} no goal node in the record (planner found no goal)")
            all_ok = False
            continue
        goal = point(g, goal_node)

        goal_zone = {}
        contains_ok = True
        for zone in case.restricted_zones:
            truth = bool(inside_polygon(np.array([goal[0]]), np.array([goal[1]]), zone.polygon)[0])
            goal_zone[zone.id] = truth
            claimed = g.value(HW2[zone.id], HW2.containsGoal)
            if claimed is None or bool(claimed.toPython()) != truth:
                contains_ok = False

        zone_diff = person_diff = bad_tree = 0
        edges = list(g.subjects(RDF.type, HW2.Edge))
        tree = set(g.subjects(RDF.type, HW2.RRTTreeEdge))
        path_edges = set(g.subjects(RDF.type, HW2.PathEdge))
        _occupied, _goal_mask, clearance = rrt.build_grids(*scan, case.goal_object)
        for edge in edges:
            a = point(g, g.value(edge, HW2.hasStartNode))
            b = point(g, g.value(edge, HW2.hasEndNode))
            xs = a[0] + t * (b[0] - a[0])
            zs = a[1] + t * (b[1] - a[1])
            zones = {z.id for z in case.restricted_zones if inside_polygon(xs, zs, z.polygon).any()}
            people = {p.id for p in case.people if inside_egg(xs, zs, p).any()}
            claimed_zones = {name(o) for o in g.objects(edge, HW2.entersRestrictedZone)}
            claimed_people = {name(o) for o in g.objects(edge, HW2.entersPersonalSpace)}
            if zones != claimed_zones:
                zone_diff += 1
            if people != claimed_people:
                person_diff += 1
            if edge in tree:
                if people or any(not goal_zone[z] for z in zones):
                    bad_tree += 1
                accepted += 1
                n = max(1, int(math.dist(a, b) / FINE_STEP))
                finest = min(rrt.clearance_at(clearance, a[0] + k / n * (b[0] - a[0]),
                                              a[1] + k / n * (b[1] - a[1])) for k in range(n + 1))
                if finest < theta:
                    too_close.append((finest, case.id, name(edge), edge in path_edges))

        ok = zone_diff == 0 and person_diff == 0 and bad_tree == 0 and contains_ok
        all_ok = all_ok and ok
        print(f"{case.id:7s} {len(edges):6d} {zone_diff:9d} {person_diff:11d} "
              f"{bad_tree:14d} {'OK' if contains_ok else 'WRONG':>12s}")
    print("\nall consistent" if all_ok else "\nsome differences -- look closer "
          "(a diff can also be a graze shorter than the sampling step)")
    print(f"\n{len(too_close)} of {accepted} accepted edges come closer than {theta} m when "
          "measured every 0.5 mm:")
    for finest, case_id, edge, on_path in sorted(too_close):
        print(f"  {case_id} {edge}: {finest:.3f} m{'  (on the final path)' if on_path else ''}")


if __name__ == "__main__":
    main()
