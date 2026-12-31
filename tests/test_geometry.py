"""Check planner/geometry.py against brute force on random shapes and segments.

Run:  python tests/test_geometry.py     (does not need the course files)

The exact tests must agree with checking 4,000 points along each segment. The only
allowed disagreement is a graze: the segment enters so briefly that all 4,000 points
miss it. A graze is confirmed by moving the shape's border by 1 mm.
"""
import math
import os
import random
import sys
from collections import namedtuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "planner"))

from geometry import edge_enters_egg, edge_enters_polygon, point_in_egg, point_in_polygon

Person = namedtuple("Person", "position phi f b s")
SAMPLES = 4000


def along(a, b):
    for k in range(SAMPLES + 1):
        t = k / SAMPLES
        yield a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])


def random_edge(rng):
    a = (rng.uniform(-1.8, 1.8), rng.uniform(-1.8, 1.8))
    angle, size = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 1.5)
    return a, (a[0] + size * math.cos(angle), a[1] + size * math.sin(angle))


def test_personal_space(rng):
    hits = 0
    for _ in range(400):
        person = Person((rng.uniform(-1, 1), rng.uniform(-1, 1)), rng.uniform(0, 360),
                        rng.uniform(0.6, 1.5), rng.uniform(0.3, 0.8), rng.uniform(0.3, 0.8))
        a, b = random_edge(rng)
        exact = edge_enters_egg(a, b, person)
        sampled = any(point_in_egg(p, person) for p in along(a, b))
        if exact and not sampled:
            bigger = person._replace(f=person.f + 0.001, b=person.b + 0.001, s=person.s + 0.001)
            sampled = any(point_in_egg(p, bigger) for p in along(a, b))
        assert exact == sampled, (person, a, b, exact)
        hits += exact
    return hits


def test_zone(rng):
    hits = 0
    for _ in range(400):
        # star-shaped polygon around (cx, cz): convex or not, never self-crossing
        cx, cz = rng.uniform(-1, 1), rng.uniform(-1, 1)
        angles = sorted(rng.uniform(0, 2 * math.pi) for _ in range(rng.randint(3, 8)))
        radii = [rng.uniform(0.4, 1.8) for _ in angles]
        zone = [(cx + r * math.cos(t), cz + r * math.sin(t)) for r, t in zip(radii, angles)]
        a, b = random_edge(rng)
        exact = edge_enters_polygon(a, b, zone)
        sampled = any(point_in_polygon(p, zone) for p in along(a, b))
        if exact and not sampled:
            sampled = min(distance_to_side(p, zone) for p in along(a, b)) < 0.001
        assert exact == sampled, (zone, a, b, exact)
        hits += exact
    return hits


def distance_to_side(p, zone):
    best = math.inf
    for (x1, z1), (x2, z2) in zip(zone, zone[1:] + zone[:1]):
        dx, dz = x2 - x1, z2 - z1
        t = max(0, min(1, ((p[0] - x1) * dx + (p[1] - z1) * dz) / (dx * dx + dz * dz)))
        best = min(best, math.dist(p, (x1 + t * dx, z1 + t * dz)))
    return best


if __name__ == "__main__":
    for test in (test_personal_space, test_zone):
        print(f"PASS  {test.__name__}: 400 random edges, {test(random.Random(0))} enter the shape")
