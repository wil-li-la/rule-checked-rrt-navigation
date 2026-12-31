"""Does our 2D map agree with Habitat's navmesh? (analysis only, the planner never uses Habitat)

For every pixel the planner treats as free (clearance >= theta, reachable from a
test-case start), ask the navmesh whether the robot can stand there.
  "false free" = map says free, navmesh says NOT navigable  -> collision risk
We also rebuild the map in memory with other Task 1 height cuts to see whether a
map fix would remove the false-free pixels.

Needs Habitat-Sim and the Replica scene, both set up as in the course repository.

Run:  python tools/map_vs_navmesh.py   (after planner/run.py)
Saves figures/map_vs_navmesh.png
"""
import os
import sys
from collections import Counter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "planner"))

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label

import rrt as planner
from course import (COURSE, MAP_NAME, OUTPUT, PROJECTION, RULES, SEMANTIC_COLORS, load_cases,
                    load_map, load_scan, semantic_color, world_to_pixel)

sys.path.insert(0, os.path.join(COURSE, "part2_verification"))
import magnum as mn
import navigator                 # course file: starts Habitat with the robot in it

NAVMESH_FLOOR_Y = -1.375     # navmesh height at most test-case starts


def filtered_map(low_cut, high_cut=-0.10, min_neighbors=3):
    """Same steps as map_filter.py, with a different low cut (in memory only)."""
    coords, colors = load_scan()
    keep = np.ones(len(coords), dtype=bool)
    for name in ["floor", "ceiling"]:
        keep &= ~np.all(colors == semantic_color(name), axis=1)
    keep &= ~np.all(colors == (0, 0, 0), axis=1)
    coords, colors = coords[keep], colors[keep]
    y = coords[:, 1]
    low_ok = np.zeros(len(coords), dtype=bool)
    for name in ["rug", "mat"]:
        low_ok |= np.all(colors == semantic_color(name), axis=1) & (y < high_cut)
    keep = ((y > low_cut) & (y < high_cut)) | low_ok
    coords, colors = coords[keep], colors[keep]
    px, pz = world_to_pixel(coords[:, 0], coords[:, 2])
    count = np.zeros((PROJECTION.size, PROJECTION.size), dtype=int)
    np.add.at(count, (pz, px), 1)
    padded = np.pad(count, 1)
    neigh = sum(padded[1 + dz:1 + dz + PROJECTION.size, 1 + dx:1 + dx + PROJECTION.size]
                for dz in (-1, 0, 1) for dx in (-1, 0, 1))
    keep = neigh[pz, px] - 1 >= min_neighbors
    return px[keep], pz[keep], colors[keep]


def free_pixels(x_img, z_img, colors, starts, theta):
    _occ, _goal, clearance = planner.build_grids(x_img, z_img, colors, "rug")
    reach = np.zeros(clearance.shape, dtype=bool)
    for s in starts:
        reach |= planner.flood_fill(clearance >= theta, s)
    return reach & (clearance >= theta), clearance


def main():
    starts = [case.start_world for case in load_cases()]
    theta = planner.read_theta(RULES)

    sim, _ = navigator._spawn(*starts[0], want_sensors=False)
    pf = sim.pathfinder
    size = PROJECTION.size
    X, Z = planner.all_cell_centers()
    navigable = np.zeros((size, size), dtype=bool)
    nav_dist = np.zeros((size, size))
    for pz in range(size):
        for px in range(size):
            p = mn.Vector3(float(X[pz, px]), NAVMESH_FLOOR_Y, float(Z[pz, px]))
            if pf.is_navigable(p, 0.3):
                navigable[pz, px] = True
                nav_dist[pz, px] = pf.distance_to_closest_obstacle(p, 1.0)
    sim.close()

    print(f"theta = {theta} m; navmesh agent radius 0.1 m\n")
    print(f"{'map variant':28s} {'free px':>8s} {'false free':>10s} {'%':>6s} {'clusters':>8s} "
          f"{'biggest':>7s}")
    variants = [("current map.npz", None), ("low cut -1.45", -1.45),
                ("low cut -1.50", -1.50), ("low cut -1.55", -1.55)]
    results = {}
    for name, low in variants:
        if low is None:
            x_img, z_img, colors = load_map(os.path.join(OUTPUT, MAP_NAME))
        else:
            x_img, z_img, colors = filtered_map(low)
        free, clearance = free_pixels(x_img, z_img, colors, starts, theta)
        false_free = free & ~navigable
        labels, n = label(false_free, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())[1:] if n else np.array([0])
        results[name] = (free, false_free, clearance, labels, n)
        print(f"{name:28s} {free.sum():8d} {false_free.sum():10d} "
              f"{100 * false_free.sum() / max(free.sum(), 1):6.2f} {n:8d} {sizes.max():7d}")

    # where are the false-free pixels of the current map, and how far from free space?
    free, false_free, clearance, labels, n = results["current map.npz"]
    print("\ncurrent map: false-free clusters (centre, pixels, map clearance there)")
    coords, scan_colors = load_scan()
    inv = {tuple(v): k for k, v in SEMANTIC_COLORS.items()}
    for k in np.argsort(-np.bincount(labels.ravel())[1:])[:8] + 1:
        zz, xx = np.nonzero(labels == k)
        cx, cz = float(X[zz, xx].mean()), float(Z[zz, xx].mean())
        near = np.hypot(coords[:, 0] - cx, coords[:, 2] - cz) < 0.3
        low = near & (coords[:, 1] <= -1.40) & (coords[:, 1] > -1.62)
        what = Counter(inv.get(tuple(c.astype(int)), "?") for c in scan_colors[low]).most_common(3)
        print(f"  ({cx:5.2f}, {cz:5.2f})  {len(xx):4d} px  clearance {clearance[zz, xx].min():.2f}-"
              f"{clearance[zz, xx].max():.2f} m  low points (-1.62<y<=-1.40) within 0.3 m: {what}")

    # false-free by map clearance: does a bigger goal clearance avoid them?
    print("\nfalse-free share by map clearance (current map):")
    for lo, hi in [(0.25, 0.30), (0.30, 0.35), (0.35, 0.40), (0.40, 0.50), (0.50, 9)]:
        band = free & (clearance >= lo) & (clearance < hi)
        bad = band & ~navigable
        print(f"  {lo:.2f}-{hi:.2f} m: {bad.sum():5d} of {band.sum():6d} free px "
              f"({100 * bad.sum() / max(band.sum(), 1):.2f}%)")

    # picture: grey = map obstacle, green = free & navigable, red = false free
    x_img, z_img, colors = load_map(os.path.join(OUTPUT, MAP_NAME))
    image = np.full((size, size, 3), 255, dtype=np.uint8)
    image[navigable & ~free] = (235, 235, 235)
    image[free & navigable] = (190, 235, 190)
    image[z_img, x_img] = (90, 90, 90)
    image[false_free] = (0, 0, 230)
    image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for i, s in enumerate(starts):
        px, pz = world_to_pixel(*s)
        cv2.circle(image, (px * 2, pz * 2), 6, (0, 0, 0), 2)
        cv2.putText(image, f"{i + 1:02d}", (px * 2 + 8, pz * 2 + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1)
    cv2.putText(image, "green: map free & navmesh ok   red: map free but navmesh NOT navigable",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.putText(image, "light grey: navmesh ok but map says too close (conservative)",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.imwrite(os.path.join(ROOT, "figures", "map_vs_navmesh.png"), image)
    print("\nsaved figures/map_vs_navmesh.png")


if __name__ == "__main__":
    main()
