"""Draw the README figures from the planner's own output.

Run:  python tools/make_figures.py   (after planner/run.py)
Saves figures/{route,goal_steps,edge_checks,rounds}.png
"""
import math
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "planner"), os.path.join(ROOT, "tools")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, Polygon
from rdflib import RDF, Graph, Namespace
from scipy.ndimage import binary_dilation, distance_transform_edt, label

import benchmark
import rrt as planner
from course import (MAP_NAME, OUTPUT, PROJECTION, RECORD_NAME, RULES, load_cases, load_map,
                    semantic_color)

OUT = os.path.join(ROOT, "figures")
MAP_PATH = os.path.join(OUTPUT, MAP_NAME)
HW2 = Namespace("http://taica.course/hw2/ontology#")
RED = "#e00000"
RES = PROJECTION.resolution
X0, Z0 = PROJECTION.origin
N = PROJECTION.size
EXTENT = [X0, X0 + N * RES, Z0 + N * RES, Z0]   # z grows downward, like the route images
NOTE = dict(color=RED, fontsize=13, fontweight="bold")
BOX = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)

CASES = {c.id: c for c in load_cases()}
X_IMG, Z_IMG, COLORS = load_map(MAP_PATH)
THETA = planner.read_theta(RULES)


def rgba(mask, color, alpha):
    img = np.zeros((N, N, 4))
    img[mask] = list(matplotlib.colors.to_rgb(color)) + [alpha]
    return img


def map_points():
    """The Task 1 map as an RGB image (white background)."""
    img = np.ones((N, N, 3))
    ok = (X_IMG >= 0) & (X_IMG < N) & (Z_IMG >= 0) & (Z_IMG < N)
    img[Z_IMG[ok], X_IMG[ok]] = COLORS[ok] / 255.0
    return img


def base(ax, case, occupied=None, faded=True):
    img = map_points()
    if faded:
        img = 1 - 0.35 * (1 - img)
    ax.imshow(img, extent=EXTENT, interpolation="nearest")
    if occupied is not None:
        ax.imshow(rgba(occupied, "#555555", 0.55), extent=EXTENT, interpolation="nearest")
    for zone in case.restricted_zones:
        ax.add_patch(Polygon(zone.polygon, closed=True, facecolor="#f4a6a6", alpha=0.35,
                             edgecolor="#d77", lw=1))
    for p in case.people:
        ax.add_patch(Polygon(egg_outline(p), closed=True, facecolor="#b48ad6", alpha=0.35,
                             edgecolor="#8a5cb8", lw=1))
    ax.set_xticks([])
    ax.set_yticks([])


def egg_outline(p, n=200):
    phi = math.radians(p.phi)
    pts = []
    for t in np.linspace(0, 2 * math.pi, n):
        a = math.cos(t) * (p.f if math.cos(t) >= 0 else p.b)
        b = math.sin(t) * p.s
        pts.append((p.position[0] + a * math.cos(phi) - b * math.sin(phi),
                    p.position[1] + a * math.sin(phi) + b * math.cos(phi)))
    return pts


def zoom(ax, cx, cz, half):
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cz + half, cz - half)


def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=RED,
                                 lw=2, **kw))


# ---------------------------------------------------------------------------
def goal_steps(case_id="tc_05"):
    case = CASES[case_id]
    name = case.goal_object
    occupied, goal_mask, clearance = planner.build_grids(X_IMG, Z_IMG, COLORS, name)
    usable = planner.usable_goal_cells(case, clearance, THETA)

    labels, n = label(binary_dilation(goal_mask, iterations=2))
    is_goal = np.all(COLORS == semantic_color(name), axis=1)
    gx, gz = X_IMG[is_goal], Z_IMG[is_goal]
    pl = labels[gz, gx]
    k = max(range(1, n + 1), key=lambda j: (pl == j).sum())
    px, pz = gx[pl == k], gz[pl == k]
    cx, cz = planner.pixel_center(px, pz)
    centroid = (float(cx.mean()), float(cz.mean()))
    cluster = np.zeros((N, N), bool)
    cluster[pz, px] = True

    filled = planner.class_footprint(name)
    pieces, _ = label(filled)
    touching = np.unique(pieces[binary_dilation(cluster, iterations=2) & filled])
    outline = np.isin(pieces, touching[touching > 0]) | cluster
    dist = distance_transform_edt(~outline) * RES
    window = usable & (dist >= THETA) & (dist <= planner.MAX_GOAL_FROM_OBJECT)
    need = next(c for c in planner.GOAL_CLEARANCE_STEPS if (window & (clearance >= c)).any())
    ok = window & (clearance >= need)
    X, Z = planner.all_cell_centers()
    d = np.hypot(X - centroid[0], Z - centroid[1])
    d[~ok] = np.inf
    bz, bx = np.unravel_index(np.argmin(d), d.shape)
    goal = planner.pixel_center(bx, bz)

    fig, axes = plt.subplots(1, 4, figsize=(17, 5.6))   # one row, fits the page width
    axes = axes.ravel()
    half = 1.3
    titles = ["1. biggest cluster of '%s' points" % name, "2. fill it: outline = filled footprint",
              "3. allowed cells: θ to 0.6 m from it,\nclearance ≥ %.2f m, reachable" % need,
              "4. goal = allowed cell nearest\nto the centroid"]
    for i, ax in enumerate(axes):
        base(ax, case)
        zoom(ax, centroid[0], centroid[1], half)
        ax.set_title(titles[i], fontsize=14)
    # 1: band-only shell
    axes[0].imshow(rgba(cluster, RED, 0.9), extent=EXTENT, interpolation="nearest")
    oz, ox = np.nonzero(outline)
    oc = (float(X0 + (ox.mean() + 0.5) * RES), float(Z0 + (oz.mean() + 0.5) * RES))
    axes[0].add_patch(Ellipse(oc, 1.0, 0.9, edgecolor=RED, facecolor="none", lw=2.5))
    notes = ["hollow: the inside looks free,\nrounds 2 and 4 parked the goal here",
             "gaps closed, also an obstacle\nin the planning map",
             "dark green: allowed\nlight green: too tight",
             "goal (red dot): where the robot parks"]
    for ax, note in zip(axes, notes):   # notes under the panels, so the map stays clear
        ax.set_xlabel(note, color=RED, fontsize=14, fontweight="bold", labelpad=6)
    # 2: filled
    axes[1].imshow(rgba(outline, RED, 0.55), extent=EXTENT, interpolation="nearest")
    axes[1].imshow(rgba(occupied & ~outline, "#555555", 0.5), extent=EXTENT, interpolation="nearest")
    # 3: window
    axes[2].imshow(rgba(outline, RED, 0.35), extent=EXTENT, interpolation="nearest")
    axes[2].imshow(rgba(occupied & ~outline, "#555555", 0.5), extent=EXTENT, interpolation="nearest")
    axes[2].imshow(rgba(window & ~ok, "#9fd49f", 0.6), extent=EXTENT, interpolation="nearest")
    axes[2].imshow(rgba(ok, "#1f9e3a", 0.85), extent=EXTENT, interpolation="nearest")
    # 4: goal
    axes[3].imshow(rgba(outline, RED, 0.35), extent=EXTENT, interpolation="nearest")
    axes[3].imshow(rgba(occupied & ~outline, "#555555", 0.5), extent=EXTENT, interpolation="nearest")
    axes[3].imshow(rgba(ok, "#1f9e3a", 0.4), extent=EXTENT, interpolation="nearest")
    axes[3].plot(*centroid, "kx", ms=11, mew=2.5)
    axes[3].plot(*goal, "o", color=RED, ms=11, mec="white", mew=1.5)
    arrow(axes[3], centroid, goal, shrinkA=6, shrinkB=8)
    axes[3].text(centroid[0] + 0.08, centroid[1] - 0.12, "centroid", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "goal_steps.png"), dpi=130)
    plt.close(fig)
    print(f"goal_steps: {case_id} goal ({goal[0]:.2f}, {goal[1]:.2f}), clearance step {need}")


# ---------------------------------------------------------------------------
def read_record(case):
    """Every candidate edge of output/<case>/record.ttl, the goal, and which zones hold it."""
    g = Graph().parse(os.path.join(OUTPUT, case.id, RECORD_NAME))

    def pt(n):
        return float(g.value(n, HW2.worldX)), float(g.value(n, HW2.worldZ))

    tree = set(g.subjects(RDF.type, HW2.RRTTreeEdge))
    path = set(g.subjects(RDF.type, HW2.PathEdge))
    goal_zone = {z.id: bool(g.value(HW2[z.id], HW2.containsGoal).toPython()) for z in case.restricted_zones}
    edges = []
    for e in g.subjects(RDF.type, HW2.Edge):
        a, b = pt(g.value(e, HW2.hasStartNode)), pt(g.value(e, HW2.hasEndNode))
        c = float(g.value(e, HW2.obstacleClearance))
        zones = [str(o).rsplit("#", 1)[1] for o in g.objects(e, HW2.entersRestrictedZone)]
        people = [str(o).rsplit("#", 1)[1] for o in g.objects(e, HW2.entersPersonalSpace)]
        edges.append(dict(a=a, b=b, c=c, zones=zones, people=people, tree=e in tree, path=e in path))

    run = g.value(predicate=RDF.type, object=HW2.PlanningRun)
    return edges, pt(g.value(run, HW2.hasGoalNode)), goal_zone


# ---------------------------------------------------------------------------
def edge_checks(case_id="tc_01"):
    case = CASES[case_id]
    occupied, _gm, clearance = planner.build_grids(X_IMG, Z_IMG, COLORS, case.goal_object)
    edges, goal, goal_zone = read_record(case)
    start = case.start_world
    fig, ax = plt.subplots(figsize=(7.5, 7.8))
    base(ax, case, occupied)
    band = (clearance < THETA) & ~occupied
    ax.imshow(rgba(band, "#f7c948", 0.45), extent=EXTENT, interpolation="nearest")
    for e in edges:
        if not e["tree"]:
            ax.plot([e["a"][0], e["b"][0]], [e["a"][1], e["b"][1]], color="#aaaaaa", lw=0.8)
    for e in edges:
        if e["tree"]:
            ax.plot([e["a"][0], e["b"][0]], [e["a"][1], e["b"][1]], color="black", lw=0.9)
    for e in edges:
        if e["path"]:
            ax.plot([e["a"][0], e["b"][0]], [e["a"][1], e["b"][1]], color=RED, lw=2.6)
    ax.plot(*start, "o", color="#00c8d7", ms=11, mec="black")
    ax.plot(*goal, "o", color=RED, ms=11, mec="black")

    def mid(e):
        return ((e["a"][0] + e["b"][0]) / 2, (e["a"][1] + e["b"][1]) / 2)

    # one example of each rejection, inside a window around the first person,
    # spread apart so the notes do not overlap
    person = case.people[0]
    wc, half = person.position, 1.7
    def inside(e):
        m = mid(e)
        return abs(m[0] - wc[0]) < half - 0.3 and abs(m[1] - wc[1]) < half - 0.3
    rej = [e for e in edges if not e["tree"] and inside(e)]
    f1 = [e for e in rej if e["c"] < THETA and not e["zones"] and not e["people"]]
    f2 = [e for e in rej if not e["people"] and any(not goal_zone[z] for z in e["zones"])]
    f3 = [e for e in rej if e["people"]]
    picks = []
    for lst, text in ((f3, "F3: enters {p}'s personal space"),
                      (f2, "F2: enters {z} (no goal in it)"),
                      (f1, "F1: clearance {c:.2f} m < 0.25 m")):
        if not lst:
            continue
        if picks:
            e = max(lst, key=lambda e: min(math.dist(mid(e), mid(q)) for q, _ in picks))
        else:
            e = min(lst, key=lambda e: math.dist(mid(e), wc))
        picks.append((e, text.format(c=e["c"], z=",".join(e["zones"]), p=",".join(e["people"]))))
    for e, text in picks:
        ax.plot([e["a"][0], e["b"][0]], [e["a"][1], e["b"][1]], color=RED, lw=2.4, ls=(0, (3, 2)))
        m = mid(e)
        ax.add_patch(Ellipse(m, 0.42, 0.42, edgecolor=RED, facecolor="none", lw=2.5))
        right = m[0] < wc[0] + 0.2
        tx = m[0] + (0.35 if right else -0.35)
        tz = m[1] + (-0.45 if m[1] < wc[1] else 0.45)
        tx = m[0] + (0.55 if right else -0.55)
        tz = m[1] + (-0.6 if m[1] < wc[1] else 0.6)
        ax.text(tx, tz, text, **NOTE, bbox=BOX, ha="left" if right else "right", va="center")
        arrow(ax, (tx, tz), m, shrinkB=16)
    ax.set_xlim(wc[0] - half, wc[0] + half)
    ax.set_ylim(wc[1] + half, wc[1] - half)
    ax.set_title(f"{case_id}: red = path, black = tree edges, grey = rejected candidates,\n"
                 "yellow = closer than θ = 0.25 m to an obstacle (dark grey)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "edge_checks.png"), dpi=120)
    plt.close(fig)
    print("edge_checks:", [t.replace("\n", " ") for _, t in picks])


# ---------------------------------------------------------------------------
def rounds():
    passed = [8, 6, 9, 8, 7, 9, 10]
    change = ["nearest pixel\nto goal points", "biggest\ncluster", "only allowed\ncells", "goal clearance\n≥ 0.40 m",
              "fill furniture,\nskip tiny clusters", "same outline,\nclearance steps", "don't fill\ntiny pieces"]
    broke = ["tc_01 stray label\ntc_06 no path", "goal behind a zone\nor in the fridge", "tc_04 corner",
             "tc_01 stray cluster\ntc_05 in fridge", "no goal:\ntc_01, 02, 07", "tc_07 exit\nclosed", ""]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    r = np.arange(1, 8)
    ax.plot(r, passed, color="#2a78d6", lw=2, marker="o", ms=9, zorder=3)
    for x, y in zip(r, passed):
        ax.text(x, y + 0.35, f"{y}/10", ha="center", fontsize=12, fontweight="bold")
        ax.text(x, 3.85, change[x - 1], ha="center", va="top", fontsize=9.5, color="#333")
        ax.text(x, 2.55, broke[x - 1] or "all pass", ha="center", va="top", fontsize=9.5,
                color=RED if broke[x - 1] else "#2a7a2a", fontweight="bold" if not broke[x - 1] else None)
    ax.plot([7], [10], "o", color="#2a7a2a", ms=11, zorder=4)
    ax.set_ylim(0.6, 11)
    ax.set_xlim(0.4, 7.6)
    ax.set_xticks(r)
    ax.set_xticklabels([f"round {i}" for i in r])
    ax.set_yticks([6, 8, 10])
    ax.set_ylabel("cases passing all 4 checks (seed 0)")
    ax.axhline(4.05, color="#ccc", lw=0.8)
    ax.text(0.45, 4.15, "what I changed in this round:", fontsize=8.5, color="#333")
    ax.axhline(2.75, color="#ccc", lw=0.8)
    ax.text(0.45, 2.85, "what still failed:", fontsize=8.5, color=RED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e4e3df")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "rounds.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def route(case_id="tc_01"):
    """The recorded RRT search of one case, with the A* reference path on top."""
    case = CASES[case_id]
    edges, goal, goal_zone = read_record(case)
    reference, _seconds, _illegal = benchmark.reference(case, MAP_PATH, THETA)
    fig, ax = plt.subplots(figsize=(7.4, 9.2))
    base(ax, case)
    for kind, color, width in (("rejected", "#9a9a9a", 0.7), ("tree", "#222222", 1.0),
                               ("path", RED, 3.0)):
        chosen = [e for e in edges if (e["path"] if kind == "path" else
                                       e["tree"] and not e["path"] if kind == "tree" else not e["tree"])]
        for n, e in enumerate(chosen):
            ax.plot([e["a"][0], e["b"][0]], [e["a"][1], e["b"][1]], color=color, lw=width,
                    solid_capstyle="round",
                    label={"rejected": "rejected by a rule", "tree": "accepted, not used",
                           "path": "RRT path"}[kind] if n == 0 else None)
    ax.plot([p[0] for p in reference], [p[1] for p in reference], color="#1f6fd6", lw=2.4,
            ls=(0, (4, 2)), label="A* reference")
    ax.plot(*case.start_world, "o", color="#00a7b5", ms=13, mec="white", mew=1.5, ls="none", label="start")
    ax.plot(*goal, "*", color=RED, ms=20, mec="white", mew=1.2, ls="none", label=f"goal: {case.goal_object}")
    for zone in case.restricted_zones:
        cx, cz = np.mean(zone.polygon, axis=0)
        inside = goal_zone[zone.id]
        if inside:
            ax.add_patch(Polygon(zone.polygon, closed=True, facecolor="#bfe3bf", edgecolor="#4c9a4c"))
        ax.text(cx, cz, zone.id.replace("zone_", "") + (" zone: holds the goal" if inside
                                                        else " zone: keep out"),
                ha="center", va="center", fontsize=10, color="#1d5e1d" if inside else "#8c2f2f",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1), zorder=6)
    for p in case.people:
        ax.text(p.position[0], p.position[1], "personal space", ha="center", va="center", fontsize=10,
                color="#5b3489", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1), zorder=6)
    ax.set_xlim(-3.6, 6.6)
    ax.set_ylim(9.9, -3.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=11, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "route.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    route()
    rounds()
    goal_steps()
    edge_checks()
    print("saved to figures/")
