"""Goal selection and the RRT planner.

RRT (rapidly-exploring random tree) grows a tree of short straight edges from the
start until one of them reaches the goal. Every candidate edge is measured in Python,
written down as RDF facts, and accepted only if the SHACL shape in ontology/rules.ttl
says it conforms. Rejected edges stay in the record too.

F1, F2 and F3 in the comments are the three rules in ontology/rules.ttl.
"Round 1" to "Round 7" are the versions listed in the README.
"""
import math
import time
from collections import deque

import cv2
import numpy as np
import pyshacl
from rdflib import RDF, XSD, Graph, Literal, Namespace
from scipy.ndimage import (binary_closing, binary_dilation, binary_fill_holes,
                           distance_transform_edt, label)

from course import (PROJECTION, load_map, load_scan, pixel_to_world, semantic_color,
                    world_to_pixel)
from geometry import edge_enters_egg, edge_enters_polygon, point_in_polygon

HW2 = Namespace("http://taica.course/hw2/ontology#")
SH = Namespace("http://www.w3.org/ns/shacl#")

# ---------------------------------------------------------------------------
# Planner settings
# ---------------------------------------------------------------------------
STEP_SIZE = 0.35        # metres, how far one RRT step goes
GOAL_BIAS = 0.15        # chance to sample the goal itself instead of a random point
MAX_ITERATIONS = 20000  # give up after this many samples
# (was 5000: with seed 4, tc_07 needed 5218 iterations to get through the narrow
#  north exit of its start room. Runs that succeed stop early, so a bigger budget
#  only costs time when the search is struggling.)
CONNECT_RADIUS = 1.0    # after adding a node this close to the goal, try to connect to it
CHECK_EVERY = 0.01      # metres between points when I measure clearance along an edge

# These classes lie flat on the floor. They stay in map.npz (so the goal can
# be found), but the robot can drive over them, so they are not obstacles.
FLOOR_COVERINGS = ["rug", "mat"]

# Round 5: the scan only sees the surface of an object, so inside a fridge or
# a cabinet the map is empty and looks like free space (round 4 put the tc_05 goal
# inside the fridge). For furniture that stands on the floor, I take ALL its scan
# points (every height, so the top surface is included), and fill each piece's
# footprint as an obstacle. Things hanging above the robot (wall-cabinet, lamp,
# picture) are not filled, the robot can pass under them.
FILL_CLASSES = ["chair", "sofa", "table", "desk", "cabinet", "base-cabinet",
                "countertop", "refrigerator", "major-appliance", "shower-stall",
                "rack", "stair", "plant-stand", "indoor-plant", "cushion", "basket"]
FILL_CLOSING = 4        # pixels (~12 cm): close small gaps in the shell before filling
# Round 7: pieces with fewer points than this are stray points, not furniture,
# so they are not filled. (Round 6: two 1-pixel "refrigerator" pieces closed the
# tc_07 exit, where Habitat says the robot can pass.) Same number as MIN_CLUSTER_POINTS.
MIN_FILL_POINTS = 20


# ---------------------------------------------------------------------------
# Map helpers
# ---------------------------------------------------------------------------
def read_theta(rules_path):
    """Read the clearance threshold from rules.ttl, so Python and SHACL use the same number."""
    rules = Graph().parse(rules_path, format="turtle")
    for prop in rules.subjects(SH.path, HW2.obstacleClearance):
        value = rules.value(prop, SH.minInclusive)
        if value is not None:
            return float(value)
    raise ValueError(f"no sh:minInclusive for hw2:obstacleClearance in {rules_path}")


_FOOTPRINT_CACHE = []
_CLASS_FOOTPRINT_CACHE = {}


def class_footprint(name):
    """Filled footprint of one class, seen from above.

    Take the class's raw scan points at every height, split them into pieces
    (touching pixels), and for each piece close small gaps and fill the holes.
    """
    if name in _CLASS_FOOTPRINT_CACHE:
        return _CLASS_FOOTPRINT_CACHE[name]
    size = PROJECTION.size
    coords, colors = load_scan()
    px_all, pz_all = world_to_pixel(coords[:, 0], coords[:, 2])
    inside_map = (px_all >= 0) & (px_all < size) & (pz_all >= 0) & (pz_all < size)
    is_class = np.all(colors == semantic_color(name), axis=1) & inside_map
    mask = np.zeros((size, size), dtype=bool)
    mask[pz_all[is_class], px_all[is_class]] = True
    footprint = np.zeros((size, size), dtype=bool)
    structure = np.ones((3, 3), dtype=bool)
    pieces, n = label(binary_dilation(mask, iterations=2))
    point_pieces = pieces[pz_all[is_class], px_all[is_class]]
    for k in range(1, n + 1):
        if int((point_pieces == k).sum()) < MIN_FILL_POINTS:
            continue  # stray points, not a piece of furniture
        piece = mask & (pieces == k)
        closed = binary_closing(np.pad(piece, FILL_CLOSING), structure, iterations=FILL_CLOSING)
        closed = closed[FILL_CLOSING:-FILL_CLOSING, FILL_CLOSING:-FILL_CLOSING]
        footprint = footprint | binary_fill_holes(closed)
    _CLASS_FOOTPRINT_CACHE[name] = footprint
    return footprint


def furniture_footprints():
    """True for every pixel inside a piece of furniture (all FILL_CLASSES), seen from above."""
    if _FOOTPRINT_CACHE:
        return _FOOTPRINT_CACHE[0]
    footprint = np.zeros((PROJECTION.size, PROJECTION.size), dtype=bool)
    for name in FILL_CLASSES:
        footprint = footprint | class_footprint(name)
    _FOOTPRINT_CACHE.append(footprint)
    return footprint


def build_grids(x_img, z_img, colors, goal_object):
    """Make the 500x500 grids the planner needs.

    occupied[z, x]  True if this pixel is an obstacle
    goal_mask[z, x] True if this pixel belongs to the goal object
    clearance[z, x] distance in metres from this pixel to the nearest obstacle
    """
    size = PROJECTION.size
    occupied = np.zeros((size, size), dtype=bool)
    goal_mask = np.zeros((size, size), dtype=bool)

    goal_rgb = semantic_color(goal_object)
    floor_rgbs = [semantic_color(name) for name in FLOOR_COVERINGS]

    for i in range(len(x_img)):
        px = x_img[i]
        pz = z_img[i]
        if px < 0 or px >= size or pz < 0 or pz >= size:
            continue
        rgb = tuple(int(v) for v in colors[i])
        if rgb == goal_rgb:
            goal_mask[pz, px] = True
        if rgb in floor_rgbs:
            continue  # robot drives over rugs and mats
        occupied[pz, px] = True

    # fill the inside of every piece of furniture
    occupied = occupied | furniture_footprints()

    # distance_transform_edt gives, for every non-zero pixel, the distance to the
    # nearest zero pixel. So I pass "free" (not occupied) and get the distance to
    # the nearest obstacle, in pixels. Times resolution -> metres.
    clearance = distance_transform_edt(~occupied) * PROJECTION.resolution
    return occupied, goal_mask, clearance


def pixel_center(px, pz):
    """World (x, z) of the centre of a pixel (pixel_to_world gives the corner)."""
    return pixel_to_world(px + 0.5, pz + 0.5)


def clearance_at(clearance, x, z):
    px, pz = world_to_pixel(x, z)
    size = PROJECTION.size
    if px < 0 or px >= size or pz < 0 or pz >= size:
        return 0.0  # outside the map counts as touching an obstacle
    return float(clearance[pz, px])


def edge_clearance(clearance, a, b):
    """Minimum obstacle clearance along the straight edge a -> b (metres)."""
    length = math.dist(a, b)
    n = max(1, int(math.ceil(length / CHECK_EVERY)))
    smallest = float("inf")
    for k in range(n + 1):
        t = k / n
        x = a[0] + t * (b[0] - a[0])
        z = a[1] + t * (b[1] - a[1])
        c = clearance_at(clearance, x, z)
        if c < smallest:
            smallest = c
    return smallest


def reachable_cells(clearance, start, theta):
    """All pixels the robot could reach from start while keeping clearance >= theta.

    Simple flood fill (BFS) over 8 neighbours. I use it so that I only sample
    points inside the apartment and so the goal is not behind a wall.
    """
    size = PROJECTION.size
    sx, sz = world_to_pixel(start[0], start[1])
    ok = clearance >= theta
    seen = np.zeros((size, size), dtype=bool)
    if not ok[sz, sx]:
        print(f"  warning: start has clearance {clearance[sz, sx]:.2f} m < theta")
        ok[sz, sx] = True
    queue = deque([(sx, sz)])
    seen[sz, sx] = True
    cells = []
    while queue:
        x, z = queue.popleft()
        cells.append((x, z))
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nx = x + dx
                nz = z + dz
                if 0 <= nx < size and 0 <= nz < size and not seen[nz, nx] and ok[nz, nx]:
                    seen[nz, nx] = True
                    queue.append((nx, nz))
    return cells


# ---------------------------------------------------------------------------
# Goal selection
# ---------------------------------------------------------------------------
MAX_GOAL_FROM_OBJECT = 0.6   # metres from the object's outline; the course verifier allows 1.0
# Round 5: clusters smaller than this are stray points, never a goal.
# (Round 4 fell back to a 2-point cluster in tc_01.) Smallest real goal cluster
# seen in round 1-4 logs: cooktop with 66 points.
MIN_CLUSTER_POINTS = 20
# Round 4: the goal pixel itself needs more clearance than theta. tools/map_vs_navmesh.py
# showed the map and Habitat's navmesh disagree in a thin 0.25-0.35 m layer around
# furniture (4.7% of free pixels at 0.25-0.30 m, 0% at >= 0.40 m, not counting one area
# where the scan has no points at all). The goal is always
# next to an object, so it would often sit in that layer (tc_04 goal had 0.27 m).
# Round 6: if no pixel near the object has 0.40 m (narrow kitchen in tc_01),
# lower the requirement step by step for the SAME cluster before trying another one.
GOAL_CLEARANCE_STEPS = [0.40, 0.35, 0.30, 0.25]


def all_cell_centers():
    """World x and z of every pixel centre, as two 500x500 arrays."""
    size = PROJECTION.size
    pz, px = np.mgrid[0:size, 0:size]
    return pixel_center(px, pz)


def polygon_mask(polygon, X, Z):
    """True for every pixel whose centre is inside the polygon (even-odd rule)."""
    inside = np.zeros(X.shape, dtype=bool)
    n = len(polygon)
    for i in range(n):
        x1, z1 = polygon[i]
        x2, z2 = polygon[(i + 1) % n]
        crosses = (z1 > Z) != (z2 > Z)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = x1 + (Z - z1) * (x2 - x1) / (z2 - z1)
        inside ^= crosses & (X < x_cross)
    return inside


def egg_mask(person, X, Z):
    """True for every pixel whose centre is inside the person's personal space."""
    phi = math.radians(person.phi)
    dx = X - person.position[0]
    dz = Z - person.position[1]
    alpha = dx * math.cos(phi) + dz * math.sin(phi)
    beta = -dx * math.sin(phi) + dz * math.cos(phi)
    rho = np.where(alpha >= 0, person.f, person.b)
    return (alpha / rho) ** 2 + (beta / person.s) ** 2 <= 1.0


def flood_fill(ok, start):
    """All pixels connected to start (8 neighbours) through pixels where ok is True."""
    size = PROJECTION.size
    sx, sz = world_to_pixel(start[0], start[1])
    seen = np.zeros((size, size), dtype=bool)
    seen[sz, sx] = True
    queue = deque([(sx, sz)])
    while queue:
        x, z = queue.popleft()
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nx = x + dx
                nz = z + dz
                if 0 <= nx < size and 0 <= nz < size and not seen[nz, nx] and ok[nz, nx]:
                    seen[nz, nx] = True
                    queue.append((nx, nz))
    return seen


def usable_goal_cells(case, clearance, theta):
    """Round 3: pixels that can really be a goal, judged by the same rules as the edges.

    A pixel is usable when
      - clearance >= theta (F1) and it is not in anyone's personal space (F3), and
      - the robot can reach it from the start without entering a personal space
        (F3) or a restricted zone that does not contain it (F2):
          * a pixel outside every zone must be reachable avoiding ALL zones
          * a pixel inside zone Z may be reached through Z (Z would contain the
            goal), but must avoid the other zones
    Round 2 only used clearance, so it picked goals behind a zone (tc_01/06/07).
    """
    X, Z = all_cell_centers()
    free = clearance >= theta
    for person in case.people:
        free = free & ~egg_mask(person, X, Z)

    zone_masks = {}
    any_zone = np.zeros(X.shape, dtype=bool)
    for zone in case.restricted_zones:
        zone_masks[zone.id] = polygon_mask(zone.polygon, X, Z)
        any_zone = any_zone | zone_masks[zone.id]

    # goal outside every zone
    usable = flood_fill(free & ~any_zone, case.start_world) & ~any_zone & free
    # goal inside one zone
    for zone_id, mask in zone_masks.items():
        other_zones = any_zone & ~mask
        reach = flood_fill(free & ~other_zones, case.start_world)
        usable = usable | (reach & mask & free)
    return usable


def choose_goal(case, goal_mask, clearance, theta, x_img, z_img, colors):
    """Round 3: centroid of a goal cluster, moved to the nearest USABLE pixel.

    Round 1 took the free pixel nearest to ANY goal-colour point, so stray points
    pulled it away (tc_01). Round 2 used the centroid of the biggest cluster, but
    snapped it to any pixel with enough clearance: sometimes behind a restricted
    zone (no path), sometimes inside the hollow point-cloud shell of the object
    (tc_05, inside the fridge).

    1. group goal pixels into clusters, biggest first
    2. the object's outline = convex hull of the cluster; the goal must be outside
       it by at least theta, but not further than MAX_GOAL_FROM_OBJECT
    3. among usable pixels (see usable_goal_cells) pick the one nearest the centroid
    4. if the biggest cluster has no such pixel, try the next cluster
    """
    if not goal_mask.any():
        raise ValueError(f"no '{case.goal_object}' points in the map")

    usable = usable_goal_cells(case, clearance, theta)
    X, Z = all_cell_centers()

    # step 1: clusters, with their points
    labels, n_clusters = label(binary_dilation(goal_mask, iterations=2))
    goal_rgb = semantic_color(case.goal_object)
    is_goal = np.all(colors == goal_rgb, axis=1)
    gx = x_img[is_goal]
    gz = z_img[is_goal]
    point_labels = labels[gz, gx]
    clusters = []
    for k in range(1, n_clusters + 1):
        count = int((point_labels == k).sum())
        if count > 0:
            clusters.append((count, k))
    clusters.sort(reverse=True)

    for count, k in clusters:
        if count < MIN_CLUSTER_POINTS:
            print(f"  cluster with {count} points is too small, skipped")
            continue
        px = gx[point_labels == k]
        pz = gz[point_labels == k]
        wx, wz = pixel_center(px, pz)
        centroid = (float(wx.mean()), float(wz.mean()))

        # step 2: the object's outline as a mask.
        # Round 6: if the class is filled as an obstacle (FILL_CLASSES), use
        # the same filled footprint that the clearance is measured
        # from. Otherwise both would measure from different shapes and contradict
        # each other (tc_02 in round 5). Other classes: convex hull of the cluster,
        # nothing was filled for them so there is no contradiction.
        cluster_pixels = np.zeros(goal_mask.shape, dtype=bool)
        cluster_pixels[pz, px] = True
        if case.goal_object in FILL_CLASSES:
            filled = class_footprint(case.goal_object)
            pieces, _n = label(filled)
            touching = np.unique(pieces[binary_dilation(cluster_pixels, iterations=2) & filled])
            outline = np.isin(pieces, touching[touching > 0]) | cluster_pixels
            outline_kind = "filled footprint"
        else:
            pixels = np.stack([px, pz], axis=1).astype(np.int32)
            hull = np.zeros(goal_mask.shape, dtype=np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(pixels), 1)
            outline = hull == 1
            outline_kind = "convex hull"
        dist_to_outline = distance_transform_edt(~outline) * PROJECTION.resolution

        near_object = usable & (dist_to_outline >= theta) & (dist_to_outline <= MAX_GOAL_FROM_OBJECT)
        ok = None
        for need in GOAL_CLEARANCE_STEPS:
            candidate = near_object & (clearance >= need)
            if candidate.any():
                ok = candidate
                break
            print(f"  cluster with {count} points: nothing with clearance >= {need:.2f} m")
        if ok is None:
            print(f"  cluster with {count} points: no usable goal pixel, trying the next one")
            continue

        # step 3: usable pixel nearest to the centroid
        d = np.hypot(X - centroid[0], Z - centroid[1])
        d[~ok] = np.inf
        bz, bx = np.unravel_index(np.argmin(d), d.shape)
        goal = pixel_center(bx, bz)
        print(f"  {n_clusters} goal clusters, using one with {count} points, "
              f"centroid ({centroid[0]:.2f}, {centroid[1]:.2f}), goal is "
              f"{dist_to_outline[bz, bx]:.2f} m outside its {outline_kind}, clearance "
              f"{clearance[bz, bx]:.2f} m (needed {need:.2f})")
        return goal, float(d[bz, bx])

    raise ValueError("no usable goal pixel near any cluster of the goal object")


# ---------------------------------------------------------------------------
# RDF helpers
# ---------------------------------------------------------------------------
def add_node(graph, node_id, point):
    node = HW2[f"node_{node_id}"]
    graph.add((node, RDF.type, HW2.Node))
    graph.add((node, HW2.worldX, Literal(float(point[0]), datatype=XSD.double)))
    graph.add((node, HW2.worldZ, Literal(float(point[1]), datatype=XSD.double)))
    return node


def edge_triples(edge, start_node, end_node, clear, zones_hit, people_hit):
    """The facts I measured for one candidate edge, as a list of triples."""
    triples = [
        (edge, RDF.type, HW2.Edge),
        (edge, HW2.hasStartNode, start_node),
        (edge, HW2.hasEndNode, end_node),
        (edge, HW2.obstacleClearance, Literal(float(clear), datatype=XSD.double)),
    ]
    for zone_id in zones_hit:
        triples.append((edge, HW2.entersRestrictedZone, HW2[zone_id]))
    for person_id in people_hit:
        triples.append((edge, HW2.entersPersonalSpace, HW2[person_id]))
    return triples


# ---------------------------------------------------------------------------
# The planner for one case
# ---------------------------------------------------------------------------
def plan_case(case, rng, map_path, record_path, rules_graph, theta):
    t_begin = time.time()
    x_img, z_img, colors = load_map(map_path)
    occupied, goal_mask, clearance = build_grids(x_img, z_img, colors, case.goal_object)

    start = case.start_world
    cells = reachable_cells(clearance, start, theta)
    try:
        goal, goal_to_centroid = choose_goal(case, goal_mask, clearance, theta, x_img, z_img, colors)
    except ValueError as error:
        # No goal: still write what we have (run, root, zones, people) and stop.
        print(f"  NO GOAL: {error}")
        graph = Graph()
        graph.bind("hw2", HW2)
        run = HW2[f"run_{case.id}"]
        graph.add((run, RDF.type, HW2.PlanningRun))
        graph.add((run, HW2.goalObject, Literal(case.goal_object, datatype=XSD.string)))
        graph.add((run, HW2.hasRootNode, add_node(graph, 1, start)))
        for zone in case.restricted_zones:
            graph.add((HW2[zone.id], RDF.type, HW2.RestrictedZone))
            graph.add((HW2[zone.id], HW2.containsGoal, Literal(False)))
        for person in case.people:
            graph.add((HW2[person.id], RDF.type, HW2.PersonalSpace))
        graph.serialize(destination=record_path, format="turtle")
        return {"found": False, "goal": None}
    print(f"  goal ({goal[0]:.2f}, {goal[1]:.2f}), {goal_to_centroid:.2f} m from the "
          f"centroid, {len(cells)} reachable pixels")

    # which zones contain the goal (needed for F2, and recorded for every zone)
    zone_has_goal = {}
    for zone in case.restricted_zones:
        zone_has_goal[zone.id] = point_in_polygon(goal, zone.polygon)

    # ---- the record ----
    graph = Graph()
    graph.bind("hw2", HW2)
    run = HW2[f"run_{case.id}"]
    root = add_node(graph, 1, start)
    goal_node = add_node(graph, 2, goal)
    graph.add((run, RDF.type, HW2.PlanningRun))
    graph.add((run, HW2.goalObject, Literal(case.goal_object, datatype=XSD.string)))
    graph.add((run, HW2.hasRootNode, root))
    graph.add((run, HW2.hasGoalNode, goal_node))
    for zone in case.restricted_zones:
        graph.add((HW2[zone.id], RDF.type, HW2.RestrictedZone))
        graph.add((HW2[zone.id], HW2.containsGoal, Literal(zone_has_goal[zone.id])))
    for person in case.people:
        graph.add((HW2[person.id], RDF.type, HW2.PersonalSpace))

    # ---- the tree ----
    # tree_points[i] is the world point of tree node i, tree_nodes[i] its RDF node,
    # parent_edge[node] is the RDF edge that brought us to that node.
    tree_points = [start]
    tree_nodes = [root]
    parent_edge = {}
    next_node_id = 3
    next_edge_id = 1
    stats = {"candidates": 0, "accepted": 0, "F1": 0, "F2": 0, "F3": 0,
             "shacl_python_disagree": 0}

    def try_edge(from_index, to_point, to_node=None):
        """Measure, record and SHACL-check one candidate edge.
        Returns the new RDF end node if accepted, else None."""
        nonlocal next_node_id, next_edge_id
        a = tree_points[from_index]
        b = to_point
        if to_node is None:
            to_node = add_node(graph, next_node_id, b)
            next_node_id += 1
        edge = HW2[f"edge_{next_edge_id}"]
        next_edge_id += 1

        clear = edge_clearance(clearance, a, b)
        zones_hit = [z.id for z in case.restricted_zones if edge_enters_polygon(a, b, z.polygon)]
        people_hit = [p.id for p in case.people if edge_enters_egg(a, b, p)]

        triples = edge_triples(edge, tree_nodes[from_index], to_node, clear, zones_hit, people_hit)
        for t in triples:
            graph.add(t)

        # small graph: this edge + the zones it enters (with containsGoal)
        small = Graph()
        for t in triples:
            small.add(t)
        for zone_id in zones_hit:
            small.add((HW2[zone_id], RDF.type, HW2.RestrictedZone))
            small.add((HW2[zone_id], HW2.containsGoal, Literal(zone_has_goal[zone_id])))
        conforms, _, _ = pyshacl.validate(small, shacl_graph=rules_graph)

        # my own python check, only to count reasons and catch mistakes
        f1 = clear >= theta
        f2 = all(zone_has_goal[z] for z in zones_hit)
        f3 = len(people_hit) == 0
        if not f1:
            stats["F1"] += 1
        if not f2:
            stats["F2"] += 1
        if not f3:
            stats["F3"] += 1
        if conforms != (f1 and f2 and f3):
            stats["shacl_python_disagree"] += 1
        stats["candidates"] += 1

        if not conforms:
            return None
        graph.add((edge, RDF.type, HW2.RRTTreeEdge))
        stats["accepted"] += 1
        tree_points.append(b)
        tree_nodes.append(to_node)
        parent_edge[to_node] = edge
        return to_node

    found = False
    for iteration in range(MAX_ITERATIONS):
        # 1. sample a point (sometimes the goal itself)
        if rng.random() < GOAL_BIAS:
            sample = goal
        else:
            px, pz = rng.choice(cells)
            sample = pixel_center(px, pz)

        # 2. nearest tree node (simple loop)
        nearest = 0
        nearest_d = float("inf")
        for i in range(len(tree_points)):
            d = math.dist(tree_points[i], sample)
            if d < nearest_d:
                nearest_d = d
                nearest = i
        if nearest_d < 1e-9:
            continue

        # 3. step towards the sample
        if nearest_d <= STEP_SIZE:
            new_point = sample
        else:
            ratio = STEP_SIZE / nearest_d
            p = tree_points[nearest]
            new_point = (p[0] + ratio * (sample[0] - p[0]), p[1] + ratio * (sample[1] - p[1]))

        reaches_goal = math.dist(new_point, goal) < 1e-9
        new_node = try_edge(nearest, goal if reaches_goal else new_point,
                            goal_node if reaches_goal else None)
        if new_node is None:
            continue
        if reaches_goal:
            found = True
            break

        # 4. close to the goal? try to connect straight to it
        if math.dist(new_point, goal) <= CONNECT_RADIUS:
            if try_edge(len(tree_points) - 1, goal, goal_node) is not None:
                found = True
                break

    # ---- mark the path: walk back from the goal using parent edges ----
    path_length = 0.0
    path_edges = 0
    if found:
        node = goal_node
        while node != root:
            edge = parent_edge[node]
            graph.add((edge, RDF.type, HW2.PathEdge))
            start_node = graph.value(edge, HW2.hasStartNode)
            ax = float(graph.value(start_node, HW2.worldX))
            az = float(graph.value(start_node, HW2.worldZ))
            bx = float(graph.value(node, HW2.worldX))
            bz = float(graph.value(node, HW2.worldZ))
            path_length += math.dist((ax, az), (bx, bz))
            path_edges += 1
            node = start_node

    graph.serialize(destination=record_path, format="turtle")

    print(f"  found={found} iterations={iteration + 1} candidates={stats['candidates']} "
          f"accepted={stats['accepted']} rejected_by F1={stats['F1']} F2={stats['F2']} "
          f"F3={stats['F3']} path_edges={path_edges} path_length={path_length:.2f}m "
          f"time={time.time() - t_begin:.1f}s")
    if stats["shacl_python_disagree"]:
        print(f"  WARNING: SHACL and my python check disagreed "
              f"{stats['shacl_python_disagree']} times")

    # returned so the scripts in tools/ can collect the numbers
    stats.update({"found": found, "goal": goal, "iterations": iteration + 1,
                  "path_edges": path_edges, "path_length": path_length,
                  "time": time.time() - t_begin})
    return stats
