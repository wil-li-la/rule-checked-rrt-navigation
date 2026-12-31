"""Turn the semantic 3D scan into the set of points that can block the robot."""
import numpy as np

from course import PROJECTION, semantic_color, world_to_pixel


def filter_points(coords, colors):
    """Keep only the points that are obstacles for a 1.5 m tall robot.

    coords: (N, 3) metres, y up. colors: (N, 3), the colour encodes the object class.
    """
    # The floor in this scan is at about y = -1.6 and the ceiling is at about
    # y = 0.9 (I checked with a histogram of coords[:, 1]).
    # Habitat builds its navmesh for a robot that is 1.5 m tall and can step
    # over things lower than 0.2 m. So only points between
    # (floor + 0.2) and (floor + 1.5) can really block the robot.
    LOW_CUT = -1.40    # below this: floor level, the robot drives over it
    HIGH_CUT = -0.10   # above this: higher than the robot, it drives under it

    # Rug and mat lie flat on the floor, so the height cut would delete them.
    # But rug is a goal in tc_07, so I keep them no matter how low they are.
    # (In rrt.py I can still decide that the robot is allowed to drive on them.)
    KEEP_EVEN_IF_LOW = ["rug", "mat"]

    # The floor and ceiling are not obstacles. I remove them by color too, because
    # some floor points are higher than LOW_CUT (stairs area).
    REMOVE_BY_COLOR = ["floor", "ceiling"]

    # A point is "stray" if almost no other points are near it in the map.
    MIN_NEIGHBORS = 3

    print(f"step 0: start with {len(coords)} points")

    # step 1: remove floor and ceiling by their semantic color
    keep = np.ones(len(coords), dtype=bool)
    for name in REMOVE_BY_COLOR:
        rgb = semantic_color(name)
        is_this_class = np.all(colors == rgb, axis=1)
        keep[is_this_class] = False
    # color (0, 0, 0) is not in semantic_classes.json, it is unlabeled noise
    is_black = np.all(colors == (0, 0, 0), axis=1)
    keep[is_black] = False
    coords = coords[keep]
    colors = colors[keep]
    print(f"step 1: after removing floor/ceiling/unlabeled -> {len(coords)} points")

    # step 2: keep only points in the height band the robot can hit
    y = coords[:, 1]
    in_band = (y > LOW_CUT) & (y < HIGH_CUT)
    low_but_keep = np.zeros(len(coords), dtype=bool)
    for name in KEEP_EVEN_IF_LOW:
        rgb = semantic_color(name)
        low_but_keep = low_but_keep | (np.all(colors == rgb, axis=1) & (y < HIGH_CUT))
    keep = in_band | low_but_keep
    coords = coords[keep]
    colors = colors[keep]
    print(f"step 2: after height cut ({LOW_CUT} < y < {HIGH_CUT}) -> {len(coords)} points")

    # step 3: remove stray points.
    # First count how many points fall in each pixel, then for every point add up
    # the counts of the 3x3 pixels around it. If the sum is too small, the point
    # is alone and is probably noise.
    px, pz = world_to_pixel(coords[:, 0], coords[:, 2], PROJECTION)
    size = PROJECTION.size
    count = np.zeros((size, size), dtype=int)
    for i in range(len(px)):
        if 0 <= px[i] < size and 0 <= pz[i] < size:
            count[pz[i], px[i]] += 1

    keep = np.zeros(len(coords), dtype=bool)
    for i in range(len(px)):
        x0 = px[i]
        z0 = pz[i]
        if x0 < 0 or x0 >= size or z0 < 0 or z0 >= size:
            continue  # outside the map, cannot be drawn anyway
        neighbors = count[max(z0 - 1, 0):z0 + 2, max(x0 - 1, 0):x0 + 2].sum() - 1
        if neighbors >= MIN_NEIGHBORS:
            keep[i] = True
    coords = coords[keep]
    colors = colors[keep]
    print(f"step 3: after removing stray points -> {len(coords)} points")
    return coords, colors
