"""Does a straight path segment enter a restricted zone or a personal space?

Pure geometry on (x, z) floor coordinates in metres. A restricted zone is a closed
polygon. A personal space is an egg shape around a person: two half-ellipses, with
reach f in front, b behind and s to each side, facing phi degrees.
"""
import math


def point_in_polygon(p, polygon):
    """True if p is inside the polygon or on its border (ray casting)."""
    x, z = p
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, z1 = polygon[i]
        x2, z2 = polygon[(i + 1) % n]
        if point_on_segment(p, (x1, z1), (x2, z2)):
            return True  # on the border counts as inside (closed polygon)
        if (z1 > z) != (z2 > z):
            x_cross = x1 + (z - z1) * (x2 - x1) / (z2 - z1)
            if x < x_cross:
                inside = not inside
    return inside


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def point_on_segment(p, a, b, eps=1e-12):
    if abs(cross(a, b, p)) > eps:
        return False
    return (min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps and
            min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps)


def segments_intersect(p1, p2, q1, q2):
    """True if segment p1-p2 and segment q1-q2 touch or cross."""
    d1 = cross(q1, q2, p1)
    d2 = cross(q1, q2, p2)
    d3 = cross(p1, p2, q1)
    d4 = cross(p1, p2, q2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    # touching / collinear cases
    if point_on_segment(p1, q1, q2) or point_on_segment(p2, q1, q2):
        return True
    if point_on_segment(q1, p1, p2) or point_on_segment(q2, p1, p2):
        return True
    return False


def edge_enters_polygon(a, b, polygon):
    """Edge a-b intersects the closed polygon: an end is inside, or it crosses a side."""
    if point_in_polygon(a, polygon) or point_in_polygon(b, polygon):
        return True
    n = len(polygon)
    for i in range(n):
        if segments_intersect(a, b, polygon[i], polygon[(i + 1) % n]):
            return True
    return False


def point_in_egg(p, person):
    """Is one point inside the personal space?"""
    phi = math.radians(person.phi)
    dx = p[0] - person.position[0]
    dz = p[1] - person.position[1]
    alpha = dx * math.cos(phi) + dz * math.sin(phi)
    beta = -dx * math.sin(phi) + dz * math.cos(phi)
    rho = person.f if alpha >= 0 else person.b
    return (alpha / rho) ** 2 + (beta / person.s) ** 2 <= 1.0


def edge_enters_egg(a, b, person):
    """Exact test: does any point of edge a-b lie in the person's egg?

    In the person's frame alpha(t) and beta(t) are straight lines in t (0..1).
    The egg is two half-ellipses: front (alpha >= 0, uses f) and back
    (alpha < 0, uses b). For each half I keep only the part of the edge that is
    on that side, and find the smallest value of
        (alpha/rho)^2 + (beta/s)^2
    on it. It is a parabola in t, so the minimum is at its vertex or at an end.
    If the minimum is <= 1 the edge enters the egg.
    """
    phi = math.radians(person.phi)
    c = math.cos(phi)
    s_ = math.sin(phi)

    def to_frame(p):
        dx = p[0] - person.position[0]
        dz = p[1] - person.position[1]
        return dx * c + dz * s_, -dx * s_ + dz * c

    a0, b0 = to_frame(a)          # alpha, beta at t = 0
    a1, b1 = to_frame(b)          # alpha, beta at t = 1
    da = a1 - a0
    db = b1 - b0

    for front in (True, False):
        rho = person.f if front else person.b
        # find the t-range where the edge is on this side
        lo, hi = 0.0, 1.0
        if da == 0:
            on_side = (a0 >= 0) if front else (a0 < 0)
            if not on_side:
                continue
        else:
            t_zero = -a0 / da     # where alpha = 0
            if front:
                if da > 0:
                    lo = max(lo, t_zero)
                else:
                    hi = min(hi, t_zero)
            else:
                if da > 0:
                    hi = min(hi, t_zero)
                else:
                    lo = max(lo, t_zero)
        if lo > hi:
            continue

        # g(t) = ((a0 + da t)/rho)^2 + ((b0 + db t)/s)^2 = A t^2 + B t + C
        A = (da / rho) ** 2 + (db / person.s) ** 2
        B = 2 * (a0 * da / rho ** 2 + b0 * db / person.s ** 2)
        C = (a0 / rho) ** 2 + (b0 / person.s) ** 2
        candidates = [lo, hi]
        if A > 0:
            t_min = -B / (2 * A)
            if lo <= t_min <= hi:
                candidates.append(t_min)
        for t in candidates:
            if A * t * t + B * t + C <= 1.0:
                return True
    return False


