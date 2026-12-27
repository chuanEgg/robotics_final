"""Where the arm may go: the reach limits (radius) and the table edge, in base XY mm."""
import math

from . import params as P


def _inside_table(x, y, margin):
    poly = P.TABLE_CORNERS
    area2 = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1]))
    sgn = 1.0 if area2 > 0 else -1.0
    for a, b in zip(poly, poly[1:] + poly[:1]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        dist = sgn * (dx * (y - a[1]) - dy * (x - a[0])) / math.hypot(dx, dy)
        if dist < margin:
            return False
    return True


def reachable(x, y):
    """(ok, reason): base XY (x, y) mm is within the arm's radius limits and inside the table."""
    r = math.hypot(x, y)
    if not P.MIN_RADIUS <= r <= P.MAX_RADIUS:
        return False, 'radius %.0f mm outside [%.0f, %.0f]' % (r, P.MIN_RADIUS, P.MAX_RADIUS)
    if not _inside_table(x, y, P.TABLE_MARGIN):
        return False, 'closer than %.0f mm to the table edge' % P.TABLE_MARGIN
    return True, ''
