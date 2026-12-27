"""Find the sheet of paper in an overhead (eye-in-hand) photo -> paper frame.

Pixel -> base: the HW3 homography H maps undistorted pixels to base XY on the
block-top plane with the camera at PHOTO_POSE (P2). Decomposing it gave the
camera 375.5 mm above that plane over CAM_NADIR_XY, looking almost straight
down (1.5 deg). For a photo pose with the same orientation, translated by
(dx, dy, dz), and a plane dh mm above the block-top plane, a pixel maps to
    nadir' + (H(px) - nadir) * (D + dz - dh) / D,   nadir' = nadir + (dx, dy)
(pure camera translation; scale about the nadir).

The paper is matte white on dark cloth; with the current exposure it is blown
out, which does not hurt its edges. Each edge is a straight-line fit to the
outline, and the corners are the line intersections, so tape on the corners
is ignored.

Caveat: the result is where the *TCP* has to be; a pen tip off the TCP axis
shifts the drawing by that offset (covered by PEN_CV_INSET_MM).
"""
import math

import numpy as np

from . import params as P


def pixel_to_plane(cam, uv, photo_pose, plane_dh):
    uv = np.atleast_2d(np.asarray(uv, float))
    b = np.array([np.asarray(cam.pixel_to_base(u, v), float).ravel() for u, v in uv])
    nad = np.array(P.CAM_NADIR_XY, float)
    D = P.CAM_HEIGHT_ABOVE_TOP
    dxy = np.array(photo_pose[:2], float) - np.array(P.PHOTO_POSE[:2], float)
    dz = photo_pose[2] - P.PHOTO_POSE[2]
    k = (D + dz - plane_dh) / D
    return nad + dxy + (b - nad) * k


def _line_intersect(l1, l2):
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]])
    t = np.linalg.solve(A, np.array([x2 - x1, y2 - y1]))
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def _ransac_line(pts, tol=2.0, iters=400, seed=0, return_support=False):
    """Line (vx, vy, x0, y0) supported by the most points within tol px, refit
    on its inliers. Tape and glare bumps along an edge are outvoted by the
    long straight paper edge."""
    import cv2
    rng = np.random.default_rng(seed)
    best = None
    n = len(pts)
    for _ in range(iters):
        i, j = rng.integers(0, n, 2)
        d = pts[j] - pts[i]
        L = np.hypot(*d)
        if L < 50:
            continue
        nrm = np.array([-d[1], d[0]]) / L
        inl = np.abs((pts - pts[i]) @ nrm) < tol
        cnt = int(inl.sum())
        if best is None or cnt > best[0]:
            best = (cnt, inl)
    inl = best[1] if best else np.ones(n, bool)
    line = cv2.fitLine(pts[inl].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return (line, int(inl.sum())) if return_support else line


def find_sheet(und, valid_mask=None, thr=None):
    """-> dict(corners_px (4x2, in order around the sheet), mask, contour, cut)
    or raises RuntimeError."""
    import cv2
    thr = P.PAPER_CV_THR if thr is None else thr
    g = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
    m = (g >= thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise RuntimeError('no bright region (paper) in the photo')
    i = 1 + int(np.argmax(st[1:, 4]))
    sheet = (lab == i).astype(np.uint8)
    if st[i, 4] < 0.05 * g.size:
        raise RuntimeError('largest bright region is only %.1f%% of the image' % (100.0 * st[i, 4] / g.size))
    cut = False
    if valid_mask is not None:
        cut = bool(((sheet > 0) & (valid_mask == 0)).sum() > 200)
    cnts, _ = cv2.findContours(sheet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    hull = cv2.convexHull(c.astype(np.float32)).reshape(-1, 2)
    # start from the smallest enclosing rectangle (insensitive to corners lost
    # under tape), then fit each edge along its middle part, twice
    box = cv2.boxPoints(cv2.minAreaRect(hull.astype(np.float32))).astype(float)
    lines = []
    supports = []                       # inlier points per px of edge length
    for k in range(4):
        p0, p1 = box[k], box[(k + 1) % 4]
        d = p1 - p0
        L = np.hypot(*d)
        u = d / L
        nrm = np.array([-u[1], u[0]])
        t = (c - p0) @ u
        off = (c - p0) @ nrm
        sel = (t > 0.05 * L) & (t < 0.95 * L) & (np.abs(off) < 200)
        if sel.sum() < 20:
            raise RuntimeError('sheet edge %d: too few outline points' % k)
        line, support = _ransac_line(c[sel], return_support=True)
        supports.append(support / L)
        lines.append(line)
    corners = np.array([_line_intersect(lines[k - 1], lines[k]) for k in range(4)])
    return {'corners_px': corners, 'mask': sheet, 'cut': cut, 'support': supports}


def sheet_to_paper(corners_base, inset, flat_z, c_deg, up_toward_robot=True):
    """4 sheet corners (base XY) -> paper dict for drawing.Paper.

    Landscape: u along the long edges. 'Up' (+v) points toward the robot base
    when up_toward_robot (drawing upright for someone facing the robot across
    the table); the frame is right-handed seen from above (no mirroring)."""
    C = np.asarray(corners_base, float)
    sides = [np.hypot(*(C[(k + 1) % 4] - C[k])) for k in range(4)]
    k_long = 0 if sides[0] + sides[2] >= sides[1] + sides[3] else 1
    # the two long edges: k_long and k_long + 2
    cand = []
    for k in (k_long, k_long + 2):
        a, b = C[k % 4], C[(k + 1) % 4]
        cand.append((np.hypot(*((a + b) / 2)), a, b))
    cand.sort(key=lambda t: t[0])                 # nearest the robot base first
    far, near = cand[1], cand[0]
    bottom = far if up_toward_robot else near
    top = near if up_toward_robot else far
    a, b = bottom[1], bottom[2]
    centre = C.mean(axis=0)
    # pick the direction along the bottom edge so that +v (rot90 of u) points into the sheet
    for o, x in ((a, b), (b, a)):
        u = (x - o) / np.hypot(*(x - o))
        v = np.array([-u[1], u[0]])
        if (centre - o) @ v > 0:
            break
    width = float(np.hypot(*(x - o)))
    height = float(abs((top[1] - o) @ v))
    origin = o + inset * u + inset * v
    angles = []
    for k in range(4):
        e1 = C[(k + 1) % 4] - C[k]
        e0 = C[k - 1] - C[k]
        angles.append(math.degrees(math.acos(np.clip(e1 @ e0 / np.hypot(*e1) / np.hypot(*e0), -1, 1))))
    return {
        'note': 'sheet found by the overhead camera (papercv); flat surface; area inset %.0f mm' % inset,
        'origin_xy': origin.tolist(), 'ex': u.tolist(), 'ey': v.tolist(),
        'width': width - 2 * inset, 'height': height - 2 * inset,
        'plane': [0.0, 0.0, float(flat_z)], 'flat_z': float(flat_z), 'tilt_deg': 0.0, 'skew_deg': 0.0,
        'resid_mm': {}, 'points': {}, 'c_deg': c_deg,
        'yaw_deg': math.degrees(math.atan2(u[1], u[0])),
        'sheet_corners_base': C.tolist(), 'sheet_size_mm': [width, height],
        'sheet_angles_deg': angles, 'inset_mm': inset,
    }


def rectangular(corners):
    """Reject bad edge fits even when the average side lengths look right."""
    edges = np.roll(corners, -1, axis=0) - np.asarray(corners)
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths < 1):
        return False
    axes = edges / lengths[:, None]
    return bool(np.all(np.abs((axes * np.roll(axes, 1, axis=0)).sum(axis=1))
                       <= math.sin(math.radians(3))))


def _edge_line(a, b):
    d = (b - a) / np.hypot(*(b - a))
    return np.array([d[0], d[1], a[0], a[1]])


def _dist_to_line(p, line):
    vx, vy, x0, y0 = line
    return abs((p[0] - x0) * vy - (p[1] - y0) * vx)


def enforce_size(corners, support, size=None, tol=None):
    """Use the known sheet size to repair one bad edge (glare, tape).

    corners: 4 sheet corners in base XY, in order; edge k runs corners[k] ->
    corners[k+1]; support[k]: its RANSAC inlier fraction. Opposite edges must
    be size[0] / size[1] apart plus the same small bloom (the blown-out paper
    looks slightly larger). If one pair is off by more than tol, the weaker
    edge of that pair is replaced by the line parallel to its partner at the
    expected distance. -> (corners, notes); raises RuntimeError if the sheet
    cannot be made consistent."""
    size = size or P.PAPER_SIZE_MM
    tol = P.PAPER_SIZE_TOL_MM if tol is None else tol
    C = np.asarray(corners, float).copy()
    notes = []

    def pair_dist(k):
        line = _edge_line(C[k], C[(k + 1) % 4])
        o0, o1 = C[(k + 2) % 4], C[(k + 3) % 4]
        return (_dist_to_line(o0, line) + _dist_to_line(o1, line)) / 2

    d = [pair_dist(0), pair_dist(1)]          # pair (0,2) spans d[0]; pair (1,3) spans d[1]
    long_first = d[0] > d[1]
    nominal = [size[0], size[1]] if long_first else [size[1], size[0]]
    err = [d[i] - nominal[i] for i in (0, 1)]
    ok = [abs(e) <= tol for e in err]
    if all(ok):
        return C, notes
    if not any(ok):
        raise RuntimeError('sheet %.0f x %.0f mm does not match %.0f x %.0f in either direction'
                           % (d[0], d[1], *size))
    good = 0 if ok[0] else 1
    bad = 1 - good
    bloom = err[good]
    # in the bad pair, keep the edge with more support
    e1, e2 = bad, bad + 2
    keep, drop = (e1, e2) if support[e1] >= support[e2] else (e2, e1)
    kl = _edge_line(C[keep], C[(keep + 1) % 4])
    # shift towards the dropped edge
    mid_drop = (C[drop % 4] + C[(drop + 1) % 4]) / 2
    nrm = np.array([-kl[1], kl[0]])
    if (mid_drop - kl[2:]) @ nrm < 0:
        nrm = -nrm
    target = nominal[bad] + bloom
    nl = np.array([kl[0], kl[1], kl[2] + nrm[0] * target, kl[3] + nrm[1] * target])
    prev_line = _edge_line(C[(drop - 1) % 4], C[drop % 4])
    next_line = _edge_line(C[(drop + 1) % 4], C[(drop + 2) % 4])
    C[drop % 4] = _line_intersect(prev_line, nl)
    C[(drop + 1) % 4] = _line_intersect(nl, next_line)
    notes.append('edge %d (support %.2f) gave %.0f mm instead of %.0f; replaced by the parallel to edge %d '
                 '(support %.2f) at %.0f + %.1f mm bloom' % (drop, support[drop], d[bad], nominal[bad],
                                                            keep, support[keep], nominal[bad], bloom))
    return C, notes


def refine_border(und, valid, seed):
    """Fit actual dark-to-light transitions, even if glare joins the sheet to the board."""
    import cv2
    grey = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
    lines = []
    for a, b in zip(seed, np.roll(seed, -1, axis=0)):
        d = b - a
        length = np.linalg.norm(d)
        inward = np.array([-d[1], d[0]]) / length
        if inward @ (seed.mean(axis=0) - a) < 0:
            inward *= -1
        # Include the true edge even if one end of the seed rectangle is
        # displaced by a reflection. Ignore tape at the corners.
        reach = int(0.20 * min(np.linalg.norm(np.roll(seed, 1, axis=0) - seed, axis=1)))
        samples = a + np.linspace(0.09, 0.91, 180)[:, None] * d
        xy = (samples[:, None] + np.arange(-reach, reach+1)[None, :, None] * inward).astype(np.float32)
        strip = cv2.remap(grey, xy, None, cv2.INTER_LINEAR).astype(float)
        good = cv2.remap(valid, xy, None, cv2.INTER_NEAREST) > 0
        contrast = strip[:, 10:] - strip[:, :-10]
        contrast[~(good[:, 10:] & good[:, :-10]) | (strip[:, 10:] < 120)] = 0
        y = np.flatnonzero(contrast.max(axis=1) > 48)
        if len(y) < 45:
            raise RuntimeError('paper edge hidden by glare or shadow')
        x = contrast[y].argmax(axis=1) + 5
        # Snap to the steepest part of each transition.
        grad = np.diff(strip, axis=1)
        x += grad[y[:, None], x[:, None] + np.arange(-5, 5)].argmax(axis=1) - 5
        pts = xy[y, x] + inward / 2
        line, n = _ransac_line(pts, tol=3, return_support=True)
        if n < 45 or abs(line[:2] @ d) < 0.99 * length:
            raise RuntimeError('no reliable straight paper edge')
        lines.append(line)
    return np.array([_line_intersect(lines[i-1], lines[i]) for i in range(4)])


def measured_border(und, valid, cam, pose, seed):
    """Recheck the four visible edges independently of threshold-based repairs."""
    from . import ladcam
    dh = P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE
    px = ladcam.plane_to_pixel(cam, seed, pose, dh)
    refined = pixel_to_plane(cam, refine_border(und, valid, px), pose, dh)
    sides = np.linalg.norm(np.roll(refined, 1, axis=0) - refined, axis=1)
    scale = np.sort(sides) / np.repeat(sorted(P.PAPER_SIZE_MM), 2)
    if (not rectangular(refined) or np.ptp(scale) > 0.045
            or not 0.94 < scale.mean() < 1.10):
        raise RuntimeError('visible edges do not make an A4 rectangle')
    return refined
