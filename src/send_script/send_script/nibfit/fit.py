"""Extract candidate strokes and fit a calibrated polygonal nib."""
import cv2
import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
try:
    from skimage.morphology import skeletonize
except ImportError:                     # not installed on the robot PC: same Zhang-Suen thinning
    def skeletonize(mask):
        from ..lineart import clean_staircase, zhang_suen
        return clean_staircase(zhang_suen(np.asarray(mask, np.uint8))) > 0

from .sweep import draw_stroke, make_stroke, polygon_at, tip_polygon

NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def binarize(gray, polarity, threshold=None):
    if threshold is None:
        threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    dark = gray <= threshold
    if polarity == "auto":
        border = np.concatenate((dark[0], dark[-1], dark[:, 0], dark[:, -1]))
        polarity = "light" if border.mean() > 0.5 else "dark"
    return dark if polarity == "dark" else ~dark


def skeleton_paths(mask):
    pixels = set(map(tuple, np.argwhere(skeletonize(np.ascontiguousarray(mask)))))
    graph = {}
    for y, x in sorted(pixels):
        graph[y, x] = [
            (y + dy, x + dx) for dy, dx in NEIGHBORS
            if (y + dy, x + dx) in pixels
            and not (dy and dx and ((y + dy, x) in pixels or (y, x + dx) in pixels))
        ]
    used = set()
    starts = sorted(graph, key=lambda p: (len(graph[p]) == 2, p))
    for start in starts:
        if not graph[start]:
            yield np.array([start], float)[:, ::-1]
        for neighbor in graph[start]:
            path = [start]
            previous, current = start, neighbor
            while (previous, current) not in used:
                used.update(((previous, current), (current, previous)))
                path.append(current)
                if current == start or len(graph[current]) != 2:
                    break
                following = next(p for p in graph[current] if p != previous)
                previous, current = current, following
            if len(path) > 1:
                yield np.array(path, float)[:, ::-1]


def fit_path(path, tolerance):
    closed = np.array_equal(path[0], path[-1])
    points = cv2.approxPolyDP(path.astype(np.float32), tolerance, closed).reshape(-1, 2)
    if len(points) <= 2 and not closed:
        return "straight", points.astype(float)
    if closed:
        points = np.vstack((points, points[0]))
    vectors = np.diff(points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if len(lengths) >= 3 and np.all(lengths > 0):
        directions = vectors / lengths[:, None]
        dots = np.sum(directions[1:] * directions[:-1], axis=1)
        if np.all(dots > np.cos(np.deg2rad(55))):
            t = np.r_[0, np.cumsum(lengths)]
            boundary = "periodic" if closed else "natural"
            spline = CubicSpline(t, points, bc_type=boundary)
            samples = spline(np.linspace(0, t[-1], max(2, int(t[-1] / 2) + 1)))
            if cKDTree(path).query(samples)[0].max() <= tolerance + 1:
                return "curve", samples
    return "angular", points.astype(float)


def writing_paths(mask, width):
    """Join compatible skeleton branches within the same ink component."""
    paths = sorted(skeleton_paths(mask), key=len, reverse=True)
    minimum = max(3, min(width * 1.4, max(mask.shape) * 0.14))
    retained = []
    while paths:
        path = paths.pop(0)
        while len(path) > 1:
            best = None
            for reverse in (False, True):
                head = path[::-1] if reverse else path
                tangent = head[-1] - head[max(0, len(head) - 5)]
                for i, branch in enumerate(paths):
                    if len(branch) < 2:
                        continue
                    for tail in (branch, branch[::-1]):
                        gap = np.linalg.norm(tail[0] - head[-1])
                        if gap > max(2, width * 0.55):
                            continue
                        outgoing = tail[min(4, len(tail)-1)] - tail[0]
                        cosine = tangent @ outgoing / max(1, np.linalg.norm(tangent) * np.linalg.norm(outgoing))
                        score = cosine - gap / max(2, width)
                        if score < 0.15 or (best and score <= best[0]):
                            continue
                        bridge = np.rint(np.linspace(head[-1], tail[0], int(gap * 2) + 2)).astype(int)
                        if mask[bridge[:, 1], bridge[:, 0]].all():
                            best = score, i, head, tail
            if best is None:
                break
            _, index, head, tail = best
            paths.pop(index)
            path = np.vstack((head, tail[1:] if np.array_equal(head[-1], tail[0]) else tail))
        if not retained or np.linalg.norm(np.diff(path, axis=0), axis=1).sum() >= minimum:
            retained.append(path if path[-1, 1] >= path[0, 1] else path[::-1])
    return retained


def extract(mask, tip, tolerance, writing=False):
    width = tip["width_ratio"] * min(mask.shape)
    depth = width * tip["depth_ratio"]
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    for label, box in enumerate(ndimage.find_objects(labels), 1):
        local = labels[box] == label
        offset = np.array([box[1].start, box[0].start])
        contours, _ = cv2.findContours(local.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        center, sides, _ = cv2.minAreaRect(contour)
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, 0.045 * perimeter, True)
        compact = max(sides) <= 1.45 * max(width, depth)
        if compact and (len(corners) <= 4 or local.sum() <= 4):
            yield "diamond", np.array([center]) + offset
            continue
        for path in (writing_paths(local, width) if writing else skeleton_paths(local)):
            kind, points = fit_path(path, tolerance)
            yield kind, points + offset


def patch_for(points, shape, radius):
    low = np.floor(points.min(axis=0) - radius).astype(int)
    high = np.ceil(points.max(axis=0) + radius + 1).astype(int)
    x0, y0 = np.maximum(low, 0)
    x1, y1 = np.minimum(high, shape[::-1])
    return (slice(y0, y1), slice(x0, x1)), (x0, y0)


def absorb_accents(mask, strokes, tip, overdraw, reference, angle_range, hold_yaw=False):
    """Replace an attached short accent by reshaping one interior point of a longer stroke.
    hold_yaw: keep the host's nib angle (no rotation while the pen is down)."""
    strokes = list(strokes)
    width = tip["width_ratio"] * min(mask.shape)
    polygon = tip_polygon(tip, mask.shape)
    offset = np.asarray(tip["offset_local_px"])
    def geometry(stroke):
        nodes = stroke["waypoints"][1:-1]
        return np.array([polygon_at((p["x"], p["y"]), p["angle_deg"], offset) for p in nodes])
    def length(points):
        return np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    def raster(stroke, shape, origin):
        pixels = np.zeros(shape, np.uint8)
        draw_stroke(pixels, stroke, polygon, origin=origin)
        return pixels.astype(bool)
    for i in sorted(range(len(strokes)), key=lambda k: length(geometry(strokes[k]))):
        accent = strokes[i]
        if accent is None:
            continue
        small = geometry(accent)
        if length(small) > width or len(small) == 1:
            continue
        best_loss = width**2 * 0.46
        best = None
        for j, host in enumerate(strokes):
            if host is None or j == i:
                continue
            centers = geometry(host)
            if len(centers) < 3 or length(centers) < width * 2:
                continue
            distances = np.linalg.norm(centers[:, None] - small, axis=2).min(axis=1)
            for k in np.flatnonzero(distances < width * 0.52):
                if k == 0 or k == len(centers)-1:
                    continue
                nodes = host["waypoints"]
                old_node = nodes[k+1]
                # Rotation can extend beyond the nearest bend; score the full host.
                local_box, local_origin = patch_for(np.vstack((small, centers)), mask.shape,
                                                    np.linalg.norm(polygon-offset, axis=1).max()+4)
                local = mask[local_box]
                old_host = raster(host, local.shape, local_origin)
                mark = raster(accent, local.shape, local_origin)
                unique = mark & ~old_host & local
                if not unique.any():
                    continue
                previous = old_host | mark
                apex = small[np.argmax(np.linalg.norm(small-centers[k],axis=1))]
                outward = apex - centers[k]
                if np.linalg.norm(outward) < 1:
                    continue
                direction = outward / np.linalg.norm(outward)
                ys, xs = np.nonzero(unique)
                projection = (xs + local_origin[0])*direction[0] + (ys + local_origin[1])*direction[1]
                distal = projection >= projection.max() - max(2, width * 0.18)
                tip_xy = np.array([xs[distal].mean(), ys[distal].mean()]) + local_origin
                axis_yaw = accent["waypoints"][1]["angle_deg"]
                yaws = np.array([old_node["angle_deg"]]) if hold_yaw else np.unique(np.clip([old_node["angle_deg"], axis_yaw,
                                          axis_yaw-180, axis_yaw+180,
                                          old_node["angle_deg"]-45, old_node["angle_deg"]+45],
                                         reference-angle_range, reference+angle_range))
                for yaw in yaws:
                    contact_shape = polygon_at((0,0),yaw,polygon-offset)
                    vertex = contact_shape[np.argmax(contact_shape @ direction)]
                    for contact in (apex, tip_xy-vertex):
                        travel = np.linalg.norm(contact-centers[k])
                        if not 0.5 < travel <= width:
                            continue
                        x,y = np.rint(np.linspace(centers[k],contact,int(travel*2)+2)).astype(int).T
                        if (x.min()<0 or y.min()<0 or x.max()>=mask.shape[1] or y.max()>=mask.shape[0]
                                or not mask[y,x].all()):
                            continue
                        for replace,insert_at in ((True,k),(False,k),(False,k+1)):
                            end = insert_at + int(replace)
                            path = np.vstack((centers[:insert_at],contact,centers[end:]))
                            extra_length = length(path)-length(centers)
                            if extra_length > length(small)+width*0.5:
                                continue
                            angles = [p["angle_deg"] for p in nodes[1:-1]]
                            angles[insert_at:end] = [float(yaw)]
                            # Spread wrist rotation along the incoming and outgoing motion.
                            for sign in (-1,1):
                                h = insert_at+sign
                                while 0 <= h < len(path):
                                    prev = h-sign
                                    limit = 95*np.linalg.norm(path[h]-path[prev])/width
                                    adjusted = float(np.clip(angles[h],angles[prev]-limit,angles[prev]+limit))
                                    if abs(adjusted-angles[h]) < 1e-5:
                                        break
                                    angles[h] = adjusted
                                    h += sign
                            down = []
                            for center,a in zip(path,angles):
                                pos = center-polygon_at((0,0),a,offset)
                                down.append(dict(x=float(pos[0]),y=float(pos[1]),angle_deg=a,pen="down"))
                            trial = dict(host,type="angular",waypoints=[dict(down[0],pen="up"),*down,dict(down[-1],pen="up")])
                            pixels = raster(trial,local.shape,local_origin)
                            if (pixels & unique).sum() < 0.65*unique.sum() or pixels[ys[distal],xs[distal]].mean() < 0.55:
                                continue
                            loss = ((previous & local).sum()-(pixels & local).sum()
                                    + overdraw*((pixels & ~local).sum()-(previous & ~local).sum())
                                    + 0.1*max(extra_length,0))
                            if loss < best_loss:
                                best_loss, best = loss, (j,trial)
        if best is not None:
            j, trial = best
            strokes[j] = trial
            strokes[i] = None
    return [s for s in strokes if s is not None]


def shape_values(mask, overdraw, care=None):
    """Value ink coverage and preserve the medial axes of ink and enclosed gaps.
    care: the ink worth covering (reach_mask); other ink is worth 0, neither wanted
    nor penalised."""
    foreground = skeletonize(np.ascontiguousarray(mask))
    background = skeletonize(np.ascontiguousarray(~mask))
    values = np.where(mask, 1.0 + 3.0 * foreground, -overdraw * (1.0 + background))
    return values if care is None else np.where(mask & ~care, 0.0, values)


def reach_mask(mask, width):
    """The ink one pass of the nib can cover: where the ink is wider than the nib
    (width px), only the band of width / 2 around its centre line counts - one
    stroke down the middle is enough, the rest is not worth extra strokes."""
    skeleton = skeletonize(np.ascontiguousarray(mask))
    if not skeleton.any():
        return mask.copy()
    half = ndimage.distance_transform_edt(mask)           # half the local ink width, on the centre line
    to_centre, (iy, ix) = ndimage.distance_transform_edt(~skeleton, return_indices=True)
    too_wide = 2 * half[iy, ix] > width
    return mask & ~(too_wide & (to_centre > width / 2))


def fit_widths(mask, thin, thick, low=10.0, high=90.0):
    """The letters with their stroke widths mapped onto the pen's range: every stroke
    keeps its centre line and is made narrower about it, so the picture's thin
    strokes (width percentile `low`) become `thin` px and its thick ones (percentile
    `high`) `thick` px, linearly in between, clipped to [thin, thick] (strokes already
    thinner than `thin` are kept as they are)."""
    skeleton = skeletonize(np.ascontiguousarray(mask))
    if not skeleton.any():
        return mask.copy(), (0.0, 0.0)
    half = ndimage.distance_transform_edt(mask)
    widths = 2 * half[skeleton]
    w_lo, w_hi = np.percentile(widths, [low, high])
    slope = (thick - thin) / max(w_hi - w_lo, 1e-9)
    # where strokes meet or turn, the centre line's own width is that of the junction
    # (wider than either stroke): use the median width of the centre line nearby
    sy, sx = np.nonzero(skeleton)
    pts = np.c_[sx, sy]
    near = cKDTree(pts).query_ball_point(pts, r=max(3.0, thick / 2))
    smooth = np.array([np.median(widths[idx]) for idx in near])
    width_map = np.zeros(mask.shape)
    width_map[sy, sx] = smooth
    # trim the outline inwards by half the width lost (an inward offset keeps outer
    # corners sharp; rebuilding strokes about their centre lines puts blobs on them)
    _, (iy, ix) = ndimage.distance_transform_edt(~skeleton, return_indices=True)
    local = width_map[iy, ix]
    trim = np.where(mask, np.maximum(0.0, local - np.clip(thin + slope * (local - w_lo), thin, thick)) / 2, 0.0)
    sigma = max(1.0, thick / 3)                       # smooth along the outline: no steps where
    weight = ndimage.gaussian_filter(mask.astype(float), sigma)   # neighbours take another branch's width
    trim = ndimage.gaussian_filter(trim, sigma) / np.maximum(weight, 1e-6)
    return mask & (half > trim), (float(w_lo), float(w_hi))


def straighten(points, short, mask):
    """Take the short kinks out of a polyline (px): a segment shorter than `short`
    between two longer ones is replaced by the point where their lines meet (the
    corner of the letter, if it is ink), and a short first / last segment that turns
    away is folded into its neighbour, which runs on to cover the same length."""
    pts = [np.asarray(p, float) for p in points]

    def inside(p):
        x, y = int(round(p[0])), int(round(p[1]))
        return 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and bool(mask[y, x])

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    changed = True
    while changed and len(pts) >= 3:
        changed = False
        seg = [np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)]
        for i in sorted(range(1, len(pts) - 2), key=lambda i: seg[i]):
            if seg[i] >= short or seg[i - 1] < seg[i] or seg[i + 1] < seg[i]:
                continue
            a, da = pts[i - 1], pts[i] - pts[i - 1]
            b, db = pts[i + 2], pts[i + 1] - pts[i + 2]
            c = cross(da, db)
            if abs(c) < 0.25 * np.linalg.norm(da) * np.linalg.norm(db):      # lines < 15 deg apart
                continue
            t, u = cross(b - a, db) / c, cross(b - a, da) / c
            apex = a + t * da
            if (t <= 0 or u <= 0 or not inside(apex)
                    or min(np.linalg.norm(apex - pts[i]), np.linalg.norm(apex - pts[i + 1])) > short):
                continue
            pts[i:i + 2] = [apex]
            changed = True
            break
        if changed or len(pts) < 3:
            continue
        for end, inner, nxt in ((0, 1, 2), (-1, -2, -3)):
            first = pts[end] - pts[inner]
            along = pts[inner] - pts[nxt]
            n1, n2 = np.linalg.norm(first), np.linalg.norm(along)
            if n1 >= short or n2 < n1 or n1 < 1e-9:
                continue
            if first @ along / (n1 * n2) > np.cos(np.radians(25)):            # already in line
                continue
            run_on = first @ along / n2                                       # its length along the neighbour
            if run_on > 0 and inside(pts[inner] + along / n2 * run_on):
                pts[end] = pts[inner] + along / n2 * run_on
            else:
                pts.pop(end)
            changed = True
            break
    return np.array(pts)


def ink_corners(mask, max_angle, side):
    """Sharp outward corners of the ink outline: (apex, u1, u2, angle) with u1, u2 the
    unit vectors along its two sides (px; image x right, y down). At every outline
    point the angle to the outline points `side` px away on either side is measured;
    the sharpest points under max_angle are the corners."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    found = []
    k = max(3, int(round(side)))
    for contour in contours:
        pts = contour.reshape(-1, 2).astype(float)
        n = len(pts)
        if n < 4 * k:
            continue
        v1 = np.roll(pts, k, axis=0) - pts
        v2 = np.roll(pts, -k, axis=0) - pts
        u1 = v1 / np.maximum(np.linalg.norm(v1, axis=1, keepdims=True), 1e-9)
        u2 = v2 / np.maximum(np.linalg.norm(v2, axis=1, keepdims=True), 1e-9)
        angle = np.degrees(np.arccos(np.clip(np.sum(u1 * u2, axis=1), -1, 1)))
        for i in np.argsort(angle):
            if angle[i] > max_angle:
                break
            if any(np.linalg.norm(pts[i] - f[0]) < 2 * k for f in found):
                continue                                              # one corner per point
            bis = u1[i] + u2[i]
            probe = pts[i] + bis / max(np.linalg.norm(bis), 1e-9) * 2.5
            x, y = np.rint(probe).astype(int)
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]:   # ink inside: outward
                sides = []                                            # its sides seen from 1, 2, 3 x side away
                for j in (k, 2 * k, 3 * k):
                    j = min(j, n // 4)
                    a_, b_ = pts[(i - j) % n] - pts[i], pts[(i + j) % n] - pts[i]
                    sides.append((a_ / max(np.linalg.norm(a_), 1e-9), b_ / max(np.linalg.norm(b_), 1e-9)))
                found.append((pts[i], u1[i], u2[i], float(angle[i]), sides))
    return found


PASSED = 0.6           # corner_stamps: share of a corner already inked by a stroke passing it


def corner_stamps(mask, ink, tip, overdraw, max_angle=120.0, debug=None, care=None):
    """Short strokes that fill the sharp corners the strokes leave out. A chisel makes
    a corner of any angle: its long edge lies along one side of the corner, its end
    on the point, and it is pulled in along the other side - the mark is the
    parallelogram of those two sides. Both sides are tried as the one to travel
    along, with a few lengths; kept where it adds enough ink.
    care: the ink worth covering (reach_mask) - a corner of a part wider than the
    nib that a stroke already passes is not filled."""
    width = tip["width_ratio"] * min(mask.shape)
    polygon = tip_polygon(tip, mask.shape)
    offset = np.asarray(tip["offset_local_px"])
    values = shape_values(mask, overdraw, care)
    want = mask if care is None else care
    covered = ink.copy()
    radius = np.linalg.norm(polygon, axis=1).max() + 2 * width + 3
    strokes = []
    for apex, u1, u2, angle, sides in sorted(ink_corners(mask, max_angle, 0.35 * width), key=lambda c: c[3]):
        box, origin = patch_for(apex[None, :], mask.shape, radius)
        yy, xx = np.mgrid[box]
        near = np.hypot(xx - apex[0], yy - apex[1]) < 0.75 * width
        if np.count_nonzero(near & want[box] & ~covered[box]) < 0.04 * width * width:
            continue                                                  # corner already filled
        if np.count_nonzero(near & mask[box] & covered[box]) > PASSED * np.count_nonzero(near & mask[box]):
            continue                                                  # a stroke runs through it: its corner
        best = None
        options = [(a_, b_) for s1, s2 in sides for a_, b_ in ((s1, s2), (s2, s1))]
        for along, edge in options:                                   # travel along one side, nib along the other
            yaw = np.degrees(np.arctan2(edge[1], edge[0]))            # long edge of the nib = yaw (image)
            inward = along - (along @ edge) * edge                    # keep the nib's thickness inside
            inward /= max(np.linalg.norm(inward), 1e-9)
            end = (apex + edge * width / 2 + inward * width * tip["depth_ratio"] / 2
                   - polygon_at((0, 0), yaw, offset[None, :])[0])
            for length in (0.5, 0.8, 1.2, 1.6):
                stroke = make_stroke("straight", np.array([end + along * length * width, end]), yaw)
                pixels = np.zeros(mask[box].shape, np.uint8)
                draw_stroke(pixels, stroke, polygon, origin=origin)
                new = pixels.astype(bool) & ~covered[box]
                score = values[box][new].sum()
                if best is None or score > best[0]:
                    best = (score, stroke, new)
        # a spike narrower than the nib: pull the nib edge-on into the point (a hairline to the tip)
        bis = -(u1 + u2) / max(np.linalg.norm(u1 + u2), 1e-9)          # out through the point
        yaw = np.degrees(np.arctan2(bis[1], bis[0]))
        end = apex - bis * width / 2 - polygon_at((0, 0), yaw, offset[None, :])[0]   # nib end on the point
        for length in (0.3, 0.6, 1.0):
            stroke = make_stroke("straight", np.array([end - bis * length * width, end]), yaw)
            pixels = np.zeros(mask[box].shape, np.uint8)
            draw_stroke(pixels, stroke, polygon, origin=origin)
            new = pixels.astype(bool) & ~covered[box]
            score = values[box][new].sum()
            if best is None or score > best[0]:
                best = (score, stroke, new)
        if debug is not None:
            debug.append((apex, angle, int(np.count_nonzero(near & want[box] & ~covered[box])), float(best[0])))
        if best and best[0] > 0.06 * width * width:
            strokes.append(best[1])
            covered[box] |= best[2]
    return strokes


def join_fitted_strokes(mask, strokes, tip, ink, overdraw, max_turn=None):
    """Link fitted endpoints through supported ink, checking the actual turning nib.
    max_turn: largest nib rotation (deg) allowed at a joint (None: up to 70 by gap)."""
    strokes = list(strokes)
    covered = ink.copy()
    width = tip["width_ratio"] * min(mask.shape)
    polygon = tip_polygon(tip, mask.shape)
    radius = np.linalg.norm(polygon, axis=1).max() + 2
    while len(strokes) > 1:
        nodes = [s["waypoints"][1:-1] for s in strokes]
        ends = [p for group in nodes for p in (group[0], group[-1])]
        xy = np.array([(p["x"], p["y"]) for p in ends])
        pairs = sorted(cKDTree(xy).query_pairs(width * 0.85),
                       key=lambda pair: (np.linalg.norm(xy[pair[0]] - xy[pair[1]]), pair))
        for i, j in pairs:
            a, b = i // 2, j // 2
            if a == b or min(len(nodes[a]), len(nodes[b])) < 2:
                continue
            left = nodes[a] if i % 2 else nodes[a][::-1]
            right = nodes[b][::-1] if j % 2 else nodes[b]
            delta = (right[0]["angle_deg"] - left[-1]["angle_deg"] + 180) % 360 - 180
            gap = np.linalg.norm(xy[i] - xy[j])
            if abs(delta) > (min(70, 8 + 100 * gap / width) if max_turn is None else max_turn + 1e-6):
                continue
            # Check the contact center as well as the swept footprint.
            samples = np.linspace(0, 1, max(2, int(gap * 2) + 2))
            centers = [polygon_at(xy[i] + t * (xy[j] - xy[i]), left[-1]["angle_deg"] + t * delta,
                                  np.asarray(tip["offset_local_px"])) for t in samples]
            x, y = np.rint(centers).astype(int).T
            if (x.min() < 0 or y.min() < 0 or x.max() >= mask.shape[1] or y.max() >= mask.shape[0]
                    or not mask[y, x].all()):
                continue
            box, origin = patch_for(xy[[i, j]], mask.shape, radius)
            pixels = np.zeros(mask[box].shape, np.uint8)
            draw_stroke(pixels, {"waypoints": [left[-1], right[0]]}, polygon, origin=origin)
            added = pixels.astype(bool) & ~covered[box]
            if np.count_nonzero(added & mask[box]) < overdraw * np.count_nonzero(added & ~mask[box]):
                continue
            path = left + right
            strokes[a] = {"type": "angular", "waypoints":
                          [dict(path[0], pen="up"), *path, dict(path[-1], pen="up")]}
            strokes.pop(b)
            covered[box] |= added
            break
        else:
            break
    return strokes


def finish_terminals(mask, strokes, tip, existing, overdraw, care=None):
    """Fit one short nib movement at each open end, within the same pen-down.
    care: the ink worth covering (reach_mask), default all of it."""
    care = mask if care is None else care
    width = tip["width_ratio"] * min(mask.shape)
    polygon = tip_polygon(tip, mask.shape)
    radius = np.linalg.norm(polygon, axis=1).max() + width + 3
    covered = existing.copy()
    for stroke in strokes:
        points = stroke["waypoints"]
        if stroke["type"] == "diamond" or points[1] == points[-2]:
            continue
        for start in (True, False):
            end = points[1] if start else points[-2]
            center = np.array([end["x"], end["y"]])
            box, origin = patch_for(center[None, :], mask.shape, radius)
            local = mask[box]
            wanted = care[box]
            best_gain = max(3, width * width * 0.09)
            choice = None
            for distance in (0.4 * width, 0.8 * width):
                for theta in np.arange(0, 360, 30):
                    radians = np.deg2rad(theta)
                    target = center + distance * np.array([np.cos(radians), np.sin(radians)])
                    trial = make_stroke("angular", [center, target], end["angle_deg"])
                    ink = np.zeros(local.shape, np.uint8)
                    draw_stroke(ink, trial, polygon, origin=origin)
                    new = ink.astype(bool) & ~covered[box]
                    gain = np.count_nonzero(new & wanted) - max(2, overdraw) * np.count_nonzero(new & ~local)
                    if gain > best_gain:
                        best_gain = gain
                        choice = trial["waypoints"][-2], new
            if choice is not None:
                waypoint, added = choice
                if start:
                    points[:1] = [dict(waypoint, pen="up"), waypoint]
                else:
                    points[-1:] = [waypoint, dict(waypoint, pen="up")]
                covered[box] |= added
                if stroke["type"] == "straight":
                    stroke["type"] = "angular"


def refine_writing_geometry(mask, strokes, tip, overdraw, protected=0, care=None):
    """Refit existing turns against the union of all strokes within a length budget."""
    width = tip["width_ratio"] * min(mask.shape)
    step = min(3.0, width / 3)
    polygon = tip_polygon(tip, mask.shape)
    radius = np.linalg.norm(polygon, axis=1).max() + 2 * step + 3
    counts = np.zeros(mask.shape, np.int32)
    regions = []
    values = shape_values(mask, overdraw, care)
    for stroke in strokes:
        nodes = stroke["waypoints"][1:-1]
        path = np.array([(p["x"], p["y"]) for p in nodes])
        box, origin = patch_for(path, mask.shape, radius)
        pixels = np.zeros(mask[box].shape, np.uint8)
        draw_stroke(pixels, stroke, polygon, origin=origin)
        counts[box] += pixels
        regions.append((path, box, origin, pixels))

    def length(path):
        return np.linalg.norm(np.diff(path, axis=0), axis=1).sum()

    for stroke, (path, box, origin, pixels) in zip(strokes[protected:], regions[protected:]):
        if len(path) < 2:
            continue
        counts[box] -= pixels
        weights = np.where(counts[box] == 0, values[box], 0)
        score = weights[pixels.astype(bool)].sum()
        angle = stroke["waypoints"][1]["angle_deg"]
        max_length = length(path) * 1.03
        closed = np.array_equal(path[0], path[-1])
        for index in range(int(closed), len(path) - int(closed)):
            initial = path[index].copy()
            for scale in (1, 0.5):
                center = path[index].copy()
                for delta in NEIGHBORS:
                    candidate = path.copy()
                    candidate[index] = center + np.asarray(delta) * step * scale
                    if np.linalg.norm(candidate[index] - initial) > step * 1.5 or length(candidate) > max_length:
                        continue
                    trial = make_stroke(stroke["type"], candidate, angle)
                    ink = np.zeros_like(pixels)
                    draw_stroke(ink, trial, polygon, origin=origin)
                    gain = weights[ink.astype(bool)].sum()
                    if gain > score:
                        path, pixels, score = candidate, ink, gain
                        stroke["waypoints"] = trial["waypoints"]
        counts[box] += pixels


def continuous_axis(mask, distance, segment, width):
    """Trace a straight centerline through crossings supported by original ink."""
    chord = segment[-1] - segment[0]
    span = np.linalg.norm(chord)
    if span < 2:
        return None
    center = (segment[-1] + segment[0]) / 2
    reach = int(np.ceil(np.hypot(*mask.shape)))
    steps = np.arange(-reach, reach + 1)
    best_score = 0
    best = None
    for heading in np.arctan2(chord[1], chord[0]) + np.deg2rad(np.arange(-24, 25, 2)):
        axis = np.array([np.cos(heading), np.sin(heading)])
        normal = np.array([-axis[1], axis[0]])
        for shift in (-1, 0, 1):
            origin = center + shift * normal
            if np.max(np.abs((segment - origin) @ normal)) > 1.8:
                continue
            coords = np.rint(origin + steps[:, None] * axis).astype(int)
            x, y = coords.T
            inside = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
            support = np.zeros(len(steps), bool)
            support[inside] = mask[y[inside], x[inside]]
            gaps = steps[~support]
            lo = gaps[gaps <= 0].max(initial=-reach) + 1
            hi = gaps[gaps >= 0].min(initial=reach) - 1
            if lo > -span / 2 + 1 or hi < span / 2 - 1:
                continue
            cross_section = distance[y[reach+lo:reach+hi+1], x[reach+lo:reach+hi+1]]
            core = np.flatnonzero(cross_section <= max(2, width * 0.25))
            if len(core) < max(5, (hi-lo) * 0.35):
                continue
            start = max(lo, lo + core[0] - 2)
            end = min(hi, lo + core[-1] + 2)
            score = len(core) + 0.2 * (end-start) - np.mean(np.abs((segment-origin) @ normal))
            if score > best_score and end-start >= span * 1.5:
                best_score = score
                # The nib already reaches half a width beyond its center.
                inset_start = min(start + width / 2, -span / 2)
                inset_end = max(end - width / 2, span / 2)
                best = origin + np.array([[inset_start], [inset_end]]) * axis
    return best


def restore_connections(mask, ink, tip, angle, angle_range, tolerance):
    """Retain missing intervals of source paths anchored in ink at both ends."""
    covered = ink.copy()
    distance = ndimage.distance_transform_edt(mask)
    width = tip["width_ratio"] * min(mask.shape)
    polygon = tip_polygon(tip, mask.shape)
    strokes = []
    for path in skeleton_paths(mask):
        x, y = path.astype(int).T
        hits = np.flatnonzero(covered[y, x])
        for index in np.flatnonzero(np.diff(hits) >= max(5, width * 0.6)):
            first, last = hits[index:index + 2]
            segment = path[first:last + 1]
            if covered[y[first + 1:last], x[first + 1:last]].all():
                continue
            axis = continuous_axis(mask, distance, segment, width)
            kind, points = ("straight", axis) if axis is not None else fit_path(segment, min(0.7, tolerance))
            delta = points[-1] - points[0]
            heading = np.degrees(np.arctan2(delta[1], delta[0]))
            if tip["depth_ratio"] > 1:
                heading -= 90
            yaw = angle + np.clip((heading - angle + 90) % 180 - 90, -angle_range, angle_range)
            points -= polygon_at((0, 0), yaw, np.asarray(tip["offset_local_px"]))
            stroke = make_stroke(kind, points, yaw)
            box, origin = patch_for(points, mask.shape, np.linalg.norm(polygon, axis=1).max() + 2)
            pixels = np.zeros(mask[box].shape, np.uint8)
            draw_stroke(pixels, stroke, polygon, origin=origin)
            new = pixels.astype(bool) & ~covered[box]
            footprint = pixels.astype(bool) if axis is not None else new
            if np.count_nonzero(footprint & mask[box]) < 0.4 * footprint.sum() or not new.any():
                continue
            covered[box] |= new
            strokes.append(stroke)
    return strokes


def follows_axis(stroke, axis, tip, width):
    """Detect a previous fragment following the replacement's contact centerline."""
    if axis["type"] != "straight" or stroke["type"] == "diamond":
        return False
    def centers(item):
        return np.array([polygon_at((p["x"], p["y"]), p["angle_deg"],
                                   np.asarray(tip["offset_local_px"]))
                         for p in item["waypoints"] if p["pen"] == "down"])
    ends = centers(axis)
    direction = ends[-1] - ends[0]
    length = np.linalg.norm(direction)
    if length < width:
        return False
    direction /= length
    relative = centers(stroke) - ends[0]
    along = relative @ direction
    lateral = relative @ np.array([-direction[1], direction[0]])
    return (np.ptp(along) > width and along.min() >= -width / 2
            and along.max() <= length + width / 2 and np.max(np.abs(lateral)) < width / 2)


TURN_COST = 0.05       # per degree of nib turn, in px of ink per px of nib width
STRAIGHT_DEG = 30.0    # fit_pen_turns: strokes turning less than this keep one nib angle
WIGGLE_COST = 0.1      # per degree of change in turning (back-and-forth), likewise


def fit_pen_turns(mask, strokes, tip, angle, angle_range, overdraw, protected, care=None):
    """Fit overlapping smooth yaw changes along existing writing strokes.
    Turning costs (TURN_COST) and turning back and forth costs more (WIGGLE_COST):
    a turn is only made for ink it clearly gains, so the nib turns in one smooth
    sweep instead of wobbling along the stroke. care: ink worth covering (reach_mask)."""
    if angle_range <= 0:
        return
    polygon = tip_polygon(tip, mask.shape)
    offset = np.asarray(tip["offset_local_px"])
    width = tip["width_ratio"] * min(mask.shape)
    weights = shape_values(mask, overdraw, care)
    counts = np.zeros(mask.shape, np.int32)
    regions = []
    for stroke in strokes:
        nodes = stroke["waypoints"][1:-1]
        yaw = nodes[0]["angle_deg"]
        centers = np.array([(p["x"], p["y"]) for p in nodes]) + polygon_at((0, 0), yaw, offset)
        box, origin = patch_for(centers, mask.shape, np.linalg.norm(polygon - offset, axis=1).max() + 3)
        pixels = np.zeros(mask[box].shape, np.uint8)
        draw_stroke(pixels, stroke, polygon, origin=origin)
        counts[box] += pixels
        regions.append((centers, box, origin, pixels))
    for stroke, (centers, box, origin, pixels) in zip(strokes[protected:], regions[protected:]):
        if stroke["type"] not in ("angular", "curve") or len(centers) < 3:
            continue
        distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
        if distances[-1] < width:
            continue
        heading = np.unwrap(np.arctan2(*np.diff(centers, axis=0)[:, ::-1].T))
        if np.degrees(np.ptp(heading)) < STRAIGHT_DEG:
            continue                     # a straight stroke (a hairline): one nib angle, uniform width
        counts[box] -= pixels
        values = np.where(counts[box] == 0, weights[box], 0)
        best = values[pixels.astype(bool)].sum()
        angles = np.full(len(centers), stroke["waypoints"][1]["angle_deg"], dtype=float)
        # Vary angles over a neighborhood so the nib can turn even at dense curve samples.
        radius = max(4, 2 * width)
        knots = np.linspace(0, distances[-1], int(np.ceil(distances[-1] / radius)) + 1)
        for step in (36, 18, 8):
            for knot in knots:
                basis = np.maximum(0, 1 - np.abs(distances - knot) / radius)
                baseline = angles.copy()
                for increment in (-step, step):
                    trial_angles = np.clip(baseline + increment * basis, angle-angle_range, angle+angle_range)
                    turns = np.abs(np.diff(trial_angles))
                    if np.any(turns > 48 * np.diff(distances) / max(1, width) + 1e-6):
                        continue
                    points = centers - np.array([polygon_at((0, 0), a, offset) for a in trial_angles])
                    trial = make_stroke(stroke["type"], points, 0)
                    for node, a in zip(trial["waypoints"], np.r_[trial_angles[0], trial_angles, trial_angles[-1]]):
                        node["angle_deg"] = round(float(a), 5)
                    ink = np.zeros_like(pixels)
                    draw_stroke(ink, trial, polygon, origin=origin)
                    score = (values[ink.astype(bool)].sum() - TURN_COST * width * turns.sum()
                             - WIGGLE_COST * width * np.abs(np.diff(np.diff(trial_angles))).sum())
                    if score > best:
                        stroke["waypoints"] = trial["waypoints"]
                        pixels, angles, best = ink, trial_angles, score
        counts[box] += pixels


HAIRLINE_DEG = 20.0    # true_hairlines: nib long edge within this of a straight stroke's direction


def true_hairlines(strokes, tip, mask, reference, angle_range):
    """Every hairline the same: a stroke that runs (nearly) along the nib's long edge
    is a hairline. Its centre line is taken straight - the fitted path wobbles and
    hooks at the ends where it meets a thick stroke, and any wobble across a chisel
    widens the line - and the nib is put exactly along it (edge-on), so all
    hairlines come out at the nib's thinnest width whatever their direction."""
    width = tip["width_ratio"] * min(mask.shape)
    for stroke in strokes:
        nodes = [p for p in stroke["waypoints"] if p["pen"] == "down"]
        if len(nodes) < 2:
            continue
        xy = np.array([(p["x"], p["y"]) for p in nodes], float)
        yaw = np.array([p["angle_deg"] for p in nodes], float)
        if np.ptp(yaw) > 1.0:
            continue                                            # a turning stroke
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if s[-1] < 0.8 * width:
            continue
        core = xy[(s >= 0.15 * s[-1]) & (s <= 0.85 * s[-1])]     # the ends hook into other strokes
        if len(core) < 2:
            core = xy
        mid = core.mean(axis=0)
        direction = np.linalg.svd(core - mid)[2][0]
        across = (xy - mid) @ np.array([-direction[1], direction[0]])
        core_across = (core - mid) @ np.array([-direction[1], direction[0]])
        if np.abs(core_across).max() > 0.15 * width:
            continue                                            # not a straight line
        line = np.degrees(np.arctan2(direction[1], direction[0]))
        line = yaw[0] + (line - yaw[0] + 90) % 180 - 90         # the twin closest to the fitted angle
        if abs(line - yaw[0]) > HAIRLINE_DEG:
            continue                                            # drawn broad, not a hairline
        lo = reference - angle_range
        line = lo + (line - lo) % 180 if angle_range < 90 else line
        if not reference - angle_range - 1e-6 <= line <= reference + angle_range + 1e-6:
            continue
        along = (xy - mid) @ direction
        ends = mid + np.outer([along[0], along[-1]], direction)
        if np.abs(across[[0, -1]]).max() > 0.5 * width:        # ends far off the line: keep the hooks' reach
            continue
        stroke.clear()
        stroke.update(make_stroke("straight", ends, line))
    return strokes


def corner_splits(points, threshold, min_length):
    """Indices of the sharp corners (turn >= threshold deg) of a polyline, dropping
    any that would leave a part shorter than min_length px."""
    if threshold is None or len(points) < 3 or np.array_equal(points[0], points[-1]):
        return []
    vectors = np.diff(points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths < 1e-9):
        return []
    directions = vectors / lengths[:, None]
    turns = np.degrees(np.arccos(np.clip(np.sum(directions[1:] * directions[:-1], axis=1), -1, 1)))
    at = np.r_[0, np.cumsum(lengths)]
    cuts = []
    for index in np.argsort(-turns):                       # sharpest first
        if turns[index] < threshold:
            break
        vertex = index + 1
        bounds = sorted(cuts + [0, len(points) - 1, vertex])
        k = bounds.index(vertex)
        if min(at[vertex] - at[bounds[k - 1]], at[bounds[k + 1]] - at[vertex]) >= min_length:
            cuts.append(vertex)
    return sorted(cuts)


def optimize(mask, candidates, tip, angle, angle_range, overdraw, *,
             initial_ink=None, min_gain=0, split_corners=None, split_cost=0.3, care=None):
    """Fit each candidate path with one nib angle (+ shift, end extensions).
    split_corners (deg): also try the path cut at its sharp corners, every part with
    its own angle and its own run-out into the corner (a pen lift: thick and thin
    parts keep their widths, corners stay sharp); kept when it beats the whole path
    by split_cost x nib width^2 per extra stroke; with it, short kinks are first
    taken out of the paths (straighten). care: the ink worth covering (reach_mask)."""
    values = shape_values(mask, overdraw, care)
    polygon = tip_polygon(tip, mask.shape)
    width = tip["width_ratio"] * min(mask.shape)
    radius = np.linalg.norm(polygon, axis=1).max()
    translation = max(2, min(8, width / 2))
    extension = max(2, min(12, width))
    covered = np.zeros(mask.shape, bool) if initial_ink is None else initial_ink.copy()

    def fit_one(kind, points, covered):
        box, origin = patch_for(points, mask.shape, radius + 2 * translation + extension + 3)
        local = mask[box]
        existing = covered[box]
        params = np.zeros(5)
        steps = np.array([translation, translation, extension, extension, angle_range])
        limits = steps.copy()
        if len(points) < 2 or np.array_equal(points[0], points[-1]):
            steps[2:4] = 0
            directions = None
        else:
            directions = np.array([points[0] - points[1], points[-1] - points[-2]])
            directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-9)
            limits[2:4] = np.minimum(extension, np.linalg.norm(np.diff(points, axis=0), axis=1).sum() / 3)

        def trial(parameters):
            path = points + parameters[:2]
            if steps[2]:
                path[[0, -1]] += directions * parameters[2:4, None]
            yaw = angle + parameters[4]
            path -= polygon_at((0, 0), yaw, np.asarray(tip["offset_local_px"]))
            stroke = make_stroke(kind, path, yaw)
            ink = np.zeros(local.shape, np.uint8)
            draw_stroke(ink, stroke, polygon, origin=origin)
            pixels = ink.astype(bool)
            new = pixels & ~existing
            score = values[box][new].sum()
            return score, stroke, pixels

        best = trial(params)
        if angle_range:
            for yaw_delta in np.linspace(-angle_range, angle_range, 9):
                candidate = np.zeros(5)
                candidate[4] = yaw_delta
                result = trial(candidate)
                if result[0] > best[0]:
                    best, params = result, candidate
        midpoint_step = steps.copy()
        for scale in (1, 0.5, 0.25, 0.125):
            for index, step in enumerate(midpoint_step * scale):
                if step == 0:
                    continue
                baseline = params.copy()
                for sign in (-1, 1):
                    alternative = baseline.copy()
                    alternative[index] = np.clip(baseline[index] + sign * step, -limits[index], limits[index])
                    result = trial(alternative)
                    if result[0] > best[0]:
                        best, params = result, alternative
        return best[0], best[1], box, best[2]

    entries = []
    for kind, points in sorted(candidates, key=lambda entry: -np.linalg.norm(np.diff(entry[1], axis=0), axis=1).sum()):
        if split_corners is not None and kind == "angular":
            points = straighten(points, width, mask)
            kind = "straight" if len(points) == 2 else kind
        whole = fit_one(kind, points, covered)
        chosen = [whole]
        cuts = corner_splits(points, split_corners, 0.6 * width) if kind != "diamond" else []
        if cuts:
            def split_at(selected):
                trial_cover = covered.copy()
                parts = []
                for start, stop in zip([0] + selected, selected + [len(points) - 1]):
                    part = points[start:stop + 1]
                    fitted = fit_one("straight" if len(part) == 2 else "angular", part, trial_cover)
                    trial_cover[fitted[2]] |= fitted[3]
                    parts.append(fitted)
                return sum(p[0] for p in parts) - split_cost * width ** 2 * len(selected), parts
            # add the corner cuts one at a time while each pays for its extra stroke
            selected, best_value = [], whole[0]
            while True:
                trials = [(split_at(sorted(selected + [c])), c) for c in cuts if c not in selected]
                if not trials:
                    break
                (value, parts), cut = max(trials, key=lambda t: t[0][0])
                if value <= best_value:
                    break
                selected, best_value, chosen = sorted(selected + [cut]), value, parts
        for score, stroke, box, pixels in chosen:
            if score > min_gain:
                covered[box] |= pixels
                entries.append(stroke)
    return entries


def residual_candidates(missing, tip, tolerance):
    """Seed fill passes only where a meaningful cluster of ink is missing."""
    width = tip["width_ratio"] * min(missing.shape)
    labels, _ = ndimage.label(missing, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    useful = missing & (sizes[labels] >= max(5, width))
    return extract(useful, tip, tolerance)


def prune_strokes(mask, strokes, tip, overdraw, *, initial_ink=None, care=None, min_gain=0.0,
                  short_px=0.0, max_shared=1.0):
    """Remove strokes whose exclusive coverage contributes no net accuracy
    (or less than min_gain px of it). care: the ink worth covering (reach_mask).
    Also stamps (paths shorter than short_px) whose own ink other strokes already
    cover by more than max_shared: fillers that print as a separate dot."""
    values = shape_values(mask, overdraw, care)
    polygon = tip_polygon(tip, mask.shape)
    radius = np.linalg.norm(polygon, axis=1).max() + 2
    counts = np.zeros(mask.shape, np.int32) if initial_ink is None else initial_ink.astype(np.int32)
    footprints = []
    for stroke in strokes:
        points = np.array([(p["x"], p["y"]) for p in stroke["waypoints"]])
        box, origin = patch_for(points, mask.shape, radius)
        pixels = np.zeros(counts[box].shape, np.uint8)
        draw_stroke(pixels, stroke, polygon, origin=origin)
        footprint = pixels.astype(bool)
        counts[box][footprint] += 1
        footprints.append((box, footprint))

    keep = []
    for stroke, (box, footprint) in reversed(list(zip(strokes, footprints))):
        local_counts = counts[box]
        exclusive = footprint & (local_counts == 1)
        pts_ = np.array([(p["x"], p["y"]) for p in stroke["waypoints"]])
        stamp = np.hypot(*np.diff(pts_, axis=0).T).sum() < short_px if len(pts_) > 1 else True
        shared = 1.0 - exclusive.sum() / max(footprint.sum(), 1)
        if values[box][exclusive].sum() <= min_gain or (stamp and shared > max_shared):
            local_counts[footprint] -= 1
        else:
            keep.append(stroke)
    return keep[::-1]
