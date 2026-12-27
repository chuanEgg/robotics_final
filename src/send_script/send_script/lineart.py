"""Raster line art -> centre-line strokes with a thickness per stroke (no ROS).

ink mask -> Zhang-Suen thinning -> skeleton graph -> polylines (split at
junctions) -> width along each line from the distance transform. Used to draw
drawings where thick lines get the tilted (broad) pen and thin ones the
vertical pen.
"""
import math

import numpy as np

from . import params as P


def zhang_suen(mask):
    """Binary skeleton (uint8 0/1) of a 0/1 image."""
    img = (mask > 0).astype(np.uint8)
    img = np.pad(img, 1)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            c = img[1:-1, 1:-1]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(n.astype(np.int16) for n in nb)
            A = sum(((nb[k] == 0) & (nb[(k + 1) % 8] == 1)).astype(np.int16) for k in range(8))
            if step == 0:
                cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            rm = (c == 1) & (B >= 2) & (B <= 6) & (A == 1) & cond
            if rm.any():
                c[rm] = 0
                changed = True
    return img[1:-1, 1:-1]


_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_skeleton(sk):
    """Skeleton -> list of pixel polylines [(row, col), ...], split at junctions."""
    H, W = sk.shape
    pts = set(zip(*np.nonzero(sk)))

    def nbrs(p):
        r, c = p
        return [(r + dr, c + dc) for dr, dc in _NB if (r + dr, c + dc) in pts]

    deg = {p: len(nbrs(p)) for p in pts}
    nodes = {p for p, d in deg.items() if d != 2}
    used = set()                                   # undirected edges (pixel pairs)
    lines = []

    def walk(a, b):
        line = [a, b]
        used.add(frozenset((a, b)))
        prev, cur = a, b
        while cur not in nodes:
            nxt = [q for q in nbrs(cur) if q != prev and frozenset((cur, q)) not in used]
            if not nxt:
                break
            q = nxt[0]
            used.add(frozenset((cur, q)))
            line.append(q)
            prev, cur = cur, q
        return line

    for n in nodes:
        for q in nbrs(n):
            if frozenset((n, q)) not in used:
                lines.append(walk(n, q))
    # closed loops without nodes
    for p in list(pts):
        if deg[p] == 2 and not any(frozenset((p, q)) in used for q in nbrs(p)):
            q = nbrs(p)[0]
            nodes.add(p)
            lines.append(walk(p, q))
            nodes.discard(p)
    return lines


def prune_spurs(sk, max_len):
    """Remove side branches shorter than max_len px that end freely."""
    sk = sk.copy()
    for _ in range(2):
        lines = trace_skeleton(sk)
        pts = set(zip(*np.nonzero(sk)))

        def deg(p):
            r, c = p
            return sum((r + dr, c + dc) in pts for dr, dc in _NB)
        removed = False
        for ln in lines:
            if len(ln) >= max_len:
                continue
            d0, d1 = deg(ln[0]), deg(ln[-1])
            if (d0 == 1) != (d1 == 1):                 # one free end, one junction: a spur
                free_first = d0 == 1
                body = ln[:-1] if free_first else ln[1:]
                for r, c in body:
                    sk[r, c] = 0
                removed = True
        if not removed:
            break
    return sk


def clean_staircase(sk):
    """Remove redundant corner pixels of a skeleton (a pixel whose two
    perpendicular 4-neighbours are already joined diagonally), so every
    staircase step stops looking like a junction to trace_skeleton."""
    sk = (sk > 0).astype(np.uint8).copy()
    H, W = sk.shape
    pad = np.pad(sk, 1)
    for r, c in zip(*np.nonzero(sk)):
        R, C = r + 1, c + 1
        for (dr1, dc1), (dr2, dc2) in (((-1, 0), (0, 1)), ((0, 1), (1, 0)), ((1, 0), (0, -1)), ((0, -1), (-1, 0))):
            if pad[R + dr1, C + dc1] and pad[R + dr2, C + dc2]:
                # opposite side empty: p is only the corner of an L
                if not pad[R - dr1, C - dc1] and not pad[R - dr2, C - dc2] \
                        and not pad[R - dr1 - dr2, C - dc1 - dc2]:
                    pad[R, C] = 0
                    break
    return pad[1:-1, 1:-1]


def link_strokes(strokes, max_gap=2.5, max_turn_deg=50.0):
    """Join strokes whose ends meet (within max_gap px) and continue in about the
    same direction, so outlines broken at junctions become long strokes.
    Candidate joints are found once and accepted closest first (each end joins
    at most once, never into a loop), so it stays fast for thousands of pieces."""
    S = [np.asarray(s, float) for s in strokes if len(s) >= 2]
    if not S:
        return S

    def end_dir(s, at_end):
        k = min(5, len(s) - 1)
        v = (s[-1] - s[-1 - k]) if at_end else (s[0] - s[k])
        n = np.hypot(*v)
        return v / n if n > 0 else v
    cos_max = math.cos(math.radians(max_turn_deg))
    P = np.array([s[0] for s in S] + [s[-1] for s in S])          # end e: stroke e % n, 0=start 1=end
    D = np.array([end_dir(s, False) for s in S] + [end_dir(s, True) for s in S])
    n = len(S)
    cell = {}
    for e, p in enumerate(P):
        cell.setdefault((int(p[0] // max_gap), int(p[1] // max_gap)), []).append(e)
    cand = []
    for e, p in enumerate(P):
        gx, gy = int(p[0] // max_gap), int(p[1] // max_gap)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for f in cell.get((gx + dx, gy + dy), ()):
                    if f <= e or f % n == e % n:
                        continue
                    d = math.dist(p, P[f])
                    if d <= max_gap and -(D[e] @ D[f]) >= cos_max:
                        cand.append((d, e, f))
    cand.sort()
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    mate = {}
    for d, e, f in cand:
        if e in mate or f in mate:
            continue
        a, b = root(e % n), root(f % n)
        if a == b:
            continue
        parent[a] = b
        mate[e] = f
        mate[f] = e
    out = []
    seen = set()
    for i in range(n):
        if i in seen:
            continue
        # walk to one free end of this chain
        cur, at_start = i, True                    # entering stroke cur through its start
        e = cur                                    # the start end of stroke cur
        steps = 0
        while e in mate and steps <= n:
            f = mate[e]
            cur = f % n
            e = cur + n if f < n else cur          # leave through the other end of cur
            steps += 1
        # e is a free end of stroke cur: build the chain from there
        chain = []
        ent = e
        while True:
            s = S[cur]
            seen.add(cur)
            chain.append(s if ent == cur else s[::-1])
            ext = cur + n if ent == cur else cur  # other end
            if ext not in mate:
                break
            f = mate[ext]
            cur = f % n
            ent = f
        out.append(np.vstack(chain))
    return out


def extract(path, dark=None, min_area=None, max_size_px=None):
    """Image -> (strokes, widths_px, info). strokes: (N,2) arrays in pixels
    (x right, y down); widths_px: median ink width along each stroke."""
    import cv2
    dark = P.LINEART_DARK if dark is None else dark
    min_area = P.LINEART_MIN_AREA if min_area is None else min_area
    img = cv2.imread(path)
    if img is None:
        raise ValueError('cannot read %s' % path)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if max_size_px and max(g.shape) > max_size_px:
        k = max_size_px / max(g.shape)
        g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    ink = (g < dark).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros_like(ink)
    for i in range(1, n):
        if st[i, 4] >= min_area:
            keep[lab == i] = 1
    dist = cv2.distanceTransform(keep, cv2.DIST_L2, 3)
    sk = zhang_suen(keep)
    lines = trace_skeleton(sk)
    strokes, widths = [], []
    for ln in lines:
        if len(ln) < 2:
            continue
        a = np.array(ln, float)
        w = 2.0 * np.median([dist[r, c] for r, c in ln])
        strokes.append(np.stack([a[:, 1], a[:, 0]], 1))
        widths.append(float(w))
    return strokes, widths, {'size_px': [g.shape[1], g.shape[0]], 'ink_px': int(keep.sum())}


def join_short(strokes, widths, min_len_px):
    """Drop strokes shorter than min_len_px (skeleton spurs, specks)."""
    out_s, out_w = [], []
    for s, w in zip(strokes, widths):
        L = float(np.sum(np.hypot(*np.diff(s, axis=0).T)))
        if L >= min_len_px:
            out_s.append(s)
            out_w.append(w)
    return out_s, out_w


def _hatch(mask, spacing_px, angle_deg=90.0, min_len_px=4):
    """Parallel hatch lines (pixel polylines) clipped to mask; angle in image
    degrees (90 = vertical). Returns list of (2,2) arrays (x, y)."""
    H, W = mask.shape
    out = []
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), math.sin(a)])          # along the hatch
    nrm = np.array([-d[1], d[0]])
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    proj = corners @ nrm
    t_along = corners @ d
    for off in np.arange(proj.min(), proj.max(), spacing_px):
        s = np.arange(t_along.min(), t_along.max(), 0.5)
        pts = off * nrm + s[:, None] * d
        xi, yi = pts[:, 0].round().astype(int), pts[:, 1].round().astype(int)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        inside = np.zeros(len(s), bool)
        inside[ok] = mask[yi[ok], xi[ok]] > 0
        k = 0
        while k < len(s):
            if inside[k]:
                j = k
                while j < len(s) and inside[j]:
                    j += 1
                if (j - k) * 0.5 >= min_len_px:
                    out.append(np.array([pts[k], pts[j - 1]]))
                k = j
            else:
                k += 1
    return out


def panel(path, mm_per_px, solid_width_mm=None, stripe_density=None, thick_mm=None, min_len_mm=None,
          fill_spacing_mm=None, stripe_spacing_mm=None):
    """Manga-style panel -> (thin strokes, thick strokes, fill strokes), pixel
    polylines (x right, y down).
      solid areas (ink wider than solid_width_mm): outline -> thick, inside
        filled with hatch at fill_spacing_mm -> fill (broad pen)
      striped areas (dense thin ink): replaced by vertical hatch at
        stripe_spacing_mm -> thin
      other lines: centre lines, thick if wider than thick_mm, else thin."""
    import cv2
    solid_width_mm = solid_width_mm or P.LINEART_SOLID_MM
    stripe_density = stripe_density or P.LINEART_STRIPE_DENSITY
    thick_mm = thick_mm or P.LINEART_THICK_MM
    min_len_mm = min_len_mm or P.LINEART_MIN_LEN_MM
    fill_spacing_mm = fill_spacing_mm or P.LINEART_FILL_MM
    stripe_spacing_mm = stripe_spacing_mm or P.LINEART_STRIPE_MM
    img = cv2.imread(path)
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    ink = (g < P.LINEART_DARK).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for i in range(1, n):
        if st[i, 4] < P.LINEART_MIN_AREA:
            ink[lab == i] = 0
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    # solid areas: where the ink is wider than solid_width, grown back to their shape
    r = solid_width_mm / mm_per_px / 2
    core = (dist >= r).astype(np.uint8)
    k = int(2 * r + 1)
    solid = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) & ink
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(solid)
    for i in range(1, n2):
        if st2[i, 4] * mm_per_px ** 2 < 4.0:          # < 4 mm^2: just a thick spot
            solid[lab2 == i] = 0
    # centre lines of everything that is not a solid area
    rest = ink & (1 - solid)
    sk = prune_spurs(zhang_suen(rest), int(round(2.5 / mm_per_px)))
    pieces = []
    for ln in trace_skeleton(sk):
        if len(ln) < 2:
            continue
        a_ = np.array(ln, float)
        pieces.append(np.stack([a_[:, 1], a_[:, 0]], 1))
    cand = []
    for s_ in link_strokes(pieces, max_gap=max(2.5, 0.7 / mm_per_px)):
        ln = [(int(round(y)), int(round(x))) for x, y in s_]
        L = float(np.sum(np.hypot(*np.diff(s_, axis=0).T))) * mm_per_px
        if L < min_len_mm:
            continue
        w = 2.0 * np.median([dist[rr, cc] for rr, cc in ln]) * mm_per_px
        cand.append((L, w, s_))
    # thin out dense hatching: longest lines first; skip a line that runs mostly
    # within min_gap of lines already kept (the marker would merge them anyway)
    occ = np.zeros_like(ink)
    gap = max(1, int(round(P.LINEART_MIN_GAP_MM / mm_per_px)))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    thin, thick = [], []
    for L, w, s_ in sorted(cand, key=lambda t: -t[0]):
        q = s_.round().astype(int)
        covered = occ[q[:, 1].clip(0, occ.shape[0] - 1), q[:, 0].clip(0, occ.shape[1] - 1)].mean()
        if covered > 0.6:
            continue
        (thick if w >= thick_mm else thin).append(s_)
        line_img = np.zeros_like(ink)
        cv2.polylines(line_img, [q.reshape(-1, 1, 2).astype(np.int32)], False, 1, 1)
        occ |= cv2.dilate(line_img, disk)
    stripe = np.zeros_like(ink)
    # solid outlines (thick) + fill
    cnts, _ = cv2.findContours(solid, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for c in cnts:
        if cv2.arcLength(c, True) * mm_per_px < 6.0:
            continue
        p = c.reshape(-1, 2).astype(float)
        thick.append(np.vstack([p, p[:1]]))
    inner = cv2.erode(solid, np.ones((3, 3), np.uint8))
    fill = _hatch(inner, fill_spacing_mm / mm_per_px, 90.0, min_len_px=1.5 / mm_per_px)
    masks = {'solid': solid, 'stripe': stripe, 'rest': rest}
    return thin, thick, fill, masks
