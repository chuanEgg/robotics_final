"""Pen drawing planning (no ROS): source -> strokes on the paper -> robot moves.

Frames
  paper (u, v)  mm on the sheet. Origin = the touched point "o" (lower-left
                corner of the drawing area as you look at the drawing), u
                towards the touched point "x", v at +90 deg (right-handed seen
                from above, so drawings are not mirrored).
  base          robot base frame, mm. The paper surface is the plane
                z = a*x + b*y + c fitted through the touched TCP poses.

Baseline: the pen stays perpendicular to the sheet (A=-180, B=0) and the nib
orientation is fixed (C = PEN_C) for every stroke - plain centre-line tracing.
"""
import json
import math
import os
import time

import numpy as np

from . import params as P
from . import task, brush


# ----------------------------------------------------------------------------
# Built-in test patterns (mm, y up, centred on 0)
# ----------------------------------------------------------------------------
def _circle(r, n=180, cx=0.0, cy=0.0):
    t = np.linspace(0, 2 * math.pi, n + 1)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


def _pattern_square():
    s = 30.0
    return [np.array([[-s, -s], [s, -s], [s, s], [-s, s], [-s, -s]])]


def _pattern_circle():
    return [_circle(30.0)]


def _pattern_star():
    pts = []
    for k in range(11):
        r = 35.0 if k % 2 == 0 else 14.0
        a = math.pi / 2 + k * math.pi / 5
        pts.append((r * math.cos(a), r * math.sin(a)))
    return [np.array(pts)]


def _pattern_angles():
    """12 straight 40 mm strokes at 0, 15, ..., 165 deg on a 4x3 grid: with a
    fixed nib this shows stroke width vs stroke direction (the effect the
    tool-aware method is meant to control)."""
    out = []
    for k in range(12):
        col, row = k % 4, k // 4
        cx, cy = (col - 1.5) * 55.0, (1 - row) * 55.0
        a = math.radians(15.0 * k)
        d = np.array([math.cos(a), math.sin(a)]) * 20.0
        out.append(np.array([[cx, cy] - d, [cx, cy] + d]))
    return out


def _pattern_cross():
    """Small cross: check position / pen height with very little ink."""
    return [np.array([[-10.0, 0.0], [10.0, 0.0]]), np.array([[0.0, -10.0], [0.0, 10.0]])]


def _pattern_spiral():
    t = np.linspace(0, 6 * math.pi, 600)
    r = 3.0 + 32.0 * t / t[-1]
    return [np.stack([r * np.cos(t), r * np.sin(t)], 1)]


# ----------------------------------------------------------------------------
# Single-stroke lowercase font for `text:...` sources (units: x-height = 1,
# ascender 1.6, descender -0.6, y up). One centre line per stroke, as a pen
# draws it - outline fonts would trace every letter twice.
# ----------------------------------------------------------------------------
def _arc(cx, cy, rx, ry, a0, a1, n=48):
    t = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)


def _seq(*parts):
    return np.vstack([np.atleast_2d(np.asarray(p, float)) for p in parts])


_BOWL = _arc(0.3, 0.5, 0.3, 0.5, 0, 360)


def _glyphs():
    L = np.array
    g = {
        'a': (0.6, [_BOWL, L([[0.6, 1], [0.6, 0]])]),
        'b': (0.6, [L([[0, 1.6], [0, 0]]), _BOWL]),
        'c': (0.55, [_arc(0.3, 0.5, 0.3, 0.5, 40, 320)]),
        'd': (0.6, [_BOWL, L([[0.6, 1.6], [0.6, 0]])]),
        'e': (0.6, [_seq([[0, 0.5]], _arc(0.3, 0.5, 0.3, 0.5, 0, 320))]),
        'f': (0.5, [_seq(_arc(0.45, 1.35, 0.2, 0.25, 30, 180), [[0.25, 0]]), L([[0, 1], [0.5, 1]])]),
        'g': (0.6, [_BOWL, _seq([[0.6, 1], [0.6, -0.3]], _arc(0.3, -0.3, 0.3, 0.3, 0, -160))]),
        'h': (0.6, [L([[0, 1.6], [0, 0]]), _seq(_arc(0.3, 0.6, 0.3, 0.4, 180, 0), [[0.6, 0]])]),
        'i': (0.0, [L([[0, 1], [0, 0]]), L([[0, 1.4]])]),
        'j': (0.3, [_seq([[0.3, 1], [0.3, -0.3]], _arc(0.05, -0.3, 0.25, 0.3, 0, -160)), L([[0.3, 1.4]])]),
        'k': (0.55, [L([[0, 1.6], [0, 0]]), L([[0.55, 1], [0, 0.4]]), L([[0.18, 0.58], [0.55, 0]])]),
        'l': (0.0, [L([[0, 1.6], [0, 0]])]),
        'm': (1.0, [L([[0, 1], [0, 0]]), _seq(_arc(0.25, 0.6, 0.25, 0.4, 180, 0), [[0.5, 0]]),
                    _seq(_arc(0.75, 0.6, 0.25, 0.4, 180, 0), [[1.0, 0]])]),
        'n': (0.6, [L([[0, 1], [0, 0]]), _seq(_arc(0.3, 0.6, 0.3, 0.4, 180, 0), [[0.6, 0]])]),
        'o': (0.6, [_BOWL]),
        'p': (0.6, [L([[0, 1], [0, -0.6]]), _BOWL]),
        'q': (0.6, [_BOWL, L([[0.6, 1], [0.6, -0.6]])]),
        'r': (0.45, [L([[0, 1], [0, 0]]), _arc(0.35, 0.55, 0.35, 0.45, 180, 75)]),
        's': (0.55, [_seq(_arc(0.28, 0.75, 0.26, 0.25, 20, 270), _arc(0.28, 0.25, 0.27, 0.25, 90, -160))]),
        't': (0.45, [_seq([[0.15, 1.4], [0.15, 0.2]], _arc(0.35, 0.2, 0.2, 0.2, 180, 300)),
                     L([[0, 1], [0.45, 1]])]),
        'u': (0.6, [_seq([[0, 1]], _arc(0.3, 0.4, 0.3, 0.4, 180, 360), [[0.6, 1]]), L([[0.6, 1], [0.6, 0]])]),
        'v': (0.6, [L([[0, 1], [0.3, 0], [0.6, 1]])]),
        'w': (0.8, [L([[0, 1], [0.2, 0], [0.4, 0.8], [0.6, 0], [0.8, 1]])]),
        'x': (0.6, [L([[0, 1], [0.6, 0]]), L([[0.6, 1], [0, 0]])]),
        'y': (0.6, [L([[0, 1], [0.3, 0]]), L([[0.6, 1], [0.1, -0.6]])]),
        'z': (0.6, [L([[0, 1], [0.6, 1], [0, 0], [0.6, 0]])]),
        ' ': (0.5, []),
        '.': (0.0, [L([[0, 0]])]),
        '-': (0.5, [L([[0, 0.5], [0.5, 0.5]])]),
        '!': (0.0, [L([[0, 1.6], [0, 0.4]]), L([[0, 0]])]),
    }
    return g


def text_strokes(text, spacing=0.3):
    """Lowercase text -> strokes (x-height 1), left end of the baseline at 0."""
    g = _glyphs()
    out, x = [], 0.0
    for ch in text.lower():
        if ch not in g:
            raise ValueError('no glyph for %r (have a-z, space, . - !)' % ch)
        w, strokes = g[ch]
        out += [np.asarray(s, float) + [x, 0.0] for s in strokes]
        x += w + spacing
    return out


def _pattern_steps():
    """Staircase, 6 steps of 8 mm: right, up, right, up, ... (one stroke). With a
    fixed tilted nib along the 'right' direction the treads come out thick and
    the risers thin."""
    pts = [(0.0, 0.0)]
    for k in range(6):
        x, y = pts[-1]
        pts += [(x + 8.0, y), (x + 8.0, y + 8.0)]
    return [np.array(pts) - [24.0, 24.0]]


def _pattern_gothic_c():
    """Broad-pen 'C' as a calligrapher writes it (centre lines, mm, ~44 mm tall):
    1) one counter-clockwise sweep from the top right over the top, down the
       left side and round the bottom to the lower right;
    2) the beak serif: a short downward stroke at the top right.
    With a fixed nib (~105 deg) the left side comes out thick, top/bottom thin."""
    rx, ry = 17.0, 20.0
    th = np.radians(np.arange(48.0, 305.0 + 1e-9, 9.0))   # ~3 mm steps
    bowl = np.stack([rx * np.cos(th), ry * np.sin(th)], 1)
    beak = np.array([[12.0, 21.0], [12.0, 11.5]])
    return [bowl, beak]


def _pattern_gothic_v():
    """Broad-pen 'V' (centre lines, mm, ~44 mm tall), in a scribe's order:
    1) top-left flag + heavy left arm (one stroke, sharp corner);
    2) the thin right arm, top right down to the point;
    3) the small top-right serif.
    Needs the nib's thick direction at ~140 deg (pen edge rising at ~45 deg):
    the down-right arm runs nearly across the edge (thick), the up-right arm
    nearly along it (thin)."""
    return [np.array([[-21.0, 21.0], [-13.0, 21.0], [0.0, -21.0]]),
            np.array([[16.0, 21.0], [0.6, -20.0]]),
            np.array([[11.5, 21.0], [20.0, 21.0]])]


def _spiral(cx, cy, r0, r1, a0, a1, step):
    """Points of a spiral arc from angle a0 to a1 (deg), radius r0 -> r1, spaced ~step mm."""
    span = math.radians(abs(a1 - a0)) * max(r0, r1)
    n = max(2, int(math.ceil(span / step)) + 1)
    a = np.radians(np.linspace(a0, a1, n))
    r = np.linspace(r0, r1, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def _ellipse_arc(cx, cy, rx, ry, a0, a1, step):
    span = math.radians(abs(a1 - a0)) * max(rx, ry)
    n = max(2, int(math.ceil(span / step)) + 1)
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)


def _pattern_curly_s():
    """Flourished broad-pen 'S' as ONE stroke (centre line, mm, ~48 mm tall):
    a curl at the top right spiralling out, counter-clockwise over the top
    bowl, the diagonal spine, clockwise round the bottom bowl, and a curl
    spiralling in at the bottom left. Meant for a fixed nib at ~140 deg: the
    down-right spine comes out heavy, the turns thin."""
    curl_top = _spiral(5.6, 13.8, 2.8, 5.0, -300.0, 0.0, 1.8)          # ends at (10.6, 13.8) moving up
    top = _ellipse_arc(0.0, 11.0, 10.6, 10.0, 15.0, 225.0, 3.0)        # -> (-7.5, 3.9) moving down-right
    bot = _ellipse_arc(0.0, -11.0, 12.0, 10.5, 45.0, -200.0, 3.0)      # (8.5, -3.6) -> (-11.3, -7.4)
    curl_bot = _spiral(-6.3, -7.4, 5.0, 2.8, 180.0, -120.0, 1.8)      # spirals in, clockwise
    pts = [curl_top, top[1:], bot, curl_bot[1:]]
    return [np.vstack(pts)]


def _pattern_joel():
    """'Joel' in the Lombardic / uncial broad-pen style (centre lines, mm), each
    letter as a scribe writes it, for ONE fixed nib (~115 deg): thick stems and
    round sides, thin horizontals. J and l ~38 mm, o and e ~28 mm (x-height)."""
    st = 2.6
    out = []
    # J (x 0..18): stem + tail with an inward curl, then the hooked top flourish
    stem = np.array([[8.0, 38.0], [8.0, 30.0], [7.8, 20.0], [7.4, 10.0], [6.8, 3.0]])
    tail = _ellipse_arc(0.6, 1.5, 6.4, 9.0, -15.0, -175.0, st)            # sweeps down-left below the line
    curl = _spiral(-2.8, 0.2, 3.0, 4.5, 180.0, 0.0, st)[::-1]               # ...and turns up into a curl
    j_stem = np.vstack([stem, tail[1:], curl])
    out.append(j_stem)
    out.append(_spiral(12.5, 37.0, 4.5, 3.0, 170.0, -60.0, st))          # open hook over the top, down the right
    # o (x 24..50): left half then right half, both downwards
    ox = 37.0
    out.append(_ellipse_arc(ox, 14.0, 12.5, 14.0, 95.0, 265.0, st))
    out.append(_ellipse_arc(ox, 14.0, 12.5, 14.0, 85.0, -85.0, st))
    # e (x 56..80): bowl like a C, then the bar closing up into the top terminal
    ex = 68.0
    bowl = _ellipse_arc(ex, 14.0, 12.0, 14.0, 35.0, 320.0, st)
    out.append(bowl)
    top = bowl[0]
    bar = np.vstack([[[ex - 11.0, 14.0], [ex + 10.5, 14.0]],
                     _ellipse_arc(ex + 5.0, 18.5, 5.5, 4.5, -40.0, 50.0, st)[1:], [top]])
    out.append(bar)
    # l (x 86..98): entry serif, stem, foot curving up to the right
    lx = 89.0
    l_stroke = np.vstack([[[lx - 3.5, 35.0], [lx, 38.0], [lx, 26.0], [lx, 14.0], [lx, 5.0]],
                          _ellipse_arc(lx + 5.0, 5.0, 5.0, 5.0, 180.0, 300.0, st)[1:]])
    out.append(l_stroke)
    return [np.asarray(o, float) for o in out]


def _pattern_joel_gothic():
    """'JOEL' in blackletter (textura capitals) as a scribe writes it with a
    broad pen at a fixed angle (~130 deg thick direction): angular strokes,
    diamond heads/feet, heavy stems and down-right diagonals, hairline
    up-right connections. Centre lines in mm, cap height ~40."""
    A = np.array
    out = []
    # J (x 0..20): diamond head, heavy stem that bends into a hooked tail
    out.append(A([[2.0, 38.0], [6.0, 41.0], [10.0, 38.0]]))                       # head (up-right hair, down-right thick)
    out.append(A([[10.0, 38.0], [10.0, 6.0], [7.0, 1.0], [2.0, -2.0], [-2.0, 0.0], [-1.0, 4.0]]))   # stem + hooked tail
    # O (x 26..52): two broken bows
    out.append(A([[38.0, 41.0], [31.0, 36.0], [29.0, 30.0], [29.0, 10.0], [32.0, 3.0], [39.0, -1.0]]))  # left bow, down
    out.append(A([[38.0, 41.0], [45.0, 38.0], [48.0, 32.0], [48.0, 9.0], [45.0, 3.0], [39.0, -1.0]]))   # right bow, down
    # E (x 58..80): angular C bowl, tongue, top flag
    out.append(A([[77.0, 37.0], [70.0, 41.0], [63.0, 37.0], [61.0, 30.0], [61.0, 9.0], [64.0, 2.0],
                  [71.0, -1.0], [78.0, 3.0]]))
    out.append(A([[62.0, 21.0], [70.0, 23.0], [75.0, 19.0]]))                    # tongue
    out.append(A([[72.0, 40.0], [77.0, 37.0], [78.0, 31.0]]))                    # top flag
    # L (x 86..110): head flag, heavy stem, wavy foot
    out.append(A([[86.0, 37.0], [91.0, 41.0], [95.0, 38.0]]))                    # head
    out.append(A([[95.0, 38.0], [94.0, 30.0], [93.0, 8.0], [90.0, 1.0]]))       # stem
    out.append(A([[86.0, 1.0], [92.0, 4.0], [99.0, 0.0], [105.0, 3.0], [110.0, 0.0]]))   # foot
    return [np.asarray(o, float) for o in out]


# per-pattern stroke indices to draw with the pen vertical (thin) under
# --thin-strokes-vertical --keep-order; all other strokes are drawn tilted
PATTERN_THIN = {}


def _pattern_taipei101():
    """Taipei 101 at sunset as a simple line drawing (mm, ~185 mm tall), from
    the proportions of the reference photo (pixel coords x0.12 mm). Tower
    strokes first (drawn tilted: bold), then the background (pen vertical: thin)."""
    s = 0.12

    def P_(pts):
        a = np.asarray(pts, float)
        return np.stack([(a[:, 0] - 615.0) * s, (1790.0 - a[:, 1]) * s], 1)
    tower, bg = [], []
    tower.append(P_([[615, 252], [615, 392]]))                                     # spire
    tower.append(P_([[598, 392], [598, 430], [575, 442], [575, 555], [655, 555], [655, 442],
                     [633, 430], [633, 392], [598, 392]]))                       # crown
    tower.append(P_([[575, 555], [550, 600], [682, 600], [655, 555]]))           # crown base
    left, right = [[550, 600]], [[682, 600]]
    for k in range(8):                                                            # 8 flared sections
        yt, yb = 605 + 110 * k, 605 + 110 * k + 108
        left += [[508, yt], [519, yb]]
        right += [[724, yt], [713, yb]]
        tower.append(P_([[508, yt], [724, yt]]))                                  # section top edge
    left += [[519, 1482], [495, 1700], [490, 1790]]                               # tapering base
    right += [[713, 1482], [736, 1700], [741, 1790]]
    tower.append(P_(left))
    tower.append(P_(right))
    tower.append(P_([[519, 1482], [713, 1482]]))
    tower.append(P_([[615, 605], [615, 1790]]))                                   # centre corner seam
    bg.append(P_([[0, 1305], [150, 1300], [300, 1296], [420, 1300], [500, 1300]]))        # left ridge
    bg.append(P_([[730, 1268], [775, 1245], [860, 1232], [950, 1218], [1005, 1240],
                  [1085, 1270], [1197, 1300]]))                                   # right mountain
    bg.append(P_([[0, 1345], [485, 1345]]))                                       # city horizon
    bg.append(P_([[745, 1345], [1197, 1345]]))
    bg.append(P_([[205, 1790], [205, 1395], [335, 1395], [335, 1790]]))           # tall building left
    bg.append(P_([[45, 1790], [45, 1430], [130, 1430], [130, 1790]]))
    bg.append(P_([[820, 1790], [820, 1430], [862, 1430], [862, 1560]]))
    bg.append(P_([[748, 1790], [748, 1645], [845, 1645], [845, 1790]]))           # dark block in front
    bg.append(P_([[965, 1790], [965, 1500], [1085, 1500], [1085, 1790]]))
    out = tower + bg
    PATTERN_THIN['taipei101'] = set(range(len(tower), len(out)))
    return out


PATTERNS = {
    'steps': _pattern_steps,
    'taipei101': _pattern_taipei101,
    'joel-gothic': _pattern_joel_gothic,
    'joel': _pattern_joel,
    'curly-s': _pattern_curly_s,
    'gothic-v': _pattern_gothic_v,
    'gothic-c': _pattern_gothic_c,
    'square': _pattern_square,
    'circle': _pattern_circle,
    'star': _pattern_star,
    'angles': _pattern_angles,
    'cross': _pattern_cross,
    'spiral': _pattern_spiral,
}


def trace_image(path, dark=None, min_area_px=None, edge_drop=None):
    """Raster line art -> outline strokes (pixel units, y down).

    Dark pixels (grey < dark) are the ink. Every dark region is traced along
    its outline (thin lines give two outlines a fraction of a mm apart, which
    the marker merges; filled areas give their outline). Tiny specks and
    regions lying entirely in the left edge_drop fraction of the picture
    (shapes cut off by the frame) are dropped."""
    import cv2
    dark = P.TRACE_DARK if dark is None else dark
    min_area_px = P.TRACE_MIN_AREA_PX if min_area_px is None else min_area_px
    edge_drop = P.TRACE_EDGE_DROP if edge_drop is None else edge_drop
    img = cv2.imread(path)
    if img is None:
        raise ValueError('cannot read image %s' % path)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    m = (g < dark).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    W = m.shape[1]
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < min_area_px or x + w <= edge_drop * W:
            continue
        keep[lab == i] = 255
    cnts, _ = cv2.findContours(keep, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        if cv2.arcLength(c, True) < 20:
            continue
        p = c.reshape(-1, 2).astype(float)
        out.append(np.vstack([p, p[:1]]))
    return out, {'size_px': [int(m.shape[1]), int(m.shape[0])]}


def simple_outlines(path, height_px=240, blur=7, dark=120, min_area=40, heavy_px=2.0):
    """Very simple picture -> outlines: shrink, blur, threshold, trace the
    outlines of the dark shapes. -> (thin, heavy, (w, h)) in pixels (x right,
    y down); heavy = outlines of shapes at least ~2*heavy_px wide."""
    import cv2
    im = cv2.imread(path)
    if im is None:
        raise ValueError('cannot read %s' % path)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    w = int(round(g.shape[1] * height_px / g.shape[0]))
    g = cv2.resize(g, (w, height_px), interpolation=cv2.INTER_AREA)
    m = (cv2.GaussianBlur(g, (blur, blur), 0) < dark).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, 4] >= min_area:
            keep[lab == i] = 1
    dist = cv2.distanceTransform(keep, cv2.DIST_L2, 3)
    cnts, _ = cv2.findContours(keep, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    thin, heavy = [], []
    for c in cnts:
        if cv2.arcLength(c, True) < 12:
            continue
        c2 = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(float)
        mask = np.zeros_like(keep)
        cv2.drawContours(mask, [c], -1, 1, -1)
        is_heavy = mask.any() and dist[mask > 0].max() >= heavy_px
        (heavy if is_heavy else thin).append(np.vstack([c2, c2[:1]]))
    return thin, heavy, (w, height_px)


def load_source(src):
    """-> (strokes, info). Strokes are (N,2) arrays, y up. Patterns are in mm
    (real size); SVG is in user units (scaled to fit unless told otherwise)."""
    if src.startswith('text:'):
        return text_strokes(src[5:]), {'kind': 'text', 'name': 'text_' + src[5:], 'units': 'font'}
    if src.startswith('layout:'):
        return load_layout(src[7:])
    if src.startswith('pengpt:') or src.startswith('pengpt['):
        from . import pengpt
        return pengpt.strokes_for(src)
    if src in PATTERNS:
        return [np.asarray(s, float) for s in PATTERNS[src]()], {'kind': 'pattern', 'name': src,
                                                               'units': 'mm'}
    if not os.path.isfile(src):
        raise ValueError('%s: not a file and not a pattern (%s)' % (src, ', '.join(PATTERNS)))
    if os.path.splitext(src)[1].lower() in ('.png', '.jpg', '.jpeg', '.bmp'):
        strokes, info = trace_image(src)
        strokes = [s * [1.0, -1.0] for s in strokes]      # image y points down
        info.update(kind='image', name=os.path.splitext(os.path.basename(src))[0], units='px')
        return strokes, info
    from . import svgload
    strokes, info = svgload.load_svg(src)
    strokes = [s * [1.0, -1.0] for s in strokes]          # SVG y points down
    info.update(kind='svg', name=os.path.splitext(os.path.basename(src))[0], units='user')
    return strokes, info


def load_layout(name):
    """Text layout made with draw_ui (data/layouts/NAME.json) -> strokes already
    in paper mm (units 'paper') and groups of strokes drawn with one pen
    orientation: per text item its stroke count and rotation (the fixed nib
    turns with the letters); nib-faithful items ('faithful' style) give one
    group per chosen orientation, with 'orient' = {'tilt', 'nib' (paper deg)}."""
    from . import fonts as F
    lay = F.load_layout(name)
    pen = lay.get('pen', {})
    m = F.pen_model(pen)
    strokes, groups, faithful = [], [], False
    for it in lay.get('items', []):
        rot = float(it.get('rotate', 0.0))
        text = it.get('text', '') or os.path.basename(it.get('image', ''))
        if F.is_faithful(it):
            fa = F.item_faithful(it, pen)
            if any('nibs' in pc and np.ptp(pc['nibs']) > 0.5 for pc in fa['pieces']):
                raise ValueError('layout %s: the nib turns within strokes (pen nibfit_turns): draw it with '
                                 '`draw turn layout:%s`' % (name, name))
            if fa['pieces'] and all(pc.get('ordered') for pc in fa['pieces']):
                # written like a scribe (nibfit): keep the order and direction, one group per run
                # of pieces with the same pen orientation
                for pc in fa['pieces']:
                    o_ = {'tilt': float(pc['tilt']), 'nib': float(round(pc['nib_c'], 3))}
                    if groups and groups[-1].get('ordered') and groups[-1]['orient'] == o_ \
                            and groups[-1]['item'] == id(it):
                        groups[-1]['n'] += 1
                    else:
                        groups.append({'n': 1, 'rotate': rot, 'text': text, 'orient': o_, 'ordered': True,
                                       'item': id(it)})
                    strokes.append(np.asarray(pc['pts'], float))
                faithful = True
                continue
            by = {}
            for pc in fa['pieces']:
                by.setdefault((pc['tilt'], round(pc['nib_c'], 3)), []).append(np.asarray(pc['pts'], float))
            for (tilt, nib) in sorted(by, key=lambda k: (k[1], -k[0])):      # nib by nib: little turning
                ss = by[(tilt, nib)]
                groups.append({'n': len(ss), 'rotate': rot, 'text': text,
                               'orient': {'tilt': float(tilt), 'nib': float(nib)}})
                strokes += ss
            faithful = faithful or bool(fa['pieces'])
            continue
        ss = [s for s in F.item_strokes(it) if len(s)]
        if not ss:
            continue
        nib = (float(pen.get('nib_deg', 130.0)) + rot) % 180.0
        tilt = m['tilt'] if pen.get('mode') == 'nib' else 0.0
        groups.append({'n': len(ss), 'rotate': rot, 'text': text, 'orient': {'tilt': tilt, 'nib': nib}})
        strokes += ss
    base = os.path.splitext(os.path.basename(name))[0]
    return strokes, {'kind': 'layout', 'name': 'layout_' + base, 'units': 'paper', 'groups': groups,
                     'pen': pen, 'faithful': faithful}


def layout_pen(src):
    """The pen settings stored in a layout source ({} for other sources); with
    'faithful': True if any item is nib-faithful."""
    if not src or not src.startswith('layout:'):
        return {}
    from . import fonts as F
    lay = F.load_layout(src[7:])
    return dict(lay.get('pen', {}), faithful=any(F.is_faithful(it) for it in lay.get('items', [])))


# ----------------------------------------------------------------------------
# Polyline clean-up and ordering
# ----------------------------------------------------------------------------
def rdp(pts, tol):
    """Douglas-Peucker simplification (iterative)."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return pts
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        n = np.hypot(*ab)
        seg = pts[i + 1:j]
        if n < 1e-12:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / n
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return pts[keep]


def clean(pts, tol=P.PEN_TOL_MM, min_seg=P.PEN_MIN_SEG_MM):
    """Drop near-duplicate points, then simplify. A stroke shorter than
    min_seg becomes a single point (a dot)."""
    pts = np.asarray(pts, float)
    out = [pts[0]]
    for p in pts[1:]:
        if math.dist(p, out[-1]) >= min_seg:
            out.append(p)
    if len(out) > 1 and math.dist(pts[-1], out[-1]) > 1e-9:
        out[-1] = pts[-1]                                  # keep the exact end (closed shapes)
    return rdp(np.array(out), tol)


def length(pts):
    pts = np.asarray(pts)
    return float(np.sum(np.hypot(*np.diff(pts, axis=0).T))) if len(pts) > 1 else 0.0


def bbox(strokes):
    allp = np.vstack(strokes)
    return allp.min(0), allp.max(0)


def order_strokes(strokes, start=(0.0, 0.0)):
    """Greedy nearest neighbour on pen-up travel; open strokes may be reversed,
    closed ones are kept as they are."""
    left = list(range(len(strokes)))
    pos = np.asarray(start, float)
    out = []
    while left:
        best = None
        for i in left:
            s = strokes[i]
            closed = len(s) > 2 and math.dist(s[0], s[-1]) < 1e-6
            for rev in ((False,) if closed else (False, True)):
                d = math.dist(pos, s[-1] if rev else s[0])
                if best is None or d < best[0]:
                    best = (d, i, rev)
        _, i, rev = best
        s = strokes[i][::-1] if rev else strokes[i]
        out.append(s)
        pos = s[-1]
        left.remove(i)
    return out


def travel_length(strokes, start=(0.0, 0.0)):
    pos, t = np.asarray(start, float), 0.0
    for s in strokes:
        t += math.dist(pos, s[0])
        pos = s[-1]
    return t


# ----------------------------------------------------------------------------
# Paper
# ----------------------------------------------------------------------------
class Paper:
    def __init__(self, d, path=None):
        self.d = d
        self.path = path
        self.origin = np.array(d['origin_xy'], float)
        self.ex = np.array(d['ex'], float)
        self.ey = np.array(d['ey'], float)
        self.width = float(d['width'])
        self.height = float(d['height'])
        self.plane = [float(v) for v in d['plane']]       # z = a x + b y + c
        self.fake = bool(d.get('fake', False))
        # measured points' residuals to the plane: the surface bends through them
        sp = d.get('surface_pts') or []
        self.surface_pts = np.asarray(sp, float).reshape(-1, 3)
        self.press_extra = float(d.get('press_extra', 0.0))

    @classmethod
    def load(cls, path=None):
        path = path or P.data_path('paper.json')
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            return cls(json.load(f), path)

    @classmethod
    def default(cls):
        """Placeholder for previews before the paper is calibrated."""
        w, h = P.PEN_DEFAULT_PAPER_MM
        return cls({'origin_xy': [300.0, 150.0], 'ex': [1.0, 0.0], 'ey': [0.0, 1.0],
                    'width': w, 'height': h, 'plane': [0.0, 0.0, 150.0], 'fake': True})

    def to_base(self, uv):
        uv = np.asarray(uv, float)
        return self.origin + uv[..., :1] * self.ex + uv[..., 1:2] * self.ey

    def to_paper(self, xy):
        d = np.asarray(xy, float) - self.origin
        return np.stack([d @ self.ex, d @ self.ey], -1)

    def surface_z(self, x, y):
        a, b, c = self.plane
        base = a * x + b * y + c
        corner = self.d.get('corner_fit')
        if corner and len(self.surface_pts) == 4:
            # Use the original board frame even after a fresh sheet is located.
            ox, oy, ux, uy, vx, vy, k = corner
            u = (x-ox)*ux + (y-oy)*uy
            v = (x-ox)*vx + (y-oy)*vy
            return base + k * np.clip(u, -1, 1) * np.clip(v, -1, 1)
        return base + surface_correction(self.surface_pts, x, y)

    def corners_uv(self):
        return np.array([[0, 0], [self.width, 0], [self.width, self.height], [0, self.height]], float)


def surface_correction(pts, x, y, sigma=None, w0=None):
    """Smooth height correction at (x, y) from points [(x, y, residual), ...]:
    Gaussian-weighted mean of the residuals, pulled to 0 away from the points
    (w0 = weight of 'no correction'). Not exact at the points (the ladder
    readings themselves are +-0.1 mm), smooth everywhere."""
    if pts is None or len(pts) == 0:
        return 0.0
    sigma = P.SURFACE_SIGMA_MM if sigma is None else sigma
    w0 = P.SURFACE_W0 if w0 is None else w0
    xa, ya = np.asarray(x, float), np.asarray(y, float)       # scalars or arrays (surface_z is used on both)
    d2 = (xa[..., None] - pts[:, 0]) ** 2 + (ya[..., None] - pts[:, 1]) ** 2
    w = np.exp(-d2 / (2.0 * sigma * sigma))
    c = (w * pts[:, 2]).sum(axis=-1) / (w.sum(axis=-1) + w0)
    return float(c) if c.ndim == 0 else c


def surface_model(points):
    """points [(x, y, z)] -> (plane, residual points [(x, y, r)])."""
    R = np.asarray(points, float)
    A = np.c_[R[:, :2], np.ones(len(R))]
    pl, *_ = np.linalg.lstsq(A, R[:, 2], rcond=None)
    return [float(v) for v in pl], np.c_[R[:, :2], R[:, 2] - A @ pl]


def surface_predict(model, x, y):
    (a, b, c), rp = model
    return a * x + b * y + c + surface_correction(rp, x, y)


def surface_loo(points):
    """Leave-one-out: predict each point from all the others -> errors (measured - predicted)."""
    R = np.asarray(points, float)
    out = []
    for i in range(len(R)):
        m = surface_model(np.delete(R, i, axis=0))
        out.append(float(R[i, 2] - surface_predict(m, R[i, 0], R[i, 1])))
    return np.array(out)


def fit_paper(points, c_ref=None, flat_z=None):
    """points: {name: [x,y,z,a,b,c]} with at least 'o', 'x', 'y'. -> paper dict
    (see Paper). With flat_z the surface is the plane z = flat_z and the
    points' own Z is ignored (corners recorded hovering above the sheet);
    otherwise they must be touches and a plane is fitted through them."""
    c_ref = P.PEN_C if c_ref is None else c_ref
    for k in ('o', 'x', 'y'):
        if k not in points:
            raise ValueError('point %r missing (need o, x, y; have %s)' % (k, ', '.join(points) or '-'))
    bad = [k for k, p in points.items()
           if abs((p[5] - c_ref + 180) % 360 - 180) > P.PEN_C_TOL_DEG
           or abs((p[3] - P.PEN_A + 180) % 360 - 180) > 1.0 or abs(p[4] - P.PEN_B) > 1.0]
    if bad:
        raise ValueError('points %s were not recorded at the pen orientation (A,B,C) = '
                         '(%.0f, %.0f, %.1f): re-record them' % (bad, P.PEN_A, P.PEN_B, c_ref))
    names = list(points)
    xyz = np.array([points[k][:3] for k in names], float)
    A = np.c_[xyz[:, :2], np.ones(len(xyz))]
    plane, *_ = np.linalg.lstsq(A, xyz[:, 2], rcond=None)
    if len(xyz) == 3:
        plane = np.linalg.solve(A, xyz[:, 2])
    if flat_z is not None:
        plane = np.array([0.0, 0.0, float(flat_z)])
    resid = (xyz[:, 2] - A @ plane) if flat_z is None else np.zeros(len(xyz))
    tilt = math.degrees(math.atan(math.hypot(plane[0], plane[1])))
    o, x, y = (np.array(points[k][:2], float) for k in ('o', 'x', 'y'))
    w = float(np.hypot(*(x - o)))
    if w < 20:
        raise ValueError('o and x are only %.1f mm apart' % w)
    ex = (x - o) / w
    ey = np.array([-ex[1], ex[0]])
    h = float((y - o) @ ey)
    if h < 20:
        raise ValueError('y is %.1f mm from the o-x edge on the left-hand side: with o at the '
                         'lower-left corner, x must be lower-right and y upper-left' % h)
    skew = math.degrees(math.atan2((y - o) @ ex, h))
    out = {
        'note': 'pen-tip paper frame: TCP poses with the pen touching, A,B,C = %.0f,%.0f,%.1f'
                % (P.PEN_A, P.PEN_B, c_ref),
        'time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'origin_xy': o.tolist(), 'ex': ex.tolist(), 'ey': ey.tolist(),
        'width': w, 'height': h, 'plane': [float(v) for v in plane],
        'tilt_deg': tilt, 'skew_deg': skew,
        'resid_mm': {k: float(r) for k, r in zip(names, resid)},
        'c_deg': c_ref, 'points': points, 'flat_z': flat_z,
        'yaw_deg': math.degrees(math.atan2(ex[1], ex[0])),
    }
    return out


def paper_report(d):
    lines = ['paper %.1f x %.1f mm, u axis at %.1f deg in base, origin (%.1f, %.1f)'
             % (d['width'], d['height'], d['yaw_deg'], *d['origin_xy']),
             'surface z = %.5f x + %.5f y + %.2f  (tilt %.2f deg)' % (*d['plane'], d['tilt_deg']),
             'y point off the perpendicular by %.1f deg (only o-x direction and the plane are used)'
             % d['skew_deg']]
    if d.get('flat_z') is not None:
        lines.append('flat surface at Z %.2f (corner points recorded hovering; their Z is ignored)'
                     % d['flat_z'])
    else:
        lines += ['  %-4s z=%.2f  residual %+.2f mm' % (k, d['points'][k][2], r)
                  for k, r in d['resid_mm'].items()]
    warn = []
    if d['tilt_deg'] > P.PEN_MAX_TILT_DEG:
        warn.append('tilt %.1f deg > %.1f: a touch was probably not at the surface'
                    % (d['tilt_deg'], P.PEN_MAX_TILT_DEG))
    if d['resid_mm'] and max(abs(r) for r in d['resid_mm'].values()) > 0.5:
        warn.append('sheet is not flat to 0.5 mm (or a touch pressed in): add touches / flatten')
    return lines, warn


# ----------------------------------------------------------------------------
# Placement on the paper
# ----------------------------------------------------------------------------
def place(strokes, paper, size=None, scale=None, center=None, rotate_deg=0.0,
          margin=P.PEN_MARGIN_MM, real_size=False):
    """Scale / rotate / move strokes into paper (u, v) mm.

    scale: mm per source unit. size: largest side of the result in mm.
    real_size: keep source units as mm (patterns). Otherwise fit to the paper.
    """
    lo, hi = bbox(strokes)
    mid = (lo + hi) / 2
    a = math.radians(rotate_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    rot = [(s - mid) @ R.T for s in strokes]
    rlo, rhi = bbox(rot)
    ext = rhi - rlo
    avail = np.array([paper.width, paper.height]) - 2 * margin
    if scale is None:
        if size is not None:
            scale = size / max(ext.max(), 1e-9)
        elif real_size:
            scale = 1.0
        else:
            scale = float(np.min(avail / np.maximum(ext, 1e-9)))
    c = np.array(center if center is not None else (paper.width / 2, paper.height / 2), float)
    rmid = (rlo + rhi) / 2
    out = [(s - rmid) * scale + c for s in rot]
    lo2, hi2 = bbox(out)
    if (lo2 < margin - 1e-6).any() or (hi2 > np.array([paper.width, paper.height]) - margin + 1e-6).any():
        raise ValueError('drawing (%.0f x %.0f mm at u,v %.0f..%.0f, %.0f..%.0f) does not fit the '
                         '%.0f x %.0f mm paper with %.0f mm margin; use --size / --center'
                         % (*(hi2 - lo2), lo2[0], hi2[0], lo2[1], hi2[1], paper.width, paper.height, margin))
    return out, scale


def check_fits(strokes_uv, paper, margin=P.PEN_MARGIN_MM):
    """Raise ValueError if strokes (paper mm) leave the paper minus the margin."""
    lo, hi = bbox(strokes_uv)
    if (lo < margin - 1e-6).any() or (hi > np.array([paper.width, paper.height]) - margin + 1e-6).any():
        raise ValueError('drawing (u %.0f..%.0f, v %.0f..%.0f mm) leaves the %.0f x %.0f mm paper with %.0f mm '
                         'margin' % (lo[0], hi[0], lo[1], hi[1], paper.width, paper.height, margin))


def group_nibs(info, nib_letters):
    """Layout groups -> [(start, end, nib direction on the paper)]: the nib is
    given relative to the letters and turns with each item's rotation."""
    return [(g['start'], g['start'] + g['n'], (nib_letters + g['rotate']) % 180.0)
            for g in info.get('groups', []) if g['n']]


def prepare(src, paper, size=None, scale=None, center=None, rotate_deg=0.0, keep_order=False,
            max_strokes=None, simplify=True):
    """-> (strokes in paper mm, info). simplify=False keeps every point of
    curves (broad strokes need smoothly turning directions)."""
    strokes, info = load_source(src)
    if info['units'] == 'paper':                         # layout: already placed on the sheet
        if size is not None or scale is not None or center is not None or rotate_deg:
            raise ValueError('a layout is placed in draw_ui: drop --size / --scale / --center / --rotate')
        if not strokes:
            raise ValueError('%s has no text' % src)
        check_fits(strokes, paper)
        tol = P.PEN_TOL_MM if simplify else 0.0
        placed, groups, a, pos = [], [], 0, np.zeros(2)
        for g in info['groups']:
            grp = [clean(s, tol=tol) for s in strokes[a:a + g['n']]]
            a += g['n']
            if not keep_order and not g.get('ordered'):
                grp = order_strokes(grp, start=pos)
            if grp:
                pos = grp[-1][-1]
            groups.append(dict(g, start=len(placed), n=len(grp)))
            placed += grp
        info['groups'] = groups
        if max_strokes:
            placed = placed[:max_strokes]
        info.update(scale_mm_per_unit=1.0, n_strokes=len(placed), n_strokes_source=len(strokes))
        return placed, info
    strokes = [s for s in strokes if len(s)]
    if not strokes:
        raise ValueError('%s has no drawable elements' % src)
    placed, k = place(strokes, paper, size, scale, center, rotate_deg,
                      real_size=info['units'] == 'mm')
    placed = [clean(s, tol=P.PEN_TOL_MM if simplify else 0.0) for s in placed]
    n_raw = len(placed)
    if not keep_order:
        placed = order_strokes(placed, start=(0.0, 0.0))
    if max_strokes:
        placed = placed[:max_strokes]
    info.update(scale_mm_per_unit=k, n_strokes=len(placed), n_strokes_source=n_raw)
    return placed, info


# ----------------------------------------------------------------------------
# Motion plan
# ----------------------------------------------------------------------------
def pen_pose(x, y, z, c=None):
    return [float(x), float(y), float(z), P.PEN_A, P.PEN_B, float(P.PEN_C if c is None else c)]


def build_plan(strokes_uv, paper, c=None, press=P.PEN_PRESS_MM, draw_speed=P.PEN_DRAW_SPEED):
    """Per stroke: pen-up travel to the start, pen down, the stroke (blended),
    pen up. Each move is (pose, speed mm/s, blend mm)."""
    if not 0 <= press <= P.PEN_PRESS_MAX_MM:
        raise ValueError('press %.2f mm outside [0, %.1f]' % (press, P.PEN_PRESS_MAX_MM))
    plan = []
    for i, s in enumerate(strokes_uv):
        xy = paper.to_base(s)
        zs = paper.surface_z(xy[:, 0], xy[:, 1])
        down = [pen_pose(x, y, z - press, c) for (x, y), z in zip(xy, zs)]
        up0 = pen_pose(xy[0, 0], xy[0, 1], zs[0] + P.PEN_UP_DZ, c)
        up1 = pen_pose(xy[-1, 0], xy[-1, 1], zs[-1] + P.PEN_UP_DZ, c)
        moves = [(up0, P.PEN_UP_SPEED, 0), (down[0], P.PEN_PLUNGE_SPEED, 0)]
        for j, p in enumerate(down[1:], 1):
            moves.append((p, draw_speed, _blend_at(xy, j)))
        moves.append((up1, P.PEN_PLUNGE_SPEED, 0))
        plan.append({'i': i, 'uv': s, 'moves': moves, 'len_mm': length(s)})
    return plan


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _blend_at(pts, j, blend=P.PEN_BLEND_MM):
    """Blend radius for the vertex pts[j]: 0 unless both neighbouring segments
    are at least 2.5x the radius (overlapping blends make the TM controller
    reject the motion: 'Motion assigned is invalid', error 9)."""
    if j <= 0 or j >= len(pts) - 1 or blend <= 0:
        return 0
    a = math.dist(pts[j - 1][:2], pts[j][:2])
    b = math.dist(pts[j][:2], pts[j + 1][:2])
    return blend if min(a, b) >= 2.5 * blend else 0


def _densify(pts, step):
    out = [pts[0]]
    for p, q in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(math.dist(p, q) / step)))
        for k in range(1, n + 1):
            out.append(p + (q - p) * k / n)
    return np.array(out)


def _avoided(c):
    """Nib orientations (C, deg) where the tilted pose stopped the robot (error 9)."""
    c = c % 360.0
    return any(lo <= c <= hi for lo, hi in P.BROAD_AVOID_C)


def build_broad_plan(strokes_uv, paper, tilt, lean_rel, dz, press=P.PEN_PRESS_MM,
                     draw_speed=P.PEN_DRAW_SPEED, max_turn=P.BROAD_MAX_TURN_DEG):
    """Tool-aware 'broad' strokes: the nib axis (C) follows the stroke direction
    and the pen leans `tilt` deg towards nib + lean_rel, turning about the tip,
    so the flat side of the chisel lies on the paper along the whole stroke.

    - curves are resampled to BROAD_STEP_MM so the nib turns a little per point
    - strokes are split where they bend more than max_turn, and where the nib
      would turn beyond +-180 deg from PEN_C (joint 6); between pieces the pen
      lifts BROAD_SAFE_DZ and re-orients there (a tilted re-orientation can dip
      the tip by up to L(1-cos tilt))
    - the nib axis may point either way along the stroke (C or C+180); each
      piece starts with the choice that leans the pen towards the robot (reach)
    dz: nib-calibration height correction for (tilt, lean_rel)."""
    from . import toolmodel as T
    if not 0 <= press <= P.PEN_PRESS_MAX_MM:
        raise ValueError('press %.2f mm outside [0, %.1f]' % (press, P.PEN_PRESS_MAX_MM))
    model = brush.load() if lean_rel == P.BROAD_LEAN else {}
    lo_c, hi_c = P.PEN_C - 180.0, P.PEN_C + 180.0
    plan = []
    c_last = P.PEN_C
    for i, s in enumerate(strokes_uv):
        if len(s) < 2:
            continue
        xy = _densify(paper.to_base(s), P.BROAD_STEP_MM)
        seg = np.diff(xy, axis=0)
        keep = np.hypot(*seg.T) > 1e-6
        xy = np.vstack([xy[:1], xy[1:][keep]])
        seg = np.diff(xy, axis=0)
        if len(seg) == 0:
            continue
        th = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))
        # split at sharp bends (directions mod 180)
        cuts = [0] + [k for k in range(1, len(th)) if abs(_wrap180(2 * (th[k] - th[k - 1])) / 2) > max_turn] \
            + [len(th)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            dirs = th[a:b]
            vdir = np.concatenate([dirs[:1], [dirs[k - 1] + _wrap180(dirs[k] - dirs[k - 1]) / 2
                                              for k in range(1, len(dirs))], dirs[-1:]])
            k0 = 0
            while k0 < len(vdir) - 1:
                # first vertex: the in-range orientation closest to the previous piece's
                # (least turning); the other one only if the closest is out of reach
                x0, y0 = xy[a + k0]
                cand = [vdir[k0] + 180.0 * n for n in range(-4, 5)
                        if lo_c <= vdir[k0] + 180.0 * n <= hi_c and not _avoided(vdir[k0] + 180.0 * n)]
                if not cand:
                    raise ValueError('stroke %d: no allowed nib orientation for direction %.0f deg' % (i, vdir[k0]))
                cand.sort(key=lambda v: abs(v - c_last))

                def reach_ok(v, x0=x0, y0=y0):
                    tcp = T.tcp_pose([x0, y0, paper.surface_z(x0, y0)], T.tilted_R(tilt, v + lean_rel, v))
                    return task.reachable(tcp[0], tcp[1])[0]
                c = next((v for v in cand if reach_ok(v)), cand[0])
                cs = [c]
                k = k0 + 1
                while k < len(vdir):
                    c2 = min((vdir[k] + 180.0 * n for n in range(-4, 5)), key=lambda v: abs(v - cs[-1]))
                    if not lo_c <= c2 <= hi_c or _avoided(c2):
                        break                       # joint-6 range / avoided pose: end the piece here
                    cs.append(c2)
                    k += 1
                pts = xy[a + k0:a + k0 + len(cs)]
                used = len(cs)
                if max(cs) - min(cs) < 0.5:                 # nib does not turn: one straight Line
                    pts = pts[[0, -1]]
                    cs = [cs[0], cs[-1]]

                def pose(j, off, pts=pts, cs=cs):
                    R = T.tilted_R(tilt, cs[j] + lean_rel, cs[j])
                    x, y = pts[j]
                    return T.tcp_pose([x, y, paper.surface_z(x, y) + off], R)

                n = len(pts)
                moves = [(pose(0, P.BROAD_SAFE_DZ), P.PEN_UP_SPEED, 0),
                         (pose(0, P.PEN_UP_DZ), P.PEN_UP_SPEED, 0),
                         (pose(0, brush.contact(model, tilt, cs[0], dz) - press), P.PEN_PLUNGE_SPEED, 0)]
                for j in range(1, n):
                    moves.append((pose(j, brush.contact(model, tilt, cs[j], dz) - press), draw_speed, _blend_at(pts, j)))
                moves += [(pose(n - 1, P.PEN_UP_DZ), P.PEN_PLUNGE_SPEED, 0),
                          (pose(n - 1, P.BROAD_SAFE_DZ), P.PEN_UP_SPEED, 0)]
                if n >= 2:
                    plan.append({'i': len(plan), 'uv': paper.to_paper(pts), 'moves': moves,
                                 'len_mm': length(pts), 'c_range': [min(cs), max(cs)]})
                c_last = cs[-1]
                k0 = k0 + used - 1                  # next piece starts where this one ended
    return plan


def stroke_is_thick(s, paper, nib_dir_paper):
    """Thick (drawn tilted) unless it is a small stroke (< THIN_STROKE_MAX_MM) or
    at least THIN_STROKE_ACROSS_SHARE of its length runs clearly across the nib
    (|cos| to the thick direction < 0.5). Round strokes count as thick."""
    xy = paper.to_base(np.asarray(s, float))
    seg = np.diff(xy, axis=0)
    L = np.hypot(*seg.T)
    if L.sum() <= 0:
        return False
    yaw = math.degrees(math.atan2(paper.ex[1], paper.ex[0]))
    th = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))
    w = np.abs(np.cos(np.radians(th - (yaw + nib_dir_paper))))
    if L.sum() < P.THIN_STROKE_MAX_MM:
        return False
    across = float(L[w < 0.5].sum() / L.sum())        # share of the stroke running clearly across the nib
    return across < P.THIN_STROKE_ACROSS_SHARE


_TILT_CORR = {}


def tilt_shift(c_deg, tilt):
    """Measured landing error (base XY, mm) of the tilted pen at TCP Euler C =
    c_deg: t + R(C) d from data/tilt_correction.json (zero if absent / vertical)."""
    if tilt <= 0:
        return np.zeros(2)
    path = P.data_path(P.TILT_CORRECTION_FILE)
    mt = os.path.getmtime(path) if os.path.isfile(path) else None
    if _TILT_CORR.get('mtime') != mt:
        _TILT_CORR.clear()
        _TILT_CORR['mtime'] = mt
        if mt is not None:
            with open(path) as f:
                _TILT_CORR.update(json.load(f))
    if 'd_base' not in _TILT_CORR or abs(_TILT_CORR.get('tilt', tilt) - tilt) > 1e-6:
        return np.zeros(2)
    a = math.radians(c_deg)
    d = np.asarray(_TILT_CORR['d_base'], float)
    return np.asarray(_TILT_CORR['t_base'], float) + np.array([math.cos(a) * d[0] - math.sin(a) * d[1],
                                                              math.sin(a) * d[0] + math.cos(a) * d[1]])


def build_fixed_nib_plan(strokes_uv, paper, tilt, lean_rel, dz, nib_dir_paper, press=P.PEN_PRESS_MM,
                         draw_speed=P.PEN_DRAW_SPEED, landing_fix=True):
    """Tilted pen with a FIXED orientation for the whole drawing: nib axis along
    paper direction nib_dir_paper (deg, u axis = 0), leaning tilt deg towards
    nib + lean_rel. Strokes along the nib are thick, across it thin. The
    orientation never changes, so corners can be drawn with the pen down."""
    from . import toolmodel as T
    yaw = math.degrees(math.atan2(paper.ex[1], paper.ex[0]))
    c0 = yaw + nib_dir_paper
    # nib axis has no front/back: use the C (mod 180) closest to PEN_C
    c = min((c0 + 180.0 * n for n in range(-4, 5)), key=lambda v: abs(v - P.PEN_C))
    R = T.tilted_R(tilt, c + lean_rel, c)
    if tilt and lean_rel == P.BROAD_LEAN:
        dz = brush.contact(brush.load(), tilt, c, dz)
    plan = []
    for i, s in enumerate(strokes_uv):
        xy = paper.to_base(s)

        def pose(k, off):
            x, y = xy[k]
            ps = T.tcp_pose([x, y, paper.surface_z(x, y) + off], R)
            sh = tilt_shift(ps[5], tilt) if landing_fix else np.zeros(2)   # measured tilted-tip landing error
            return [ps[0] - sh[0], ps[1] - sh[1]] + ps[2:]
        n = len(xy)
        moves = [(pose(0, P.BROAD_SAFE_DZ), P.PEN_UP_SPEED, 0), (pose(0, P.PEN_UP_DZ), P.PEN_UP_SPEED, 0),
                 (pose(0, dz - press), P.PEN_PLUNGE_SPEED, 0)]
        for k in range(1, n):
            # crisp corners, smooth sweeps: blend only where the path turns gently
            turn = 0.0
            if 0 < k < n - 1:
                d1, d2 = xy[k] - xy[k - 1], xy[k + 1] - xy[k]
                turn = abs(math.degrees(math.atan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2)))
            moves.append((pose(k, dz - press), draw_speed, _blend_at(xy, k) if turn < 50.0 else 0))
        moves += [(pose(n - 1, P.PEN_UP_DZ), P.PEN_PLUNGE_SPEED, 0),
                  (pose(n - 1, P.BROAD_SAFE_DZ), P.PEN_UP_SPEED, 0)]
        plan.append({'i': i, 'uv': s, 'moves': moves, 'len_mm': length(s), 'c': c})
    return plan


def build_thin_vertical_plan(strokes_uv, paper, nib_dir_paper, tilt_max, lean_rel, dz_of_tilt,
                             press_tilted, press_vertical, draw_speed=P.PEN_DRAW_SPEED,
                             step=P.THINV_STEP_MM, min_run=P.THINV_MIN_RUN):
    """Fixed nib rotation; thick sections (stroke along the nib direction) drawn
    with the pen tilted tilt_max, thin sections with the pen vertical.

    The orientation NEVER changes with the pen on the paper: the TM controller
    does not keep rotation and translation in step, so the tip swings across the
    paper (and, tilted -> vertical, can drop up to L(1-cos tilt) ~ 14 mm). At
    each change the pen lifts BROAD_SAFE_DZ, re-orients up there and comes down
    one point before the previous section ended (overlap)."""
    from . import toolmodel as T
    yaw = math.degrees(math.atan2(paper.ex[1], paper.ex[0]))
    c = min((yaw + nib_dir_paper + 180.0 * n for n in range(-4, 5)), key=lambda v: abs(v - P.PEN_C))
    model = brush.load() if lean_rel == P.BROAD_LEAN else {}
    thick_dir = yaw + nib_dir_paper
    plan = []
    for i, s in enumerate(strokes_uv):
        if len(s) < 2:
            continue
        xy = _densify(paper.to_base(s), step)
        seg = np.diff(xy, axis=0)
        keep = np.hypot(*seg.T) > 1e-6
        xy = np.vstack([xy[:1], xy[1:][keep]])
        seg = np.diff(xy, axis=0)
        th = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))
        # classify each segment: thick if it runs within 45 deg of the nib direction
        thick = np.abs(np.cos(np.radians(th - thick_dir))) >= math.cos(math.radians(45.0))
        # merge runs shorter than min_run segments into their neighbours
        changed = True
        while changed:
            changed = False
            runs, k0 = [], 0
            for k in range(1, len(thick) + 1):
                if k == len(thick) or thick[k] != thick[k0]:
                    runs.append((k0, k))
                    k0 = k
            if len(runs) > 1:
                for (r0, r1) in runs:
                    if r1 - r0 < min_run:
                        thick[r0:r1] = not thick[r0]
                        changed = True
                        break
        runs, k0 = [], 0
        for k in range(1, len(thick) + 1):
            if k == len(thick) or thick[k] != thick[k0]:
                runs.append((k0, k, bool(thick[k0])))
                k0 = k
        for j, (r0, r1, is_thick) in enumerate(runs):
            p0 = max(0, r0 - 1) if j > 0 else 0              # overlap the previous section by one point
            pts = xy[p0:r1 + 1]
            t = tilt_max if is_thick else 0.0
            R = T.tilted_R(t, c + lean_rel, c)
            press = press_tilted if is_thick else press_vertical
            dz = brush.contact(model, t, c, dz_of_tilt(t))

            def pose(k, off, pts=pts, R=R):
                x, y = pts[k]
                return T.tcp_pose([x, y, paper.surface_z(x, y) + off], R)
            n = len(pts)
            moves = [(pose(0, P.BROAD_SAFE_DZ), P.PEN_UP_SPEED, 0), (pose(0, P.PEN_UP_DZ), P.PEN_UP_SPEED, 0),
                     (pose(0, dz - press), P.PEN_PLUNGE_SPEED, 0)]
            for k in range(1, n):
                moves.append((pose(k, dz - press), draw_speed, _blend_at(pts, k)))
            moves += [(pose(n - 1, P.PEN_UP_DZ), P.PEN_PLUNGE_SPEED, 0),
                      (pose(n - 1, P.BROAD_SAFE_DZ), P.PEN_UP_SPEED, 0)]
            plan.append({'i': len(plan), 'uv': paper.to_paper(pts), 'moves': moves, 'len_mm': length(pts),
                         'c': c, 'tilt': t, 'letter_stroke': i})
    return plan


def move_time(moves, start_pose):
    """Rough duration of a move list (s): distance / speed plus an
    acceleration allowance at every full stop (blend 0)."""
    t, prev = 0.0, start_pose
    for pose, v, blend in moves:
        t += math.dist(prev[:3], pose[:3]) / max(v, 1e-6)
        if blend == 0:
            t += 2 * P.PEN_ACCEL_MS / 1000.0
        prev = pose
    return t


def check_plan(plan, paper):
    """Raise ValueError if any pose is outside the allowed workspace."""
    if paper.fake:
        return
    from . import toolmodel as T
    for st in plan:
        for pose, _, _ in st['moves']:
            tip = T.tip_from_tcp(pose)                     # vertical-equivalent tip height
            if tip[2] < paper.surface_z(tip[0], tip[1]) - P.PEN_PRESS_MAX_MM - P.TILT_TIP_MARGIN_MM:
                raise ValueError('stroke %d: tip %.1f mm below the paper (limit %.1f)' % (
                    st['i'], paper.surface_z(tip[0], tip[1]) - tip[2], P.PEN_PRESS_MAX_MM + P.TILT_TIP_MARGIN_MM))
            ok, why = task.reachable(pose[0], pose[1])
            if not ok:
                raise ValueError('stroke %d point (%.1f, %.1f): %s' % (st['i'], pose[0], pose[1], why))
            if pose[2] < P.Z_MIN:
                raise ValueError('stroke %d: Z %.1f below Z_MIN %.1f' % (st['i'], pose[2], P.Z_MIN))
            vertical = abs(abs(pose[3]) - 180.0) < 0.01 and abs(pose[4]) < 0.01
            if vertical and pose[2] < paper.surface_z(pose[0], pose[1]) - P.PEN_PRESS_MAX_MM - 1e-6:
                raise ValueError('stroke %d: more than %.1f mm below the paper' % (st['i'], P.PEN_PRESS_MAX_MM))


def plan_summary(plan, paper):
    down = sum(st['len_mm'] for st in plan)
    travel = travel_length([st['uv'] for st in plan], start=(0.0, 0.0))
    n_moves = sum(len(st['moves']) for st in plan)
    pose = plan[0]['moves'][0][0] if plan else None
    t = 0.0
    for st in plan:
        t += move_time(st['moves'], pose)
        pose = st['moves'][-1][0]
    return {'strokes': len(plan), 'pen_down_mm': down, 'pen_up_mm': travel,
            'line_commands': n_moves, 'est_time_s': t}


def plan_json(plan, paper, info, summary, opts=None):
    return {
        'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'source': info, 'summary': summary,
        'options': opts or {}, 'paper': paper.d,
        'baseline': {'A': P.PEN_A, 'B': P.PEN_B, 'C': plan[0]['moves'][0][0][5] if plan else P.PEN_C,
                     'press_mm': P.PEN_PRESS_MM},
        'strokes_uv': [np.round(st['uv'], 3).tolist() for st in plan],
        'moves': [[[round(v, 3) for v in pose] + [spd, bl] for pose, spd, bl in st['moves']]
                  for st in plan],
    }


# ----------------------------------------------------------------------------
# Preview image
# ----------------------------------------------------------------------------
def render_preview(strokes_uv, paper, path, px_per_mm=3.0, title=''):
    import cv2
    pad = 15
    W = int(paper.width * px_per_mm) + 2 * pad
    H = int(paper.height * px_per_mm) + 2 * pad + 30
    img = np.full((H, W, 3), 235, np.uint8)

    def px(uv):
        uv = np.asarray(uv, float)
        return np.stack([pad + uv[..., 0] * px_per_mm,
                         pad + (paper.height - uv[..., 1]) * px_per_mm], -1).round().astype(np.int32)

    cv2.rectangle(img, tuple(px((0, paper.height))), tuple(px((paper.width, 0))), (255, 255, 255), -1)
    m = P.PEN_MARGIN_MM
    cv2.rectangle(img, tuple(px((m, paper.height - m))), tuple(px((paper.width - m, m))),
                  (215, 215, 215), 1)
    cv2.putText(img, 'o', tuple(px((0, 0)) + [-12, 12]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 160), 1)
    cv2.putText(img, 'x', tuple(px((paper.width, 0)) + [4, 12]), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 0, 160), 1)
    cv2.putText(img, 'y', tuple(px((0, paper.height)) + [-12, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 0, 160), 1)
    pos = np.zeros(2)
    for s in strokes_uv:                                   # pen-up travel
        a, b = px(pos), px(s[0])
        n = max(1, int(np.hypot(*(b - a)) // 6))
        for k in range(0, n, 2):
            p0 = a + (b - a) * k / n
            p1 = a + (b - a) * min(k + 1, n) / n
            cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), (120, 120, 255), 1)
        pos = s[-1]
    for s in strokes_uv:
        q = px(s)
        if len(q) == 1:
            cv2.circle(img, tuple(q[0]), 2, (0, 0, 0), -1)
        else:
            cv2.polylines(img, [q.reshape(-1, 1, 2)], False, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(q[0]), 3, (0, 170, 0), -1)
    cv2.putText(img, title, (pad, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
    return path
