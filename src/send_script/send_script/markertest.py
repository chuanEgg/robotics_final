"""The marker test sheet (`draw markertest`): strokes that each measure one part of
the marker model (markerfit.py), drawn with the pen tip as the robot TCP
(the `draw turn` executor), in paper uv mm.

Nib angles: 'nib' is the nib AXIS on the paper (fonts.mark_width): a stroke running
along it is thick (the felt's long edge sweeps across), one running across it is a
hairline. Below, rel = stroke direction - nib axis: 0 thick, 90 hairline.

Sections (in drawing order):
  ref1     thick reference stroke, first (the pen has been idle) - depletion / dry start
  cross    4 hairline crosses at the corners: photo -> paper registration
  fan      13 strokes, rel 0, 15, ... 180: width vs nib angle -> felt long/thin, corner rounding
  speed    the thick stroke at 5, 10, 20, 30, 60, 80 mm/s: spread / darkness vs speed
  gap      pairs of parallel strokes, thick and hairline, white gaps 0.4 .. 2.0 mm (felt
           edge to felt edge): the narrowest gap the ink keeps open
  corner   V shapes, 30 / 60 / 90 / 120 deg between the legs, one nib angle
  arc      half circles with the nib turning along the tangent (thick), r 20 and 8:
           the swept model while turning, pooling at a high turn rate
  press    the thick stroke pressed 0.1, 0.3, 0.5 mm
  pause    the thick stroke after the pen was up 0, 10, 30, 60, 120 s: dry start
  ref2     the reference stroke again, last
All test strokes start at full speed (no slow start): the dry start is measured.
"""
import math

import numpy as np

from . import params as P

SPEED = 30.0                        # mm/s, every stroke unless the section varies it
FAN_REL = list(range(0, 181, 15))
SPEEDS = [5.0, 10.0, 20.0, 30.0, 60.0, 80.0]
GAPS = [0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
CORNERS = [30.0, 60.0, 90.0, 120.0]
ARC_R = [20.0, 8.0]
PRESS = [0.1, 0.3, 0.5]
PAUSES = [0.0, 10.0, 30.0, 60.0, 120.0]


def _line(p0, p1, rel, **kw):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    theta = math.degrees(math.atan2(d[1], d[0]))
    return dict(pts=np.array([p0, p1]), nibs=np.array([theta - rel] * 2), **kw)


def card(area=(10.0, 10.0, 235.0, 190.0)):
    """-> list of test strokes: {'pts' (n,2) uv mm, 'nibs' (n,) paper deg, 'section', 'value',
    'speed', 'press' (None: the default), 'pause_s', 'slow_start': False}."""
    u0, v0, u1, v1 = area
    out = []

    def add(section, value, piece, speed=SPEED, press=None, pause_s=0.0):
        piece.update(section=section, value=value, speed=speed, press=press, pause_s=pause_s, slow_start=False)
        out.append(piece)

    add('ref1', 0, _line((u0 + 10, v1 - 5), (u0 + 10, v1 - 35), 0))
    for k, (cu, cv) in enumerate([(u0 + 2, v1 + 0), (u1, v1 + 0), (u0 + 2, v0), (u1, v0)]):
        add('cross', k, _line((cu - 4, cv), (cu + 4, cv), 90))
        add('cross', k, _line((cu, cv + 4), (cu, cv - 4), 90))
    for k, rel in enumerate(FAN_REL):
        u = u0 + 25 + 10 * k
        add('fan', rel, _line((u, v1 - 5), (u, v1 - 30), rel))
    for k, sp in enumerate(SPEEDS):
        u = u0 + 160 + 10 * k
        add('speed', sp, _line((u, v1 - 5), (u, v1 - 35), 0), speed=sp)
    for k, g in enumerate(GAPS):                  # thick pairs: centres a felt width + the gap apart
        u = u0 + 70 + 15 * k
        c = P.NIB_W_THICK_MM + g
        add('gap_thick', g, _line((u, v1 - 45), (u, v1 - 70), 0))
        add('gap_thick', g, _line((u + c, v1 - 45), (u + c, v1 - 70), 0))
    for k, g in enumerate(GAPS):                  # hairline pairs
        u = u0 + 165 + 10 * k
        c = P.NIB_W_THIN_MM + g
        add('gap_thin', g, _line((u, v1 - 45), (u, v1 - 70), 90))
        add('gap_thin', g, _line((u + c, v1 - 45), (u + c, v1 - 70), 90))
    for k, a in enumerate(CORNERS):               # V: down-left leg then up-left leg, apex at the bottom
        cu, cv = u0 + 80 + 25 * k, v1 - 100
        h = math.radians(a / 2)
        top_l = (cu - 15 * math.sin(h), cv + 15 * math.cos(h))
        top_r = (cu + 15 * math.sin(h), cv + 15 * math.cos(h))
        d = np.subtract((cu, cv), top_l)
        nib = math.degrees(math.atan2(d[1], d[0]))           # thick along the first leg
        add('corner', a, dict(pts=np.array([top_l, (cu, cv), top_r]), nibs=np.array([nib] * 3)))
    for k, r in enumerate(ARC_R):                 # half circle (bump up), the nib along the tangent: thick
        cu, cv = u0 + 35, (v1 - 80, v1 - 110)[k]  # near the robot: the pen leans both ways round the arc
        n =max(4, int(math.ceil(math.pi * r / P.TURN_LINE_MM)))
        t = np.linspace(math.pi, 0.0, n + 1)      # left -> over the top -> right (clockwise)
        pts = np.c_[cu + r * np.cos(t), cv + r * np.sin(t)]
        tangent = np.degrees(t) - 90.0            # direction of travel
        add('arc', r, dict(pts=pts, nibs=np.unwrap(np.radians(tangent)) * 180 / math.pi))
    for k, pr in enumerate(PRESS):
        u = u0 + 10 + 11 * k
        add('press', pr, _line((u, v1 - 125), (u, v1 - 150), 0), press=pr)
    for k, ps in enumerate(PAUSES):
        u = u0 + 70 + 12 * k
        add('pause', ps, _line((u, v0 + 55), (u, v0 + 10), 0), pause_s=ps)
    add('ref2', 0, _line((u0 + 145, v0 + 50), (u0 + 145, v0 + 20), 0))
    return out


def spec(pieces):
    """JSON-able description of the card (for markerfit)."""
    return [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in pc.items()} for pc in pieces]


# ---- the lean test (`draw leantest`): landing + width vs the pen's rotation C --------------
LEAN_C0 = -45.0                     # twin A: C = LEAN_C0 + 15 k (k 0..11); twin B: + 180
LEAN_COLS = (30.0, 74.0, 118.0)     # cell centres, paper uv mm (every C reaches u <~ 140)
LEAN_ROWS = (167.0, 122.0, 77.0, 32.0)


def lean_card(yaw):
    """-> test strokes. Each cell is one nib axis n (paper deg) drawn with both twins
    (C and C + 180: the same felt face, the pen leaning the other way):
      a '+' drawn with the pen VERTICAL at the centre (8 mm arms): the local reference
      thick strokes along n (14 mm), A at +11 mm across n, B at -11 mm
      hairlines across n (14 mm), A at +15 mm along n, B at -15 mm
    The thick strokes give the landing across n, the hairlines the landing along n.
    yaw: the paper u axis in base (deg); C = yaw + n. Vertical strokes first (one tilt
    change), then a priming stroke, then the cells in C order (A, then B)."""
    out = []
    cells = []
    for k in range(12):
        cu, cv = LEAN_COLS[k % 3], LEAN_ROWS[k // 3]
        ca = LEAN_C0 + 15.0 * k
        cells.append((k, np.array([cu, cv]), ca, ca - yaw))
    for k, ctr, ca, n in cells:
        for a, b in (((-4, 0), (4, 0)), ((0, 4), (0, -4))):
            pc = _line(ctr + a, ctr + b, 90)
            pc.update(section='vcross', value=k, tilt=0.0, c=None)
            out.append(pc)
    prime = _line((152.0, 140.0), (152.0, 100.0), 0)   # right of the cells (still reachable there)
    prime.update(section='prime', value=0, c=None)
    out.append(prime)
    for twin, side in (('A', 1.0), ('B', -1.0)):
        for k, ctr, ca, n in cells:
            c = ca + (0.0 if twin == 'A' else 180.0)
            d = np.array([math.cos(math.radians(n)), math.sin(math.radians(n))])
            m = np.array([-d[1], d[0]])
            mid = ctr + side * 11.0 * m
            pc = _line(mid - 7 * d, mid + 7 * d, 0)
            pc.update(section='thick', value=k, twin=twin, c=c, n=n)
            out.append(pc)
            mid = ctr + side * 15.0 * d
            pc = _line(mid - 7 * m, mid + 7 * m, 90)
            pc.update(section='hair', value=k, twin=twin, c=c, n=n)
            out.append(pc)
    for pc in out:
        pc.setdefault('tilt', None)
        pc.update(speed=SPEED, press=P.XY_CROSS_PRESS_MM if pc['section'] == 'vcross' else None, pause_s=0.0)
    return out


def width_card(size):
    """Parallel 30 mm lines, hairline first, then a quarter turn to broad."""
    u, v = np.asarray(size) / 2
    if u < 24 or v < 20:
        raise ValueError('Need a 48 × 40 mm area on the sheet')
    return [_line((u - 15, v + dy), (u + 15, v + dy), rel)
            for dy, rel in ((10, 90), (-10, 0))]
