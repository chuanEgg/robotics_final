"""Minimal SVG -> polylines loader (no third-party packages).

Supports <path> (M L H V C S Q T A Z, absolute and relative), <line>,
<polyline>, <polygon>, <rect> (no rounded corners), <circle>, <ellipse>,
nested <g>/<svg> with `transform` (matrix, translate, scale, rotate, skewX,
skewY). <defs>, <clipPath>, <mask>, <symbol>, <text>, <use> are ignored.

Fill is ignored: every element is drawn as its outline (centre line), which
is what a pen-tip tracer does. Output is in SVG user units, y pointing DOWN.
"""
import math
import re
import xml.etree.ElementTree as ET

import numpy as np

SKIP_TAGS = {'defs', 'clipPath', 'mask', 'symbol', 'text', 'style', 'metadata',
             'title', 'desc', 'marker', 'pattern', 'linearGradient', 'radialGradient',
             'use', 'image', 'foreignObject'}

_NUM = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def _tag(el):
    return el.tag.split('}')[-1]


# ----------------------------------------------------------------------------
# Transforms (3x3 affine matrices)
# ----------------------------------------------------------------------------
def parse_transform(text):
    m = np.eye(3)
    if not text:
        return m
    for name, args in re.findall(r'(\w+)\s*\(([^)]*)\)', text):
        v = [float(a) for a in _NUM.findall(args)]
        t = np.eye(3)
        if name == 'matrix' and len(v) == 6:
            t = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == 'translate':
            t[0, 2] = v[0]
            t[1, 2] = v[1] if len(v) > 1 else 0.0
        elif name == 'scale':
            t[0, 0] = v[0]
            t[1, 1] = v[1] if len(v) > 1 else v[0]
        elif name == 'rotate':
            a = math.radians(v[0])
            r = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            if len(v) == 3:
                tr = np.array([[1, 0, v[1]], [0, 1, v[2]], [0, 0, 1]])
                back = np.array([[1, 0, -v[1]], [0, 1, -v[2]], [0, 0, 1]])
                r = tr @ r @ back
            t = r
        elif name == 'skewX':
            t[0, 1] = math.tan(math.radians(v[0]))
        elif name == 'skewY':
            t[1, 0] = math.tan(math.radians(v[0]))
        m = m @ t
    return m


def _apply(m, pts):
    pts = np.asarray(pts, float)
    return pts @ m[:2, :2].T + m[:2, 2]


# ----------------------------------------------------------------------------
# Curve flattening
# ----------------------------------------------------------------------------
def _n_samples(ctrl, seg):
    length = sum(math.dist(a, b) for a, b in zip(ctrl, ctrl[1:]))
    return int(min(1000, max(4, math.ceil(length / seg))))


def _bezier(ctrl, seg):
    ctrl = np.asarray(ctrl, float)
    n = _n_samples(ctrl, seg)
    t = np.linspace(0.0, 1.0, n + 1)[1:, None]
    if len(ctrl) == 3:
        p0, p1, p2 = ctrl
        return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
    p0, p1, p2, p3 = ctrl
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
            + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)


def _arc(p0, rx, ry, phi_deg, large, sweep, p1, seg):
    """SVG endpoint arc -> points after p0 (SVG spec, appendix F.6)."""
    if math.dist(p0, p1) < 1e-12:
        return np.empty((0, 2))
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-12 or ry < 1e-12:
        return np.array([p1], float)
    phi = math.radians(phi_deg)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (p0[0] - p1[0]) / 2.0, (p0[1] - p1[1]) / 2.0
    x1, y1 = cp * dx + sp * dy, -sp * dx + cp * dy
    lam = (x1 / rx) ** 2 + (y1 / ry) ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    den = rx * rx * y1 * y1 + ry * ry * x1 * x1
    coef = math.sqrt(max(0.0, num / den)) if den > 0 else 0.0
    if large == sweep:
        coef = -coef
    cx1, cy1 = coef * rx * y1 / ry, -coef * ry * x1 / rx
    cx = cp * cx1 - sp * cy1 + (p0[0] + p1[0]) / 2.0
    cy = sp * cx1 + cp * cy1 + (p0[1] + p1[1]) / 2.0

    def ang(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    th1 = ang(1, 0, (x1 - cx1) / rx, (y1 - cy1) / ry)
    dth = ang((x1 - cx1) / rx, (y1 - cy1) / ry, (-x1 - cx1) / rx, (-y1 - cy1) / ry)
    if not sweep and dth > 0:
        dth -= 2 * math.pi
    elif sweep and dth < 0:
        dth += 2 * math.pi
    n = int(min(1000, max(4, math.ceil(abs(dth) * max(rx, ry) / seg))))
    t = th1 + dth * np.linspace(0.0, 1.0, n + 1)[1:]
    x = cx + rx * np.cos(t) * cp - ry * np.sin(t) * sp
    y = cy + rx * np.cos(t) * sp + ry * np.sin(t) * cp
    pts = np.stack([x, y], axis=1)
    pts[-1] = p1
    return pts


def _ellipse(cx, cy, rx, ry, seg):
    n = int(min(2000, max(16, math.ceil(2 * math.pi * max(rx, ry) / seg))))
    t = np.linspace(0.0, 2 * math.pi, n + 1)
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], axis=1)


# ----------------------------------------------------------------------------
# Path data
# ----------------------------------------------------------------------------
class _Reader:
    """Cursor over path data; arc flags may be written without separators."""

    def __init__(self, d):
        self.d = d
        self.i = 0

    def _skip(self):
        while self.i < len(self.d) and (self.d[self.i] in ' \t\r\n,'):
            self.i += 1

    def at_number(self):
        self._skip()
        return self.i < len(self.d) and (self.d[self.i] in '+-.' or self.d[self.i].isdigit())

    def command(self):
        self._skip()
        if self.i < len(self.d) and self.d[self.i].isalpha():
            self.i += 1
            return self.d[self.i - 1]
        return None

    def number(self):
        self._skip()
        m = _NUM.match(self.d, self.i)
        if not m:
            raise ValueError('bad path data near %r' % self.d[self.i:self.i + 20])
        self.i = m.end()
        return float(m.group())

    def flag(self):
        self._skip()
        c = self.d[self.i] if self.i < len(self.d) else ''
        if c not in '01':
            raise ValueError('bad arc flag near %r' % self.d[self.i:self.i + 20])
        self.i += 1
        return c == '1'

    def done(self):
        self._skip()
        return self.i >= len(self.d)


def parse_path(d, seg=1.0):
    """Path data -> list of (N,2) point arrays (one per subpath)."""
    r = _Reader(d)
    out = []
    cur = None                    # list of points of the current subpath
    pos = np.zeros(2)
    start = np.zeros(2)
    last_ctrl = None              # for S/T reflection
    last_cmd = ''
    cmd = None

    def flush():
        if cur is not None and len(cur) >= 1:
            out.append(np.array(cur, float))

    while not r.done():
        c = r.command()
        if c is not None:
            cmd = c
        elif cmd is None:
            raise ValueError('path data must start with a command')
        rel = cmd.islower()
        C = cmd.upper()
        base = pos.copy() if rel else np.zeros(2)

        if C == 'Z':
            if cur is not None:
                if math.dist(cur[-1], start) > 1e-9:
                    cur.append(start.copy())
                flush()
                cur = None
            if c is None:
                raise ValueError('number after Z in path data')
            pos = start.copy()
            last_ctrl, last_cmd = None, 'Z'
            continue

        if C == 'M':
            p = base + (r.number(), r.number())
            flush()
            cur = [p.copy()]
            pos = start = p
            last_ctrl, last_cmd = None, 'M'
            cmd = 'l' if rel else 'L'          # further pairs are implicit lineto
            continue

        if cur is None:                          # drawing command after Z
            cur = [pos.copy()]
            start = pos.copy()

        if C == 'L':
            p = base + (r.number(), r.number())
            cur.append(p)
            pos, last_ctrl = p, None
        elif C == 'H':
            x = r.number() + (pos[0] if rel else 0.0)
            p = np.array([x, pos[1]])
            cur.append(p)
            pos, last_ctrl = p, None
        elif C == 'V':
            y = r.number() + (pos[1] if rel else 0.0)
            p = np.array([pos[0], y])
            cur.append(p)
            pos, last_ctrl = p, None
        elif C in 'CS':
            if C == 'C':
                c1 = base + (r.number(), r.number())
            else:
                c1 = 2 * pos - last_ctrl if last_cmd in 'CS' and last_ctrl is not None else pos.copy()
            c2 = base + (r.number(), r.number())
            p = base + (r.number(), r.number())
            cur.extend(_bezier([pos, c1, c2, p], seg))
            pos, last_ctrl = p, c2
        elif C in 'QT':
            if C == 'Q':
                c1 = base + (r.number(), r.number())
            else:
                c1 = 2 * pos - last_ctrl if last_cmd in 'QT' and last_ctrl is not None else pos.copy()
            p = base + (r.number(), r.number())
            cur.extend(_bezier([pos, c1, p], seg))
            pos, last_ctrl = p, c1
        elif C == 'A':
            rx, ry, phi = r.number(), r.number(), r.number()
            large, sweep = r.flag(), r.flag()
            p = base + (r.number(), r.number())
            cur.extend(_arc(pos, rx, ry, phi, large, sweep, p, seg))
            pos, last_ctrl = p, None
        else:
            raise ValueError('unsupported path command %r' % cmd)
        last_cmd = C
    flush()
    return out


# ----------------------------------------------------------------------------
# Document
# ----------------------------------------------------------------------------
def _f(el, name, default=0.0):
    v = el.get(name)
    if v is None:
        return default
    m = _NUM.match(v.strip())
    return float(m.group()) if m else default


def _points_attr(text):
    v = [float(a) for a in _NUM.findall(text or '')]
    return np.array(v[:len(v) // 2 * 2], float).reshape(-1, 2)


def _element_polylines(el, seg):
    t = _tag(el)
    if t == 'path':
        return parse_path(el.get('d', ''), seg)
    if t == 'line':
        return [np.array([[_f(el, 'x1'), _f(el, 'y1')], [_f(el, 'x2'), _f(el, 'y2')]])]
    if t in ('polyline', 'polygon'):
        p = _points_attr(el.get('points'))
        if t == 'polygon' and len(p) > 2:
            p = np.vstack([p, p[:1]])
        return [p] if len(p) else []
    if t == 'rect':
        x, y, w, h = _f(el, 'x'), _f(el, 'y'), _f(el, 'width'), _f(el, 'height')
        if w <= 0 or h <= 0:
            return []
        return [np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]])]
    if t == 'circle':
        r = _f(el, 'r')
        return [_ellipse(_f(el, 'cx'), _f(el, 'cy'), r, r, seg)] if r > 0 else []
    if t == 'ellipse':
        rx, ry = _f(el, 'rx'), _f(el, 'ry')
        return [_ellipse(_f(el, 'cx'), _f(el, 'cy'), rx, ry, seg)] if rx > 0 and ry > 0 else []
    return []


def _hidden(el):
    style = el.get('style', '')
    return (el.get('display') == 'none' or el.get('visibility') == 'hidden'
            or 'display:none' in style.replace(' ', ''))


def load_svg(path, seg=None):
    """SVG file -> (list of (N,2) arrays in user units, y down; info dict).

    seg: flattening step in user units; default 1/1500 of the viewBox diagonal.
    """
    root = ET.parse(path).getroot()
    vb = [float(v) for v in _NUM.findall(root.get('viewBox', ''))]
    info = {'viewBox': vb if len(vb) == 4 else None,
            'width': root.get('width'), 'height': root.get('height')}
    if seg is None:
        if len(vb) == 4:
            diag = math.hypot(vb[2], vb[3])
        else:
            diag = math.hypot(_f(root, 'width', 1000.0), _f(root, 'height', 1000.0))
        seg = max(diag / 1500.0, 1e-6)

    out = []

    def walk(el, m):
        t = _tag(el)
        if t in SKIP_TAGS or _hidden(el):
            return
        m = m @ parse_transform(el.get('transform'))
        for pl in _element_polylines(el, seg):
            if len(pl):
                out.append(_apply(m, pl))
        for ch in el:
            walk(ch, m)

    walk(root, np.eye(3))
    return out, info
