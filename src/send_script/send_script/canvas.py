"""Canvas: the sheet as an image in true millimetres, and strokes on it.

Closed-loop drawing (a simplified IMPASTO, arXiv 2603.29315): every overhead
photo is warped onto the sheet using its four detected corners, so canvas
coordinates are millimetres on the real A4 (origin at the corner nearest
paper uv (0, 0), u along the long side). That does not depend on the camera ->
robot mapping, which is off by 5 % in scale and 10-16 mm in places.

The robot is commanded in paper uv (data/paper.json). canvas -> paper uv is an
affine map: first from the photo (corners, includes the camera's error), then
learned from self-play strokes (commanded vs where the ink landed),
data/canvas_map.json.

Stroke: quadratic Bezier (IMPASTO's parameterisation) p0, length l, bend b,
angle a (deg, canvas): q0 = p0, q1 = p0 + l/2 t + b n, q2 = p0 + l t.
Pen option: (tilt deg, nib axis deg in canvas) or (0, None) = pen vertical.
"""
import json
import math
import os

import numpy as np

from . import params as P

MAP_FILE = 'canvas_map.json'


def sheet_size():
    L, S = P.PAPER_SIZE_MM
    return float(max(L, S)), float(min(L, S))


def _label_corners(uv):
    """4 points around a rectangle in paper uv (u along the long side) -> the
    canvas corner each one is: [(0|L, 0|S)]."""
    L, S = sheet_size()
    uv = np.asarray(uv, float)
    c = uv.mean(axis=0)
    out = np.array([[L if p[0] > c[0] else 0.0, S if p[1] > c[1] else 0.0] for p in uv])
    if len({tuple(v) for v in out.tolist()}) != 4:
        raise RuntimeError('sheet corners do not form a rectangle along the paper axes')
    return out


class Canvas:
    """Undistorted photo pixels <-> canvas mm (homography from the sheet corners)."""

    def __init__(self, H, px_per_mm=None):
        self.H = np.asarray(H, float)                 # undistorted px -> canvas mm
        self.k = float(px_per_mm or P.CANVAS_PX_PER_MM)
        self.L, self.S = sheet_size()
        self.shape = (int(round(self.S * self.k)), int(round(self.L * self.k)))   # rows, cols

    @classmethod
    def from_corners(cls, corners_px, corners_paper_uv, px_per_mm=None):
        """corners_px: sheet corners (undistorted px); corners_paper_uv: the same
        corners in paper uv (any accuracy that keeps the order and orientation)."""
        import cv2
        dst = _label_corners(corners_paper_uv)
        H = cv2.getPerspectiveTransform(np.asarray(corners_px, np.float32), dst.astype(np.float32))
        return cls(H, px_per_mm)

    def warp(self, und_bgr):
        """Undistorted BGR photo -> grey canvas image (rows = v, cols = u, k px/mm)."""
        import cv2
        g = cv2.cvtColor(und_bgr, cv2.COLOR_BGR2GRAY) if und_bgr.ndim == 3 else und_bgr
        M = np.diag([self.k, self.k, 1.0]) @ self.H
        return cv2.warpPerspective(g, M, (self.shape[1], self.shape[0]), flags=cv2.INTER_AREA,
                                   borderMode=cv2.BORDER_REPLICATE)

    def ink(self, grey):
        """Grey canvas -> ink darkness 0..1 relative to the local paper brightness."""
        import cv2
        win = int(2 * round(P.CANVAS_BG_MM * self.k / 2) + 1)
        bg = cv2.dilate(grey, np.ones((5, 5), np.uint8))          # ink is small and dark: lift it out
        bg = cv2.medianBlur(bg, min(win, 255)).astype(np.float32)
        return np.clip(1.0 - grey.astype(np.float32) / np.maximum(bg, 1.0), 0.0, 1.0)

    def to_px(self, uv):
        return np.asarray(uv, float) * self.k

    def to_json(self):
        return {'H': self.H.tolist(), 'px_per_mm': self.k, 'size_mm': [self.L, self.S]}

    @classmethod
    def from_json(cls, d):
        return cls(d['H'], d['px_per_mm'])


# -- canvas mm <-> paper uv (where the robot is commanded) --------------------------
class RobotMap:
    """Affine canvas mm -> paper uv: uv = A @ [cu, cv, 1]."""

    def __init__(self, A, source='photo'):
        self.A = np.asarray(A, float).reshape(2, 3)
        self.source = source

    @classmethod
    def from_corners(cls, corners_paper_uv):
        """Initial map from the photo: the detected sheet corners (in paper uv, as
        the camera mapping puts them) are the true A4 corners."""
        src = _label_corners(corners_paper_uv)
        return cls(fit_affine(src, corners_paper_uv), 'photo')

    def to_uv(self, c):
        c = np.asarray(c, float)
        return c @ self.A[:, :2].T + self.A[:, 2]

    def to_canvas(self, uv):
        uv = np.asarray(uv, float)
        return (uv - self.A[:, 2]) @ np.linalg.inv(self.A[:, :2]).T

    def angle_to_uv(self, deg):
        """Direction deg in the canvas -> the same direction in paper uv (deg)."""
        a = math.radians(deg)
        d = self.A[:, :2] @ np.array([math.cos(a), math.sin(a)])
        return math.degrees(math.atan2(d[1], d[0]))

    def save(self, extra=None):
        d = {'A': self.A.tolist(), 'source': self.source}
        d.update(extra or {})
        with open(P.data_path(MAP_FILE), 'w') as f:
            json.dump(d, f, indent=1)

    @classmethod
    def load(cls):
        path = P.data_path(MAP_FILE)
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            d = json.load(f)
        return cls(d['A'], d.get('source', 'file'))


def fit_affine(src, dst):
    """Least-squares 2x3 affine with dst = A @ [src, 1]."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    X = np.c_[src, np.ones(len(src))]
    A, *_ = np.linalg.lstsq(X, dst, rcond=None)
    return A.T


# -- strokes -----------------------------------------------------------------------
def bezier(p0, l, b, a_deg, step=1.0):
    """Quadratic Bezier stroke -> points (n x 2) about step mm apart."""
    t = np.array([math.cos(math.radians(a_deg)), math.sin(math.radians(a_deg))])
    n = np.array([-t[1], t[0]])
    q0 = np.asarray(p0, float)
    q1 = q0 + 0.5 * l * t + b * n
    q2 = q0 + l * t
    m = max(2, int(math.ceil((abs(l) + 2 * abs(b)) / step)) + 1)
    s = np.linspace(0.0, 1.0, m)[:, None]
    return (1 - s) ** 2 * q0 + 2 * (1 - s) * s * q1 + s ** 2 * q2


def pen_options(tilt=None, nib_step=None, vertical=True):
    """[(tilt, nib axis deg in the canvas)] + [(0, None)] for the vertical pen."""
    tilt = P.BROAD_TILT if tilt is None else tilt
    step = P.FAITHFUL_NIB_STEP_DEG if nib_step is None else nib_step
    opts = [(float(tilt), float(d)) for d in np.arange(0.0, 180.0 - 1e-9, step)]
    if vertical:
        opts.append((0.0, None))
    return opts


def option_key(opt):
    return 'v' if opt[1] is None else 't%g_n%g' % (opt[0], opt[1])
