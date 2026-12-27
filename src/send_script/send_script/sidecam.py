"""Side webcam: track the pen tip's image row while the arm lowers the pen.

The webcam looks across the sheet from just above the board. Before contact
the tip moves down in the image by a fixed number of pixels per mm of
commanded Z; once it touches the paper it stops (the board pushes back) while
the arm keeps going. The knee of tip-row vs commanded-Z is the contact height,
so no image of the paper surface itself is needed. No ROS here.
"""
import math

import numpy as np

from . import params as P


class SideCam:
    def __init__(self, device=None, width=1920, height=1080):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(device or P.SIDECAM_DEVICE, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError('cannot open webcam %s (another program using it?)'
                               % (device or P.SIDECAM_DEVICE))
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(20):                       # let exposure / focus settle
            self.cap.read()

    def grab(self, n=None):
        """Mean of n fresh grey frames (float32); stale buffered frames dropped."""
        n = n or P.SIDECAM_AVG_FRAMES
        for _ in range(4):
            self.cap.grab()
        acc = None
        for _ in range(n):
            ok, f = self.cap.read()
            if not ok:
                raise RuntimeError('webcam read failed')
            g = self.cv2.cvtColor(f, self.cv2.COLOR_BGR2GRAY).astype(np.float32)
            acc = g if acc is None else acc + g
        self.last_bgr = f
        return acc / n

    def close(self):
        self.cap.release()


def _holder(bgr):
    """Largest green blob (the pen holder): (x, y, w, h) or None."""
    cv2 = __import__('cv2')
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 80, 40), (90, 255, 255))
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(green)
    if n < 2:
        return None
    # the holder clamping the nib is the LOWEST sizeable green part (the mount
    # above it can look bigger when the pen is tilted)
    big = [i for i in range(1, n) if st[i, 4] >= max(300, 0.25 * st[1:, 4].max())]
    if not big:
        return None
    i = max(big, key=lambda j: st[j, 1] + st[j, 3])
    return tuple(int(v) for v in st[i, :4])


def _first_dark_to_bright(prof, thr, start=0):
    """Index (float, sub-pixel) of the first dark->bright crossing at or after
    `start` that follows at least 3 dark samples; None if there is none."""
    dark = 0
    for i in range(start, len(prof) - 1):
        if prof[i] < thr:
            dark += 1
        elif dark >= 3:
            a, b = prof[i - 1], prof[i]
            return (i - 1) + float(np.clip((thr - a) / (b - a), 0, 1)) if b != a else float(i)
        else:
            dark = 0
    return None


def find_tip(bgr):
    """Rough tip: (x_centre, y_bottom, y_ref) where y_ref is just above the dark
    nib (its top edge, minus 3 px): tip_row() measures down from there."""
    pos = nib_position(bgr)
    if pos is None:
        return None
    xs, ys = nib_position.last
    low = ys.max()
    sel = ys > low - 25
    xc = int(round(np.median(xs[sel])))
    col = ys[np.abs(xs - xc) <= 2]
    top = int(col.min()) if len(col) else int(ys.min())
    return xc, int(low), max(0, top - 3)


def tip_row(gray, xc, holder_bottom, half_w=None):
    """Sub-pixel row of the tip's bottom edge: first dark->bright crossing below
    the holder in a narrow column through the tip."""
    half_w = half_w or P.SIDECAM_COL_HALF
    prof = gray[holder_bottom:, xc - half_w:xc + half_w + 1].mean(axis=1)
    e = _first_dark_to_bright(prof, P.SIDECAM_EDGE_THR)
    return None if e is None else holder_bottom + e


def cloth_band(gray, xc, holder_bottom, offset=70, width=20):
    """(top, bottom) rows of the dark cloth band seen beside the pen (median of
    both sides), or None. The tip cannot be measured in front of it."""
    out = []
    for x0 in (xc - offset - width, xc + offset):
        prof = gray[holder_bottom - 150:, x0:x0 + width].mean(axis=1)
        dark = np.nonzero(prof < P.SIDECAM_EDGE_THR)[0]
        if len(dark) == 0:
            continue
        top = dark[0]
        bot = _first_dark_to_bright(prof, P.SIDECAM_EDGE_THR, top)
        if bot is not None:
            out.append((holder_bottom - 150 + top, holder_bottom - 150 + bot))
    if not out:
        return None
    return float(np.median([o[0] for o in out])), float(np.median([o[1] for o in out]))


def band_below(gray, xc, row, half_w=None, min_run=5):
    """Dark band (cloth, a gap) in the tip column below `row` on a frame where
    the tip is above it: (top, bottom) rows or None. Only runs of at least
    min_run dark rows that end in bright background again count: thin lines
    are harmless, and darkness reaching the image bottom is the table in
    front of the paper, which the nib never reaches."""
    half_w = half_w or P.SIDECAM_COL_HALF
    y0 = int(row) + 3
    prof = gray[y0:, xc - half_w:xc + half_w + 1].mean(axis=1)
    dark = prof < P.SIDECAM_EDGE_THR
    i = 0
    while i < len(dark):
        if dark[i]:
            j = i
            while j < len(dark) and dark[j]:
                j += 1
            if j >= len(dark):
                return None
            if j - i >= min_run:
                return (y0 + i, y0 + j)
            i = j
        else:
            i += 1
    return None


class KneeDetector:
    """Online check of (commanded z, tip row) samples while z decreases.

    The first n_fit samples define the free motion row = a + s*z; its slope
    must match the expected px/mm (else we are not tracking the tip). After
    that every sample is compared with the line: the tip lagging (row smaller)
    for n_consec samples = contact; the tip running ahead = anomaly.
    add() returns 'bad-slope', 'contact', 'anomaly' or None.
    """

    def __init__(self, expected_px_per_mm, n_fit=6, k_sigma=4.0, min_px=None, n_consec=2):
        self.exp = expected_px_per_mm
        self.z, self.y = [], []
        self.n_fit, self.k, self.n_consec = n_fit, k_sigma, n_consec
        self.min_px = P.SIDECAM_LAG_PX if min_px is None else min_px
        self.line = None
        self.run = 0
        self.slope = None

    def add(self, z, y):
        self.z.append(z)
        self.y.append(y)
        n = len(self.z)
        if n < self.n_fit:
            return None, 0.0
        if self.line is None:
            s, a = np.polyfit(self.z, self.y, 1)
            self.slope = -s
            if not (0.6 * self.exp <= -s <= 1.5 * self.exp):
                return 'bad-slope', 0.0
            sig = max(float(np.std(np.array(self.y) - (a + s * np.array(self.z)))), 0.05)
            self.line = (a, s, sig)
            return None, 0.0
        # refit the free line on every trusted sample (all but the current
        # suspicious run and this one): a short initial fit drifts when extrapolated
        m = n - 1 - abs(self.run)
        zf, yf = np.array(self.z[:m]), np.array(self.y[:m])
        s, a = np.polyfit(zf, yf, 1)
        sig = max(float(np.std(yf - (a + s * zf))), 0.05)
        lag = (a + s * z) - y
        thr = max(self.k * sig, self.min_px)
        if abs(lag) > thr:
            sign = 1 if lag > 0 else -1
            self.run = self.run + sign if self.run * sign > 0 else sign
            if abs(self.run) >= self.n_consec:
                return ('contact' if lag > 0 else 'anomaly'), lag
        else:
            self.run = 0
        return None, lag


def fit_knee(z, y):
    """Two-segment fit: row = a + s*z for z >= zk, a + s*zk + s2*(z - zk) below.
    -> dict(z_contact, slope_px_per_mm, slope_after, rms_px)."""
    z = np.asarray(z, float)
    y = np.asarray(y, float)
    best = None
    cands = np.linspace(z.min(), z.max(), 400)
    for zk in cands:
        above = np.maximum(z, zk)
        below = np.minimum(z, zk) - zk
        A = np.c_[np.ones_like(z), above, below]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ coef
        sse = float(r @ r)
        if best is None or sse < best[0]:
            best = (sse, zk, coef)
    sse, zk, (a, s, s2) = best
    return {'z_contact': float(zk), 'slope_px_per_mm': float(-s), 'slope_after': float(-s2),
            'rms_px': math.sqrt(sse / len(z)), 'n': int(len(z))}


def nib_position(bgr, band_rows=25):
    """(x, y_low) of the pen nib: the dark region hanging under the green
    holder; x = centroid of its lowest band_rows rows, y_low = lowest row.
    Works for a tilted pen too (the nib need not be under the holder centre)."""
    cv2 = __import__('cv2')
    h = _holder(bgr)
    if h is None:
        return None
    x, y, w, hh = h
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    y0 = y + hh + 2                              # strictly below the holder (no screws)
    x0, x1 = max(0, x - 250), min(gray.shape[1], x + w + 250)
    roi = (gray[y0:y0 + P.SIDECAM_NIB_MAX_GAP + 250, x0:x1] < P.SIDECAM_EDGE_THR).astype(np.uint8)
    # drop thin horizontal lines (a seam in the background): keep only dark
    # structures at least 7 px tall
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((7, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(roi)
    best = None
    for i in range(1, n):
        cx, cy, cw, ch, area = st[i]
        if cy > P.SIDECAM_NIB_MAX_GAP or area < 50:   # below the holder (a light pen body may
            continue                                   # separate the dark nib from it)
        if cx + cw < x - x0 - 40 or cx > x - x0 + w + 40:
            continue
        if best is None or cy + ch > st[best, 1] + st[best, 3]:
            best = i                             # the one reaching lowest
    if best is None:
        return None
    ys, xs = np.nonzero(lab == best)
    # the nib hangs from the holder: only keep columns within the holder's width
    # (a shadow on the background next to it can join the same dark region)
    keep = (xs >= x - x0 - 10) & (xs <= x - x0 + w + 10)
    if keep.sum() < 30:
        return None
    ys, xs = ys[keep], xs[keep]
    low = ys.max()
    sel = ys > low - band_rows
    nib_position.last = (xs + x0, ys + y0)              # pixels of the nib (for nib_lowest)
    return x0 + float(xs[sel].mean()), y0 + float(low)


def nib_lowest(bgr, gray=None):
    """Sub-pixel row of the nib's lowest point (silhouette bottom) and its
    column: -> (x, row) or None. Only columns the nib itself occupies are used
    (beside it the soft shadow on the paper could be mistaken for the nib)."""
    cv2 = __import__('cv2')
    n = nib_position(bgr)
    if n is None:
        return None
    if gray is None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    xs, ys = nib_position.last
    best = None
    for c in np.unique(xs):
        lowc = int(ys[xs == c].max())                    # nib's lowest pixel in this column
        prof = gray[lowc - 4:lowc + 6, c]
        e = _first_dark_to_bright(prof, P.SIDECAM_EDGE_THR)
        r = (lowc - 4 + e) if e is not None and e >= 2 else lowc + 0.5
        if best is None or r > best[1]:
            best = (int(c), float(r))
    return best
