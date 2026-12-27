"""Block detection and pixel -> robot base mapping (no ROS needed).

Pipeline for one photo taken at PHOTO_POSE:
  1. undistort with the Part A calibration (optional, params.USE_UNDISTORT)
  2. HSV threshold -> blobs (one per block, includes the visible side faces)
  3. inside each blob, split off the brighter top face (Otsu on V); its
     centroid is the block centre on the block-top plane
  4. homography H maps that pixel to base (X, Y) on the block-top plane
  5. the top-face outline is mapped to base too; its minAreaRect gives the
     block edge direction in the base frame (mod 90 deg, the block is square)
"""
import json
import math
import os

import cv2
import numpy as np

from . import params as P


# ----------------------------------------------------------------------------
# Image decoding (sensor_msgs/Image -> BGR numpy) without cv_bridge
# ----------------------------------------------------------------------------
_ENCODINGS = {
    'bgr8': (3, None), '8uc3': (3, None),
    'rgb8': (3, cv2.COLOR_RGB2BGR),
    'bgra8': (4, cv2.COLOR_BGRA2BGR), '8uc4': (4, cv2.COLOR_BGRA2BGR),
    'rgba8': (4, cv2.COLOR_RGBA2BGR),
    'mono8': (1, cv2.COLOR_GRAY2BGR), '8uc1': (1, cv2.COLOR_GRAY2BGR),
}


def decode_image(msg):
    enc = msg.encoding.lower()
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if enc in ('jpeg', 'jpg', 'png'):
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError('imdecode failed')
        return img
    if enc not in _ENCODINGS:
        ch = msg.step // msg.width if msg.width else 0
        enc = {1: 'mono8', 3: '8uc3', 4: '8uc4'}.get(ch)
        if enc is None:
            raise ValueError('Unsupported image encoding %r' % msg.encoding)
    ch, conv = _ENCODINGS[enc]
    step = msg.step or msg.width * ch
    rows = raw[:msg.height * step].reshape(msg.height, step)[:, :msg.width * ch]
    img = rows.reshape(msg.height, msg.width, ch) if ch > 1 else rows.reshape(msg.height, msg.width)
    img = np.ascontiguousarray(img)
    return cv2.cvtColor(img, conv) if conv is not None else img


# ----------------------------------------------------------------------------
# Camera model: undistortion + homography
# ----------------------------------------------------------------------------
def load_homography(path=None):
    path = path or P.data_path('homography.json')
    with open(path) as f:
        d = json.load(f)
    H = np.asarray(d['H_pixel_to_base_mm'], dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError('Bad homography in %s' % path)
    return H, d.get('pixel_mode', 'undistorted')


class Camera:
    def __init__(self, use_undistort=None, H=None, homography_path=None):
        self.use_undistort = P.USE_UNDISTORT if use_undistort is None else use_undistort
        if H is None:
            H, mode = load_homography(homography_path)
            want = 'undistorted' if self.use_undistort else 'raw'
            if mode != want:
                raise ValueError('homography.json was fitted on %s pixels but '
                                 'USE_UNDISTORT=%s' % (mode, self.use_undistort))
        self.H = np.asarray(H, dtype=np.float64)
        self.Hinv = np.linalg.inv(self.H)
        self._maps = None
        if self.use_undistort:
            with np.load(P.data_path('calib.npz')) as c:
                self.K = np.asarray(c['K'], dtype=np.float64)
                self.dist = np.asarray(c['dist'], dtype=np.float64).reshape(-1)
                self.size = tuple(int(v) for v in c['size'])

    def undistort(self, img):
        if not self.use_undistort:
            return img
        if (img.shape[1], img.shape[0]) != self.size:
            raise ValueError('Image size %s does not match calibration %s'
                             % ((img.shape[1], img.shape[0]), self.size))
        if self._maps is None:
            # keep the same K (no crop), exactly like cv2.undistort
            self._maps = cv2.initUndistortRectifyMap(
                self.K, self.dist, None, self.K, self.size, cv2.CV_16SC2)
        return cv2.remap(img, self._maps[0], self._maps[1], cv2.INTER_LINEAR)

    def frame_mask(self, raw, margin=12):
        """Like valid_mask, but from geometry instead of darkness: the raw frame's
        all-black edge rows/columns, pushed through the same undistortion. Use this
        when the scene itself can be black (dark exposure, 2026-12-04): valid_mask
        then also throws away the black table and flags sheets as cut off."""
        g = raw.max(axis=2) if raw.ndim == 3 else raw
        m = np.full(g.shape, 255, np.uint8)
        rows = np.nonzero(g.max(axis=1) > 3)[0]
        cols = np.nonzero(g.max(axis=0) > 3)[0]
        if len(rows) and len(cols):
            m[:rows[0]] = 0
            m[rows[-1] + 1:] = 0
            m[:, :cols[0]] = 0
            m[:, cols[-1] + 1:] = 0
        u = self.undistort(m)
        valid = np.where(u > 127, 255, 0).astype(np.uint8)
        k = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
        return cv2.erode(valid, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    @staticmethod
    def valid_mask(bgr, margin=12):
        """Pixels that hold real image data, shrunk by `margin`. The frames have
        black bands at the edges (from the camera itself and from undistortion);
        those are the near-black pixels connected to the frame border. Blobs
        reaching outside this mask are cut off by the edge of the picture."""
        dark = (bgr.max(axis=2) <= 3).astype(np.uint8)
        n, lab = cv2.connectedComponents(dark, connectivity=4)
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        edge = edge[edge > 0]
        valid = np.where(np.isin(lab, edge), 0, 255).astype(np.uint8)
        k = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
        return cv2.erode(valid, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    def pixel_to_base(self, u, v):
        p = self.H @ np.array([u, v, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def pixels_to_base(self, pts):
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def base_to_pixel(self, x, y):
        p = self.Hinv @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])


# ----------------------------------------------------------------------------
# Segmentation
# ----------------------------------------------------------------------------
def block_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(bgr.shape[:2], np.uint8)
    for lo, hi in P.HSV_RANGES:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    k = np.ones((P.MORPH_KERNEL, P.MORPH_KERNEL), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)    # remove cloth speckle
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)   # close small holes
    return mask


def _largest_contour(mask):
    cs = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    return max(cs, key=cv2.contourArea) if cs else None


def _top_face(bgr, blob):
    """Brighter part of the blob = top face (lit from above). None if unclear."""
    x, y, w, h = cv2.boundingRect(blob)
    roi_mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(roi_mask, [blob - [x, y]], -1, 255, -1)
    val = cv2.cvtColor(bgr[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)[:, :, 2]
    vals = val[roi_mask > 0]
    if vals.size < 100:
        return None
    thr, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    top = ((val > thr) & (roi_mask > 0)).astype(np.uint8) * 255
    top = cv2.morphologyEx(top, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    c = _largest_contour(top)
    if c is None:
        return None
    area = cv2.contourArea(c)
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    # a real top face is a big, roughly square part of the blob
    if area < 0.35 * cv2.contourArea(blob) or max(rw, rh) > 1.5 * max(min(rw, rh), 1):
        return None
    if area < 0.8 * rw * rh:        # not a filled quadrilateral (e.g. a glare streak)
        return None
    return c + [x, y]


def find_blobs(bgr, valid=None):
    """Return block candidates in image pixels, largest first. With `valid`
    (mask of usable pixels), blobs touching the image edge are dropped: their
    centre would be wrong because part of the block is outside the picture."""
    mask = block_mask(bgr)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if not P.MIN_AREA_PX <= area <= P.MAX_AREA_PX:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if max(rw, rh) > P.MAX_ASPECT * max(min(rw, rh), 1):
            continue                 # long thin things: tape, table edge
        if area < P.MIN_SOLIDITY * cv2.contourArea(cv2.convexHull(c)):
            continue
        if valid is not None:
            pts = c.reshape(-1, 2)
            if (valid[pts[:, 1], pts[:, 0]] == 0).any():
                continue             # cut off by the frame edge
        top = _top_face(bgr, c)
        face = top if top is not None else c
        m = cv2.moments(face)
        out.append({'u': m['m10'] / m['m00'], 'v': m['m01'] / m['m00'],
                    'area': float(area), 'blob': c, 'face': face,
                    'top_face_found': top is not None})
    out.sort(key=lambda b: -b['area'])
    return out


def edge_angle_base(face_contour, cam):
    """Block edge direction in the base frame, in [0, 90) deg."""
    hull = cv2.convexHull(face_contour).reshape(-1, 2)
    base = cam.pixels_to_base(hull).astype(np.float32)
    (_, _), (_, _), ang = cv2.minAreaRect(base)
    return float(ang % 90.0)


def detect_blocks(bgr_undistorted, cam):
    """Blocks as dicts with pixel (u, v), base (x, y) and base edge angle."""
    blocks = []
    for i, b in enumerate(find_blobs(bgr_undistorted, cam.valid_mask(bgr_undistorted))):
        x, y = cam.pixel_to_base(b['u'], b['v'])
        b.update(id=i, x=x, y=y, angle=edge_angle_base(b['face'], cam))
        blocks.append(b)
    return blocks


# ----------------------------------------------------------------------------
# Drawing (for the report and for debugging)
# ----------------------------------------------------------------------------
def annotate(bgr, blocks, cam, stack_xy=None):
    out = bgr.copy()
    s = max(1, int(round(out.shape[1] / 900)))     # line scale for big images
    for b in blocks:
        cv2.drawContours(out, [b['blob']], -1, (0, 255, 0), 2 * s)
        cv2.drawContours(out, [b['face']], -1, (0, 255, 255), s)
        u, v = b['u'], b['v']
        # draw the two block axes, 20 mm long, mapped back from the base frame
        for k, col in ((0, (0, 0, 255)), (90, (255, 0, 0))):
            a = math.radians(b['angle'] + k)
            pu, pv = cam.base_to_pixel(b['x'] + 20 * math.cos(a), b['y'] + 20 * math.sin(a))
            cv2.line(out, (int(u), int(v)), (int(pu), int(pv)), col, 2 * s)
        cv2.circle(out, (int(u), int(v)), 4 * s, (0, 0, 255), -1)
        txt = '#%d (%.1f, %.1f) %.1fdeg' % (b['id'], b['x'], b['y'], b['angle'])
        cv2.putText(out, txt, (int(u) + 10 * s, int(v) - 10 * s),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255), 2 * s)
    if stack_xy is not None:
        pu, pv = cam.base_to_pixel(*stack_xy)
        cv2.drawMarker(out, (int(pu), int(pv)), (255, 0, 255), cv2.MARKER_CROSS, 40 * s, 3 * s)
        cv2.putText(out, 'stack', (int(pu) + 10 * s, int(pv) + 30 * s),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 0, 255), 2 * s)
    return out


def save_image(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
