"""Wrist-dependent ink contact, measured relative to the upright paper map."""
import json
import math

import numpy as np

from . import params as P

# Relative to the original tilted-nib estimate. Limit the deepest probe and subsequent press.
ABOVE = 0.75
BELOW = 0.80
LENGTH = 30.0
STEP = 0.40
MAX_RETRIES = 3


class BlankProbe(ValueError):
    """A visible paper patch with no detectable new ink."""


def ramp(nominal, attempt):
    low = BELOW + STEP * attempt
    if attempt not in range(MAX_RETRIES + 1) or low > P.PEN_PRESS_MAX_MM + 1e-6:
        raise ValueError('Brush probe depth limit reached')
    return [nominal + ABOVE - STEP * attempt, nominal - low]



def load():
    try:
        with open(P.data_path('pen_width.json')) as f:
            return json.load(f).get('brush', {})
    except FileNotFoundError:
        return {}


def contact(model, tilt, c, nominal):
    """Periodic linear interpolation stays within measured heights, including at 360°."""
    if not model or not tilt or model.get('lean_deg', P.BROAD_LEAN) != P.BROAD_LEAN:
        return nominal
    row = model['contacts'].get(str(float(tilt)))
    if row is None:
        return nominal
    first = row['first_c_deg']
    dz = row['dz_mm']
    if (len(dz) != 4 or not math.isfinite(first)
            or not all(nominal - P.PEN_PRESS_MAX_MM + P.BROAD_PRESS_MM <= h <= nominal + ABOVE for h in dz)):
        raise ValueError('Invalid brush contact heights. Repeat the one-sheet calibration.')
    q = (c - first) % 360 / 90
    i, f = int(q), q % 1
    return (1 - f) * dz[i % 4] + f * dz[(i + 1) % 4]


def probes(paper, nib_dz, angles=None):
    """All probes run along the nib axis so the footprint along travel stays short."""
    from .markertest import _line
    yaw = math.degrees(math.atan2(paper.ex[1], paper.ex[0]))
    first = P.PEN_C - 180 + (yaw - P.PEN_C + 180) % 90
    card = []
    for i, tilt in enumerate(P.TILT_TEST_ANGLES):
        if angles is not None and tilt not in angles:
            continue
        nominal = nib_dz(tilt, P.BROAD_LEAN)
        if nominal is None or not math.isfinite(nominal):
            raise ValueError('Missing initial nib height for %.0f degrees' % tilt)
        y = 43 if i == 0 else paper.height - 43
        for k in range(4):
            c = first + 90*k
            a = math.radians(c - yaw)
            delta = np.array([round(math.cos(a)), round(math.sin(a))]) * (LENGTH/2)
            centre = np.array([65 + 38*k, y])
            card.append(_line(centre - delta, centre + delta, 0, c=c, tilt=tilt,
                              height_ramp=ramp(nominal, 0),
                              slow_start=False, speed=15))
    return card


def measure(ink, valid, size, line):
    """Measure a contiguous ramp from its low end, cancelling a constant XY shift."""
    import cv2
    from .markerfit import R
    p, q = line['pts']
    along = (q - p) / LENGTH
    across = np.array([-along[1], along[0]])
    s = np.arange(-11*R, (LENGTH + 11)*R) / R
    t = np.arange(-14*R, 14*R) / R
    xy = p + s[:, None, None]*along + t[None, :, None]*across
    x = np.rint(xy[..., 0]*R).astype(int)
    y = np.rint((size[1]-xy[..., 1])*R).astype(int)
    if valid is not None and not valid[y, x].all():
        raise ValueError('probe outside camera view')
    patch = ink[y, x]
    if np.max(patch) < 0.10:
        raise BlankProbe('no new ink')
    mask = (patch > 0.18).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((4, 2), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    hits = [i for i, (a, b, w, h, area) in enumerate(stats[1:], 1)
            if area >= R*R and h >= 2*R and abs(t[a]+w/(2*R)) <= 9]
    if len(hits) != 1:
        raise ValueError('no isolated ink transition')
    i = hits[0]
    a, b, w, h, _ = stats[i]
    length = h / R
    if (a == 0 or a+w == len(t) or w > 11*R or abs(s[b+h-1]-LENGTH) > 10
            or b+h == len(s) or not 5 <= length <= LENGTH-3):
        raise ValueError('ink length %.1f mm outside the usable ramp' % length)
    widths = (labels[b:b+h] == i).sum(axis=1) / R
    # Exclude both end caps for the width-vs-depth fit.
    depth = np.arange(h) / R * (ABOVE + BELOW) / LENGTH
    mid = slice(int(R), -int(R))
    slope, _ = np.polyfit(depth[mid], widths[mid], 1)
    if (np.median(widths[mid]) < 0.35 or np.mean(widths[mid] >= 0.2) < 0.9
            or np.median(widths[-int(3*R):-int(R)]) < 0.5*np.median(widths[mid])):
        raise ValueError('faint or broken probe')
    high, low = line['height_ramp']
    dz = low + length / LENGTH * (high - low)
    return dict(c_deg=line['c'], dz_mm=round(dz, 4), ink_mm=round(length, 2),
                width_gain_mm_per_mm=round(float(slope), 3))


def fit_contacts(ink, valid, paper, card, note, retry=None):
    """Retain successful measurements and repeat only clearly blank probes."""
    readings = {}
    pending = list(enumerate(card))
    for attempt in range(MAX_RETRIES + 1):
        blanks = []
        for index, line in pending:
            try:
                sample = measure(ink, valid, (paper.width, paper.height), line)
                nominal = card[index]['height_ramp'][0] - ABOVE
                if sample['dz_mm'] - P.BROAD_PRESS_MM < nominal - P.PEN_PRESS_MAX_MM:
                    raise ValueError('too little depth remaining for drawing pressure')
                sample['attempt'] = attempt
                readings[index] = sample
            except BlankProbe:
                blanks.append(index)
                note('Tilt %.0f deg, wrist %.0f deg: no ink at %+.2f mm' %
                     (line['tilt'], line['c'], line['height_ramp'][1]))
            except ValueError as exc:
                note('Tilt %.0f deg, wrist %.0f deg: %s' % (line['tilt'], line['c'], exc))
        if not blanks or retry is None or attempt == MAX_RETRIES:
            break
        pending = []
        for index in blanks:
            original = card[index]
            nominal = original['height_ramp'][0] - ABOVE
            pending.append((index, dict(original, probe_attempt=attempt+1,
                                        height_ramp=ramp(nominal, attempt+1))))
        ink, valid = retry([line for _, line in pending], attempt+1)

    model = dict(contacts={}, lean_deg=P.BROAD_LEAN)
    for angle in P.TILT_TEST_ANGLES:
        samples = [readings[i] for i, line in enumerate(card)
                   if line['tilt'] == angle and i in readings]
        if len(samples) == 4:
            heights = [s['dz_mm'] for s in samples]
            model['contacts'][str(angle)] = dict(first_c_deg=samples[0]['c_deg'],
                                                 dz_mm=heights, probes=samples)
            note('Tilt %.0f deg, wrist contact offsets (mm): %s' % (angle, heights))
    return model


def front_profile(path):
    """Rectified front view. A 10 mm square on the left sets the scale."""
    import cv2
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError('Cannot read the brush photo.')
    _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shapes = [c for c in contours if cv2.contourArea(c) >= max(100, image.size * 0.001)]
    if len(shapes) != 2:
        raise ValueError('Use a bright background with just the square and the dark brush tip.')
    square, tip = sorted(shapes, key=lambda c: cv2.boundingRect(c)[0])

    def corners(contour):
        x, y, w, h = cv2.boundingRect(contour)
        if not x or not y or x+w >= image.shape[1] or y+h >= image.shape[0]:
            raise ValueError('Leave a clear margin around both shapes.')
        hull = cv2.convexHull(contour)
        pts = cv2.approxPolyDP(hull, 0.02*cv2.arcLength(hull, True), True)
        if len(pts) != 4 or abs(cv2.contourArea(contour)/cv2.contourArea(pts)-1) > 0.08:
            raise ValueError('Could not fit four clear edges. Use a straight-on, close photo.')
        left, right = np.split(pts[pts[:, 0, 0].argsort(), 0].astype(float), 2)
        tl, bl = sorted(left, key=lambda pt: pt[1])
        tr, br = sorted(right, key=lambda pt: pt[1])
        if min(tr[0], br[0])-max(tl[0], bl[0]) < 8 or min(bl[1], br[1])-max(tl[1], tr[1]) < 8:
            raise ValueError('Align the brush vertically with the cutting edge down.')
        return np.array([tl, tr, br, bl])

    ref = corners(square)
    edges = np.roll(ref, -1, axis=0) - ref
    lengths = np.linalg.norm(edges, axis=1)
    if (lengths.min() < 30 or lengths.max() > 1.06*lengths.min()
            or np.abs(edges[[0, 2], 1]).max() > 0.06*lengths.mean()
            or np.abs(edges[[1, 3], 0]).max() > 0.06*lengths.mean()):
        raise ValueError('Place a level 10 mm square on the left. Keep the camera parallel to the brush face.')
    scale = float(lengths.mean()/10)
    tl, tr, br, bl = corners(tip)/scale
    if abs(tl[1]-tr[1]) > 0.10*(tr[0]-tl[0]):
        raise ValueError('Keep the top of the brush level and the angled edge down.')
    slope = (bl[1]-br[1])/(br[0]-bl[0])  # positive = cutting edge rises to the right
    return dict(height_mm=round(max(bl[1], br[1])-(tl[1]+tr[1])/2, 2),
                left_height_mm=round(bl[1]-tl[1], 2), right_height_mm=round(br[1]-tr[1], 2),
                width_mm=round(br[0]-bl[0], 2), top_width_mm=round(tr[0]-tl[0], 2),
                edge_slope=round(slope, 4), edge_deg=round(math.degrees(math.atan(slope)), 2),
                px_per_mm=round(scale, 3))


def describe(profile):
    return ('Brush height %.2f mm, edge width %.2f mm, edge angle %+.1f°' %
            (profile['height_mm'], profile['width_mm'], profile['edge_deg']))


if __name__ == '__main__':
    import sys
    try:
        print(describe(front_profile(sys.argv[1])))
    except ValueError as exc:
        sys.exit(str(exc))
