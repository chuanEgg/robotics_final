"""Measure a drawing from a photo of it (runs in its own process; uses cv2).

    python3 -m send_script.studio.measure RECORD_FOLDER PHOTO_FOLDER
        RECORD_FOLDER: data/measurements/<...> (see records.py); PHOTO_FOLDER: the folder of a `draw photo` run

1. The camera model + the known A4 size give millimetres on the sheet, right to about 1%.
2. The predicted ink is laid over the photo: moved and turned to fit best, and stretched by up to 3% (that much can be
   the camera). How far it had to be moved, turned and stretched is reported as the drawing's placement error.
3. The ink is compared with the letters, the predicted ink and every single stroke.
4. Times and the number of strokes come from the arm's recorded path (tip_track.npy).
-> RECORD_FOLDER/photo_<time>/{report.json, match.png, strokes.png, paper.png} and data/measurements/results.csv
"""
import math
import os
import sys
import time

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .. import drawing as D
from .. import params as P
from . import records
from .worker import PPM, Canvas, UserError, answer, overlap, sweep

MARGIN_MM = 19.0                # the photo is cut out this far around the plan; the drawing may be 15 mm off
LENS_MAX = 0.03                 # a difference in size or shape up to this much is put down to the camera
NEAR_MM = 3.0                   # ink further than this from anything planned is not part of the drawing
INK_LEVEL = 0.5                 # ink: darker than this share of a full stroke
EDGE_TOL_MM = 0.5               # "Outline within 0.5 mm"
VISIBLE_MM, VISIBLE_SHARE = 1.0, 0.6
WIDTH_PAIR_MM = 1.5             # widths are compared between lines at most this far apart
GOOD, FAIR = 0.6, 0.4           # colours of the strokes picture
DOWN_MM = 2.0                   # the pen is on the paper when the tip is less than this above its planned height


# -- the photo -------------------------------------------------------------------------------
def to_sheet(shape, pose, paper):
    """-> homography: undistorted photo px -> paper uv in true mm.
    The camera model sees everything about 5% too large, the sheet too (data/paper.json has the size it saw); a
    sheet is A4, so that gives the true scale along and across it. Distances are from the middle of the sheet."""
    from .. import papercv, vision
    cam = vision.Camera()
    tip = np.asarray(paper.d.get('tip_offset_applied', [0.0, 0.0]), float)
    middle = np.array([paper.width, paper.height]) / 2            # the drawing area is inset evenly
    f = np.ones(2)
    seen = paper.d.get('sheet_size_mm')
    if seen:
        nominal = np.array(sorted(P.PAPER_SIZE_MM, reverse=True))
        f = nominal / np.array(sorted(seen, reverse=True))
        corners = paper.d.get('sheet_corners_base')
        if corners and not paper.d.get('verified_edges') and not papercv.rectangular(corners):
            # Legacy skewed fits can shorten one edge by several cm. Fit one
            # common scale from both pairs, without stretching the drawing.
            lengths = np.linalg.norm(np.roll(corners, 1, axis=0) - corners, axis=1)
            observed = np.sort(lengths.reshape(2, 2).mean(axis=0))[::-1]
            f = (nominal @ observed) / (observed @ observed)
    h, w = shape[:2]
    px = np.array([[x, y] for x in np.linspace(0, w - 1, 9) for y in np.linspace(0, h - 1, 9)])
    base = papercv.pixel_to_plane(cam, px, pose, P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE) - tip
    uv = (np.array([paper.to_paper(b) for b in base]) - middle) * f + middle
    return cv2.findHomography(px.astype(np.float32), uv.astype(np.float32))[0]


def ink_map(und, H, cv):
    """Photo -> (ink darkness 0..1, grey picture) on the canvas cv."""
    R = PPM
    to_px = np.array([[R, 0, -cv.lo[0] * R], [0, -R, cv.hi[1] * R], [0, 0, 1.0]])
    grey = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.warpPerspective(grey, to_px @ H, (cv.W, cv.H), flags=cv2.INTER_CUBIC)
    k = int(12 * R / 4) | 1                                       # the paper's own brightness: ink closed away
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), 3 * R / 4), (cv.W, cv.H))
    ink = np.clip(1.0 - g / np.maximum(bg, 1.0), 0.0, 1.0)
    white = cv2.erode((bg > 0.6 * np.percentile(bg, 90)).astype(np.uint8), np.ones((int(3 * R),) * 2, np.uint8)) > 0
    ink[~white] = 0.0                                             # beyond the sheet
    return ink, np.clip(g, 0, 255).astype(np.uint8)


def line_up(ink, pred):
    """Find the drawing in the photo. -> (warp 2x3: planned px -> photo px, quality 0..1, size ratio or None,
    (2x3) the same warp with only moving and turning)."""
    R = PPM
    soft = lambda m, mm: cv2.GaussianBlur(m.astype(np.float32), (0, 0), mm * R)
    m = int(MARGIN_MM * R) - int(4.0 * R)
    a, b = soft(pred, 1.0), soft(ink, 1.0)
    q = 4                                                         # first roughly, at a quarter of the size
    sm = lambda x: cv2.resize(x, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA)
    c = cv2.matchTemplate(sm(b), sm(a[m:-m, m:-m]), cv2.TM_CCOEFF_NORMED)
    y, x = np.unravel_index(np.argmax(c), c.shape)
    warp = np.float32([[1, 0, x * q - m], [0, 1, y * q - m]])
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        for mm in (1.0, 0.4):
            cc, warp = cv2.findTransformECC(soft(pred, mm), soft(ink, mm), warp, cv2.MOTION_EUCLIDEAN, stop, None, 5)
    except cv2.error:
        raise UserError('I could not find the drawing in the photo. Is it all in the photo, and is the sheet still in '
                        'its place?')
    moved, size = warp.copy(), None
    try:                                                          # the camera's own distortion, if it is no more than that
        cc2, full = cv2.findTransformECC(soft(pred, 0.4), soft(ink, 0.4), warp.copy(), cv2.MOTION_AFFINE, stop, None, 5)
        size = math.sqrt(abs(np.linalg.det(full[:, :2])))
        if np.abs(np.linalg.svd(full[:, :2])[1] - 1.0).max() <= LENS_MAX:
            cc, warp = cc2, full
    except cv2.error:
        pass
    return warp, float(cc), size, moved


# -- comparing -------------------------------------------------------------------------------
def outline_f1(a, b, tol_px):
    edge = lambda m: (m > 0) & (cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    ea, eb = edge(a), edge(b)
    if not ea.any() or not eb.any():
        return 0.0
    near = lambda e, f: float((cv2.distanceTransform((~f).astype(np.uint8), cv2.DIST_L2, 5)[e] <= tol_px).mean())
    p, r = near(ea, eb), near(eb, ea)
    return 2 * p * r / (p + r) if p + r else 0.0


def middle_lines(mask):
    """-> (points xy px, line width px there) along the middle of every line of a 0/1 picture."""
    from ..lineart import clean_staircase, prune_spurs, zhang_suen
    q = 2                                                         # at half size: thinning is slow
    m = (cv2.resize(mask.astype(np.float32), None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    sk = prune_spurs(clean_staircase(zhang_suen(m)), int(1.5 * PPM / q)) > 0
    ys, xs = np.nonzero(sk)
    d = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    x, y = xs * q + (q - 1) / 2, ys * q + (q - 1) / 2
    w = 2.0 * ndimage.maximum_filter(d, 3)[np.clip(y.round().astype(int), 0, d.shape[0] - 1), np.clip(x.round().astype(int), 0, d.shape[1] - 1)]
    return np.c_[x, y].reshape(-1, 2), w


def contrast(w):
    if len(w) < 20:
        return None
    s = np.sort(w)
    n = max(1, len(s) // 5)
    return float(s[-n:].mean() / max(s[:n].mean(), 1e-6))


def per_stroke(plan, cv, ink, dark):
    """For every stroke: similarity, its mark (0/1 picture), share of its line with ink near, darkness."""
    marks, near = [], np.full((cv.H, cv.W), 255.0, np.float32)
    dist = []
    for s in plan['strokes']:
        p = np.asarray(s['pts'], float)
        sub = Canvas(p.min(0) - 3.0, p.max(0) + 3.0)
        m = sweep(sub, [s], plan['mark'], plan['dot'])
        x0, y0 = int(round((sub.lo[0] - cv.lo[0]) * PPM)), int(round((cv.hi[1] - sub.hi[1]) * PPM))
        x1, y1 = max(x0, 0), max(y0, 0)
        x2, y2 = min(x0 + sub.W, cv.W), min(y0 + sub.H, cv.H)
        m = m[y1 - y0:y2 - y0, x1 - x0:x2 - x0]
        win = (slice(y1, y2), slice(x1, x2))
        d = cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 5)
        near[win] = np.minimum(near[win], d)
        marks.append((win, m))
        dist.append(d)
    ink_near = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(VISIBLE_MM * PPM) + 1,) * 2))
    out = []
    for s, (win, m), d in zip(plan['strokes'], marks, dist):
        mine = (d <= near[win] + 1e-3) & (d < NEAR_MM * PPM)      # the paper that is closest to this stroke
        i = (ink[win] > 0) & mine
        q = cv.px(s['pts'])
        n = max(2, int(np.hypot(*np.diff(q, axis=0).T).sum() / 2)) if len(q) > 1 else 1
        t = np.linspace(0, len(q) - 1, n)
        line = np.c_[np.interp(t, range(len(q)), q[:, 0]), np.interp(t, range(len(q)), q[:, 1])].round().astype(int)
        line = np.clip(line, 0, [cv.W - 1, cv.H - 1])
        inked = (m > 0) & i
        out.append({'similarity': overlap((m > 0).astype(np.uint8), i.astype(np.uint8)),
                    'visible': float(ink_near[line[:, 1], line[:, 0]].mean()),
                    'dark': float(np.median(dark[win][inked])) if inked.sum() > 20 else None})
    return out, marks


# -- the arm's recorded path -----------------------------------------------------------------
def from_run(rec_dir, plan):
    """Times, strokes drawn and the arm's path error, from the run's own files."""
    v = {}
    run = records.load_json(os.path.join(rec_dir, 'run_plan.json')) or {}
    path = os.path.join(rec_dir, 'tip_track.npy')
    tr = np.load(path) if os.path.isfile(path) else np.zeros((0, 5))
    if len(tr) < 10 or not run.get('strokes'):
        return v
    v['time_draw'] = float(tr[-1, 0] - tr[0, 0])
    pts = []
    for s in run['strokes']:
        s = np.asarray(s, float)
        for a, b in zip(s[:-1], s[1:]):
            n = max(1, int(math.ceil(np.linalg.norm(b - a) / 0.1)))
            pts.append(a + (b - a) * (np.arange(n + 1) / n)[:, None])
        if len(s) == 1:
            pts.append(s)
    pts = np.vstack(pts)
    d, i = cKDTree(pts[:, :2]).query(tr[:, 1:3])
    down = (tr[:, 3] < pts[i, 2] + DOWN_MM) & (d < 5.0)
    dt = np.r_[np.diff(tr[:, 0]), 0.0]
    v['time_pen_down'] = float(dt[down].sum())
    v['time_pen_up'] = v['time_draw'] - v['time_pen_down']
    starts = np.nonzero(down & ~np.r_[False, down[:-1]])[0]
    ends = np.nonzero(down & ~np.r_[down[1:], False])[0]
    v['strokes_drawn'] = int(sum(tr[b, 0] - tr[a, 0] > 0.1 for a, b in zip(starts, ends)))
    step = np.hypot(*np.diff(tr[:, 1:3], axis=0).T)
    if v['time_pen_down'] > 0:
        v['pen_speed'] = float(step[down[:-1] & down[1:]].sum() / v['time_pen_down'])
    onp = np.abs(tr[:, 3] - pts[i, 2]) < 0.3
    if onp.any():
        v['arm_error'] = float(np.percentile(d[onp], 95))
    return v


# -- all together ----------------------------------------------------------------------------
def centreline_f1(target, ink_points, tolerance_mm=1.0):
    """Symmetric match of stroke centres, with a fixed physical tolerance."""
    ref, _ = middle_lines(target)
    if not len(ref) or not len(ink_points):
        return 0.0
    def share(a, b):
        return float(np.mean(cKDTree(b).query(a)[0] <= tolerance_mm * PPM))
    precision, recall = share(ink_points, ref), share(ref, ink_points)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def measure(rec_dir, photo_dir, out):
    record = records.load_json(os.path.join(rec_dir, 'record.json'))
    plan = records.load_json(os.path.join(rec_dir, 'plan.json'))
    run = records.load_json(os.path.join(rec_dir, 'run_plan.json'))
    if not (record and plan and run):
        raise UserError('This drawing has no complete record, so it cannot be measured.')
    pose = records.load_json(os.path.join(photo_dir, 'pose.json'))
    und = cv2.imread(os.path.join(photo_dir, 'undistorted.png'))
    if pose is None or und is None:
        raise UserError('The photo is missing.')
    paper = D.Paper(run['paper'])
    warn = []

    if paper.d.get('sheet_corners_base') and not paper.d.get('verified_edges'):
        # Historical runs may include glare in an apparent edge. Recheck the
        # scale independently of the planned ink, retaining the old frame.
        from .. import papercv, vision
        corners = np.asarray(paper.d['sheet_corners_base']) + paper.d.get('tip_offset_applied', [0, 0])
        try:
            edges = papercv.measured_border(und, vision.Camera.valid_mask(und), vision.Camera(),
                                            pose['reached'], corners)
            sides = np.linalg.norm(np.roll(edges, 1, axis=0) - edges, axis=1)
            paper.d['sheet_size_mm'] = np.sort(sides.reshape(2, 2).mean(axis=0))[::-1].tolist()
            paper.d['verified_edges'] = True
        except RuntimeError:
            warn.append('Could not verify all four edges. Using the original camera scale.')
    H = to_sheet(und.shape, pose['reached'], paper)
    box = np.asarray(plan['box'], float)
    cv = Canvas(box[:2] - MARGIN_MM + 4.0, box[2:] + MARGIN_MM - 4.0)      # Canvas adds 4 mm again
    k = [int(round((box[0] - cv.lo[0]) * PPM)), int(round((cv.hi[1] - box[3]) * PPM))]

    def picture(name):
        p = plan['pictures'].get(name)
        a = cv2.imread(os.path.join(rec_dir, p), cv2.IMREAD_UNCHANGED) if p else None
        if a is None:
            return None
        out_ = cv.blank()
        out_[k[1]:k[1] + a.shape[0], k[0]:k[0] + a.shape[1]] = a[..., 3] > 127
        return out_
    pred, target, letters = picture('ink'), picture('target'), picture('letters')
    ref = target if target is not None else pred
    dark0, grey0 = ink_map(und, H, cv)

    print('step Finding the drawing', flush=True)
    warp, cc, size, moved = line_up(dark0, pred)
    back = lambda img, how=cv2.INTER_LINEAR: cv2.warpAffine(img, warp, (cv.W, cv.H), flags=how | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    dark, grey = back(dark0), back(grey0)
    ys, xs = np.nonzero(pred)
    mid = np.array([xs.mean(), ys.mean()])
    shift = (moved[:, :2] @ mid + moved[:, 2] - mid) / PPM
    full = float(np.percentile(dark[pred > 0], 90))
    if full < 0.15:
        raise UserError('I found no ink where the drawing should be. Is it all in the photo, and is the sheet still in its place?')
    ink = (dark > INK_LEVEL * full).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    gap = cv2.distanceTransform(((pred | ref) == 0).astype(np.uint8), cv2.DIST_L2, 5)
    ink[gap > NEAR_MM * PPM] = 0
    if cc < 0.6:
        warn.append('The drawing hardly matches the plan in the photo, so these numbers are doubtful.')

    print('step Comparing the strokes', flush=True)
    strokes, marks = per_stroke(plan, cv, ink, dark)
    pw, ww = middle_lines(pred)
    pi, wi = middle_lines(ink)
    v = {}
    if len(pw) and len(pi):
        d1, j = cKDTree(pi).query(pw)
        d2, _ = cKDTree(pw).query(pi)
        cap = NEAR_MM * PPM
        v['line_error'] = float((np.minimum(d1, cap).mean() + np.minimum(d2, cap).mean()) / 2 / PPM)
        ok = d1 < WIDTH_PAIR_MM * PPM
        if ok.sum() > 20:
            dw = (wi[j[ok]] - ww[ok]) / PPM
            v['width_error'], v['width_bias'] = float(np.abs(dw).mean()), float(dw.mean())
            v['contrast_plan'], v['contrast_paper'] = contrast(ww), contrast(wi)
    both = np.count_nonzero(ink & ref)
    n_letters = record.get('letters')
    darks = [s['dark'] for s in strokes if s['dark'] is not None]
    third = len(darks) // 3
    pts = [np.asarray(s['pts'], float) for s in plan['strokes']]
    v.update(
        centreline=centreline_f1(ref, pi), similarity=overlap(ink, ref), execution=overlap(ink, pred), planning=overlap(pred, ref) if target is not None else None,
        similarity_original=overlap(ink, letters) if letters is not None else None,
        stroke_similarity=float(np.mean([s['similarity'] for s in strokes])),
        outline=outline_f1(ink, ref, EDGE_TOL_MM * PPM), coverage=both / max(1, np.count_nonzero(ref)),
        spill=1 - both / max(1, np.count_nonzero(ink)),
        strokes=len(strokes), strokes_visible=sum(s['visible'] >= VISIBLE_SHARE for s in strokes),
        strokes_per_letter=len(strokes) / n_letters if n_letters else None,
        line_length=float(sum(np.hypot(*np.diff(p, axis=0).T).sum() for p in pts if len(p) > 1)),
        turning=plan.get('turning') if plan.get('layout') else None,   # old copies (no layout) had no turning figure
        ink_ratio=np.count_nonzero(ink) / max(1, np.count_nonzero(pred)),
        darkness=float(np.median(dark[ink > 0])) if ink.any() else None,
        fading=float(np.median(darks[-third:]) / np.median(darks[:third])) if third >= 3 else None,
        offset=float(np.hypot(*shift)), rotation=abs(math.degrees(math.atan2(moved[1, 0], moved[0, 0]))),
        size_error=100.0 * (size - 1.0) if size else None, alignment=cc,
        time_estimate=record.get('estimate'), time_plan=record.get('time_plan'), project_speed=record.get('speed'),
        pen_height=record.get('pen_height'))
    v.update(from_run(rec_dir, plan))
    if 'time_draw' not in v and record.get('ended'):
        v['time_draw'] = record['ended'] - record['started']
    if n_letters and v.get('time_draw'):
        v['time_per_letter'] = v['time_draw'] / n_letters
    if size and abs(size - 1.0) > LENS_MAX:
        warn.append('The drawing seems %.0f%% too %s.' % (abs(100 * (size - 1)), 'large' if size > 1 else 'small'))
    if v['offset'] > 10:
        warn.append('The drawing is %.0f mm from its planned place. Did the sheet move?' % v['offset'])

    # pictures: only the part with the drawing (the plan's own box, a little larger)
    m = int((MARGIN_MM - 4.0) * PPM)
    crop = (slice(m, cv.H - m), slice(m, cv.W - m))
    white = np.full((cv.H, cv.W, 3), 255, np.uint8)
    r, i = ref > 0, ink > 0
    match = white.copy()
    match[r & i], match[r & ~i], match[~r & i] = (60, 60, 60), (30, 110, 240), (220, 130, 30)      # BGR
    pic = white.copy()
    for s, (win, mk) in zip(strokes, marks):
        col = (120, 120, 120) if s['similarity'] >= GOOD else (40, 170, 240) if s['similarity'] >= FAIR else (40, 40, 210)
        pic[win][mk > 0] = col
    pic[i & ~(cv2.erode(ink, np.ones((3, 3), np.uint8)) > 0)] = (0, 0, 0)     # the outline of the ink on the paper
    os.makedirs(out, exist_ok=True)
    for n, img in (('match', match), ('strokes', pic), ('paper', grey)):
        cv2.imwrite(os.path.join(out, n + '.png'), img[crop], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    order = {k_: None for k_, *_ in records.VALUES}
    order.update({k_: x for k_, x in v.items() if k_ in order})
    return {'ok': True, 'values': order, 'warnings': warn, 'photo': photo_dir, 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'shift_right_up_mm': [float(shift[0]), float(-shift[1])], 'per_stroke': strokes,
            'good': sum(s['similarity'] >= GOOD for s in strokes),
            'poor': sum(s['similarity'] < FAIR for s in strokes)}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    rec, photo = (os.path.abspath(a) for a in sys.argv[1:])
    out = os.path.join(rec, 'photo_' + time.strftime('%Y%m%d_%H%M%S'))
    r = answer(measure, rec, photo, out)
    if r['ok']:
        records.save_json(os.path.join(out, 'report.json'), r)
        records.write_csv()
        print('result %s' % out, flush=True)
    else:
        print('error %s' % r['error'], flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
