"""Fit the marker model from a photographed test sheet (`draw markertest`).

  python3 -m send_script.markerfit RUN_DIR PHOTO_DIR      (PHOTO_DIR: `draw photo --photo-z 400 --at ...`)

1. photo -> paper: the camera model (papercv.pixel_to_plane at the photo pose) gives a
   homography pixel -> paper uv; the photo is resampled to a paper raster (R px/mm,
   x = u, y down = -v) as an ink map 0..1 (1 - grey / local paper grey). It is then
   aligned exactly with an affine ECC fit of the planned marks to the ink.
2. every straight stroke: cross sections every 0.25 mm -> width (where the ink is above
   half its plateau), darkness (plateau), centre offset; darkness along the centre line.
3. fits: the mark's long / thin width from the angle fan (w = L |cos rel| + T |sin rel|),
   width + darkness vs speed and pressure, the dry start after a pause (darkness along
   the stroke), the narrowest white gap that stays open, first vs last reference stroke.
-> RUN_DIR/marker_model.json, RUN_DIR/marker_report.png, data/marker_model.json
"""
import json
import math
import os
import sys

import numpy as np

R = 10.0                                # paper raster px per mm


def _paper_raster(und, pose, paper, size):
    """Undistorted photo -> (ink map on the paper raster, grey raster)."""
    import cv2
    from . import papercv, vision
    from . import params as P
    cam = vision.Camera()
    H_img, W_img = und.shape[:2]
    gx, gy = np.meshgrid(np.linspace(0, W_img - 1, 12), np.linspace(0, H_img - 1, 9))
    px = np.c_[gx.ravel(), gy.ravel()]
    base = papercv.pixel_to_plane(cam, px, pose, P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE)
    base = base - np.asarray(paper.d.get('tip_offset_applied', [0.0, 0.0]), float)
    uv = np.array([paper.to_paper(b) for b in base])
    if paper.d.get('verified_edges'):
        centre = np.array(size) / 2
        uv = centre + (uv - centre) * np.array(sorted(P.PAPER_SIZE_MM, reverse=True)) / paper.d['sheet_size_mm']
    ras = np.c_[uv[:, 0] * R, (size[1] - uv[:, 1]) * R]
    Hm, _ = cv2.findHomography(px.astype(np.float32), ras.astype(np.float32))
    shape = (int(size[0] * R), int(size[1] * R))
    grey = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.warpPerspective(grey, Hm, shape, flags=cv2.INTER_LINEAR, borderValue=0)
    valid = cv2.warpPerspective(np.ones_like(grey), Hm, shape, flags=cv2.INTER_NEAREST) > 0
    # local paper grey: a closing removes the ink (strokes and touching pairs < 12 mm), then smooth
    k = int(12 * R) | 1
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), 3 * R)
    ink = np.clip(1.0 - g / np.maximum(bg, 1.0), 0.0, 1.0)
    paper_px = valid & (bg > 0.6 * np.percentile(bg[valid], 90))     # not the dark board beyond the sheet
    paper_px = cv2.erode(paper_px.astype(np.uint8), np.ones((int(R) * 3, int(R) * 3), np.uint8)) > 0
    ink[~paper_px] = 0.0
    return ink, paper_px


def _render(card, size, long_mm, thin_mm):
    """Planned marks on the paper raster (float 0/1)."""
    import cv2
    from .nibfit.sweep import draw_stroke
    img = np.zeros((int(size[1] * R), int(size[0] * R)), np.uint8)
    poly = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.array([long_mm, thin_mm]) * R / 2
    for pc in card:
        wps = [{'x': u * R, 'y': (size[1] - v) * R, 'angle_deg': -(n + 90.0), 'pen': 'down'}
               for (u, v), n in zip(pc['pts'], pc['nibs'])]
        draw_stroke(img, {'waypoints': wps}, poly)
    return img.astype(np.float32)


def _align(ink, pred, mask=None):
    """Affine ECC: warp that maps the photo raster onto the planned raster."""
    import cv2
    warp = np.eye(2, 3, dtype=np.float32)
    # coarse: the translation (the camera model is only good to ~2 cm away from its calibration height)
    a = cv2.GaussianBlur(pred, (0, 0), 1.5 * R)
    b = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), 1.5 * R)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    warp[:, 2] = (dx, dy)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    for sigma, motion in ((1.0, cv2.MOTION_EUCLIDEAN), (0.4, cv2.MOTION_AFFINE)):
        a = cv2.GaussianBlur(pred, (0, 0), sigma * R)
        b = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), sigma * R)
        cc, warp = cv2.findTransformECC(a, b, warp, motion, crit,
                                        None if mask is None else mask.astype(np.uint8), 5)
    out = cv2.warpAffine(ink, warp, (ink.shape[1], ink.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    return out, warp, float(cc)


def _sample(img, u, v, size):
    from scipy import ndimage
    return ndimage.map_coordinates(img, [(size[1] - np.asarray(v)) * R, np.asarray(u) * R], order=1, mode='constant')


def _find_across(ink, p0, d, n, L, size, reach=6.0):
    """Offset across (mm) of the ink blob nearest the planned centre line, from the
    profile averaged over the middle of the stroke."""
    off = np.arange(-reach, reach + 1e-4, 0.05)
    prof = np.zeros(len(off))
    for s in np.linspace(0.3 * L, 0.7 * L, 9):
        q = p0 + d * s + np.outer(off, n)
        prof += _sample(ink, q[:, 0], q[:, 1], size)
    prof /= 9
    on = prof > 0.5 * prof.max()
    runs, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            w = prof[i:j + 1]
            runs.append(((off[i:j + 1] * w).sum() / w.sum(), (j - i + 1) * 0.05))
            i = j + 1
        else:
            i += 1
    if not runs:
        return 0.0
    return float(min(runs, key=lambda r: abs(r[0]))[0])


def measure_line(ink, pc, size, trim=0.2, half=4.5):
    """Straight stroke -> dict(width, dark, offset across (mm, + = left of the direction), shift along
    (mm, from its far end), start_gap (mm of the stroke's start left without ink), the darkness along
    the found centre line from the found start). half: cross sections reach this far (half the spacing)."""
    p0, p1 = np.asarray(pc['pts'][0], float), np.asarray(pc['pts'][-1], float)
    L = float(np.hypot(*(p1 - p0)))
    d = (p1 - p0) / L
    n = np.array([-d[1], d[0]])
    # where the stroke really is: the ink blob nearest the planned middle (landing errors reach a few mm)
    c0 = _find_across(ink, p0, d, n, L, size, reach=max(half, 6.0))
    p0, p1 = p0 + n * c0, p1 + n * c0
    off = np.arange(-half, half + 1e-4, 0.05)
    widths, darks, cents = [], [], []
    for s in np.arange(trim * L, (1 - trim) * L + 1e-9, 0.25):
        q = p0 + d * s + np.outer(off, n)
        prof = _sample(ink, q[:, 0], q[:, 1], size)
        top = np.percentile(prof, 97)
        if top < 0.15:
            continue
        on = prof > 0.5 * top
        near = np.nonzero(on)[0]
        if not len(near):
            continue
        i0 = int(near[np.argmin(np.abs(off[near]))])       # the run at (or nearest) the found centre
        a = i0
        while a > 0 and on[a - 1]:
            a -= 1
        b = i0
        while b < len(on) - 1 and on[b + 1]:
            b += 1
        widths.append((b - a + 1) * 0.05)
        darks.append(top)
        w = prof[a:b + 1]
        cents.append(float((off[a:b + 1] * w).sum() / max(w.sum(), 1e-9)))
    if not widths:
        return {'width': float('nan'), 'dark': 0.0, 'offset': float('nan')}
    c = float(np.median(cents))
    p0 = p0 + n * c
    c = c + c0
    full = float(np.median(darks))
    s_all = np.arange(-6.0, L + 6.0001, 0.1)
    q0 = p0
    along = _sample(ink, q0[0] + d[0] * s_all, q0[1] + d[1] * s_all, size)
    sm = np.convolve(along, np.ones(5) / 5, mode='same')
    inked = np.nonzero(sm > 0.5 * full)[0]
    end = float(s_all[inked[-1]]) if len(inked) else L
    shift = end - L                                     # the far end is always inked: where the stroke landed
    s_rel = s_all - shift                               # distance from where the stroke really started
    first = float(s_rel[inked[0]]) if len(inked) else float('nan')
    return {'width': float(np.median(widths)), 'width_sd': float(np.std(widths)), 'dark': full,
            'offset': c, 'shift': shift, 'start_gap': first, 's': s_rel.tolist(), 'along': along.tolist(), 'length': L}


def clear_test_areas(ink, valid, height):
    """Visible, blank test rectangles in raster coordinates, nearest corners first."""
    import cv2
    h, w = int(height * R), int(48 * R)
    ymax, xmax = ink.shape[0] - h, ink.shape[1] - w
    if min(xmax, ymax) < 0:
        return

    def starts(limit):
        return sorted(set(range(0, limit + 1, int(5 * R))) | {limit, limit // 2})

    def distance(pos):
        y, x = pos
        return min(y, ymax - y)**2 + min(x, xmax - x)**2

    # Summed areas keep the search inexpensive even on a mostly full sheet.
    bad = cv2.integral((~valid).astype(np.uint8))
    marks = cv2.integral((ink > 0.2).astype(np.uint8))
    positions = [(y, x) for y in starts(ymax) for x in starts(xmax)]
    for y, x in sorted(positions, key=distance):
        def count(a):
            return a[y+h, x+w] - a[y+h, x] - a[y, x+w] + a[y, x]
        if count(bad) == 0 and count(marks) <= 0.002 * h * w:
            yield np.s_[y:y+h, x:x+w]


def locate_test_line(ink, line, size):
    """Locate a new 30 mm horizontal mark before sampling its middle.

    The four test rows are 20 mm apart. Limit centre displacement to half
    that spacing so a missing row cannot borrow its neighbour's mark.
    """
    import cv2
    pts = np.asarray(line['pts'], float)
    u, v = pts.mean(axis=0)
    x, y = round(u * R), round((size[1] - v) * R)
    x0, y0 = max(0, x - int(30*R)), max(0, y - int(16*R))
    roi = ink[y0:y+int(16*R), x0:x+int(30*R)]
    mask = (roi > 0.20).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    candidates = []
    for left, top, width, height, _ in stats:
        dx = (left + x0 + width/2 - x) / R
        dy = (top + y0 + height/2 - y) / R
        if (22*R <= width <= 40*R and height <= 12*R
                and abs(dx) <= 11 and abs(dy) < 10):
            candidates.append([dx, -dy])
    if len(candidates) != 1:
        raise ValueError('Cannot isolate one test line near u %.1f, v %.1f mm. Check ink and sheet position.' % (u, v))
    return dict(line, pts=pts + candidates[0])


def measure_widths(ink, card, size):
    """Measure only new ink. Require two continuous, distinct, unclipped marks."""
    widths = []
    for name, line in zip(('thin', 'broad'), card):
        located = locate_test_line(ink, line, size)
        m = measure_line(ink, located, size, half=6.0)
        w = m['width']
        if not 0.2 <= w <= 10 or m['width_sd'] > max(0.25, w * 0.25):
            raise ValueError('Cannot measure a consistent %s stroke. Check the pen and paper.' % name)
        s = np.asarray(m['s'])
        middle = np.asarray(m['along'])[(s >= 6) & (s <= 24)]
        if abs(m['offset']) > 5 or len(middle) < 150 or np.mean(middle > 0.15) < 0.85:
            raise ValueError('Incomplete or displaced %s stroke. Check sheet position and ink.' % name)
        widths.append(round(w, 2))
    thin, thick = widths
    if thick - thin < 0.2:
        raise ValueError('The broad stroke was not clearly wider. Check nib orientation.')
    return dict(w_thin=thin, w_thick=thick)


def pick_tilt(readings, current, margin=0.5):
    """The widest broad stroke, but keep the current tilt unless another is wider by
    more than margin mm: the same tilt has read 3.25 to 4.75 mm broad on different
    runs, so a smaller lead is noise, not a better tilt."""
    best = max(readings, key=lambda r: r['w_thick'])
    kept = [r for r in readings if r['tilt'] == current]
    if kept and best['w_thick'] - kept[0]['w_thick'] <= margin:
        return kept[0]
    return best


def measure_pair(ink, a, b, size):
    """Two parallel strokes -> the white gap between them (mm, 0 = closed) and its darkness dip."""
    p0, p1 = np.asarray(a['pts'][0], float), np.asarray(a['pts'][-1], float)
    q0 = np.asarray(b['pts'][0], float)
    d = (p1 - p0) / np.hypot(*(p1 - p0))
    n = np.array([-d[1], d[0]])
    sep = float((q0 - p0) @ n)
    off = np.linspace(-3.0, sep + 3.0, int((sep + 6.0) / 0.05) + 1)
    gaps, dips = [], []
    L = float(np.hypot(*(p1 - p0)))
    for s in np.arange(0.2 * L, 0.8 * L, 0.25):
        q = p0 + d * s + np.outer(off, n)
        prof = _sample(ink, q[:, 0], q[:, 1], size)
        top = np.percentile(prof, 97)
        mid = (off > 0) & (off < sep)
        dips.append(float(prof[mid].min() / max(top, 1e-6)))
        gaps.append(float(np.count_nonzero(prof[mid] < 0.5 * top) * 0.05))
    return {'gap': float(np.median(gaps)), 'dip': float(np.median(dips)), 'sep': sep}


def fit(run_dir, photo_dir, save_data=True):
    import cv2
    from . import drawing as D
    with open(os.path.join(run_dir, 'plan.json')) as f:
        plan = json.load(f)
    card = plan['card']
    paper = D.Paper(plan['paper'])
    with open(os.path.join(photo_dir, 'pose.json')) as f:
        pose = json.load(f)['reached']
    und = cv2.imread(os.path.join(photo_dir, 'undistorted.png'))
    size = (paper.width, paper.height)
    ink0, paper_px = _paper_raster(und, pose, paper, size)
    pred = _render(card, size, 4.3, 1.1)
    ink, warp, cc = _align(ink0, pred)
    shift = np.hypot(*warp[:, 2]) / R
    res = {'align': {'ecc': cc, 'shift_mm': float(shift), 'warp': warp.tolist()}}

    sec = {}
    for pc in card:
        sec.setdefault(pc['section'], []).append(pc)
    straight = lambda pc: len(pc['pts']) == 2
    meas = {}
    half = {'ref1': 5.0, 'ref2': 5.0, 'fan': 4.5, 'speed': 4.5, 'press': 5.0, 'pause': 5.5}
    for name in half:
        meas[name] = [(pc['value'], measure_line(ink, pc, size, half=half[name])) for pc in sec.get(name, []) if straight(pc)]
    # landing: where each thick test stroke really is vs its pen orientation C
    cs = plan.get('stroke_c')
    land = []
    if cs:
        for pc, c in zip(card, cs):
            if pc['section'] in half and len(pc['pts']) == 2:
                m = measure_line(ink, pc, size, half=half[pc['section']])
                if np.isfinite(m.get('offset', np.nan)):
                    land.append({'section': pc['section'], 'value': pc['value'], 'c': c[0], 'across': m['offset'],
                                 'along': m['shift']})
    res['landing'] = land

    # mark size from the fan: w = L |cos rel| + T |sin rel|
    rel = np.radians([v for v, _ in meas['fan']])
    w = np.array([m['width'] for _, m in meas['fan']])
    ok = np.isfinite(w)
    A = np.c_[np.abs(np.cos(rel)), np.abs(np.sin(rel))][ok]
    (L_, T_), *_ = np.linalg.lstsq(A, w[ok], rcond=None)
    rect_rms = float(np.sqrt(np.mean((A @ [L_, T_] - w[ok]) ** 2)))
    # a rounded felt: w = ((L |cos|)^p + (T |sin|)^p)^(1/p)  (p 1: sharp rectangle, 2: ellipse)
    from scipy.optimize import least_squares
    fw = lambda x, r: ((x[0] * np.abs(np.cos(r))) ** x[2] + (x[1] * np.abs(np.sin(r))) ** x[2]) ** (1 / x[2])
    sol = least_squares(lambda x: fw(x, rel[ok]) - w[ok], [L_, T_, 1.5], bounds=([1, 0.2, 1.0], [8, 3, 6]))
    L_, T_, p_ = sol.x
    res['mark'] = {'long_mm': float(L_), 'thin_mm': float(T_), 'roundness_p': float(p_),
                   'fan_rms_mm': float(np.sqrt(np.mean(sol.fun ** 2))), 'rect_rms_mm': rect_rms,
                   'fan': [(float(v), m['width'], m['dark']) for v, m in meas['fan']]}
    from . import params as P
    res['speed'] = [(float(v), m['width'], m['dark']) for v, m in meas['speed']]
    res['press'] = [(float(v), m['width'], m['dark']) for v, m in meas['press']]
    res['ref'] = {'first': (meas['ref1'][0][1]['width'], meas['ref1'][0][1]['dark']),
                  'last': (meas['ref2'][0][1]['width'], meas['ref2'][0][1]['dark'])}
    # dry start: darkness along the stroke vs its own plateau; distance to 90 %
    dry = []
    for v, m in meas['pause'] + [('first', meas['ref1'][0][1])]:
        s, a = np.array(m['s']), np.array(m['along'])
        full = m['dark']
        x = np.convolve(a, np.ones(5) / 5, mode='same')
        reach = s[(s > m['start_gap']) & (x >= 0.9 * full)]
        dry.append({'pause_s': v, 'start_gap_mm': m['start_gap'],
                    'mm_to_90': float(reach[0]) if len(reach) else float('nan'), 'dark': full})
    res['dry_start'] = dry
    # gaps
    for name in ('gap_thick', 'gap_thin'):
        ps = sec.get(name, [])
        res[name] = [dict(nominal=float(a['value']), **measure_pair(ink, a, b, size)) for a, b in zip(ps[::2], ps[1::2])]
    for name in ('gap_thick', 'gap_thin'):
        open_ = [g['nominal'] for g in res[name] if g['gap'] > 0.05 and g['dip'] < 0.5]
        res[name + '_min_open'] = min(open_) if open_ else None
    # corners and arcs: match of the fitted model's mark with the ink
    fitted = _render(card, size, L_, T_) > 0
    seen = ink > 0.5 * np.percentile(ink[fitted], 90)
    shapes = []
    for name in ('corner', 'arc'):
        for pc in sec.get(name, []):
            one = _render([pc], size, L_, T_) > 0
            ys, xs = np.nonzero(one)
            box = (slice(max(0, ys.min() - 30), ys.max() + 30), slice(max(0, xs.min() - 30), xs.max() + 30))
            pm, sm = one[box], seen[box]
            shapes.append({'section': name, 'value': pc['value'], 'iou': float((pm & sm).sum() / max((pm | sm).sum(), 1)),
                           'missing_mm2': float((pm & ~sm).sum() / R ** 2), 'extra_mm2': float((sm & ~pm).sum() / R ** 2)})
    res['shapes'] = shapes
    with open(os.path.join(run_dir, 'marker_model.json'), 'w') as f:
        json.dump(res, f, indent=1)
    _report(run_dir, res, ink, fitted, meas)
    if save_data:
        from . import params as P
        out = dict(res, run=run_dir, photo=photo_dir)
        with open(P.data_path('marker_model.json'), 'w') as f:
            json.dump(out, f, indent=1)
    return res


def _report(run_dir, res, ink, fitted, meas):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 11))
    ax = fig.add_subplot(2, 3, (1, 4))
    rgb = np.dstack([1 - ink] * 3)
    edge = fitted ^ np.pad(fitted, 1)[1:-1, :-2]
    rgb[edge] = (1, 0, 0)
    ax.imshow(rgb)
    ax.set_title('photo on the paper raster (ink), red: fitted model mark outline')
    ax.axis('off')
    ax = fig.add_subplot(2, 3, 2)
    fan = np.array(res['mark']['fan'])
    r = np.linspace(0, 180, 181)
    ax.plot(fan[:, 0], fan[:, 1], 'o', label='measured')
    L_, T_ = res['mark']['long_mm'], res['mark']['thin_mm']
    p_ = res['mark']['roundness_p']
    rr = np.radians(r)
    ax.plot(r, ((L_ * np.abs(np.cos(rr))) ** p_ + (T_ * np.abs(np.sin(rr))) ** p_) ** (1 / p_), '-',
            label='fit: long %.2f, thin %.2f mm, roundness p %.1f' % (L_, T_, p_))
    ax.plot(r, L_ * np.abs(np.cos(rr)) + T_ * np.abs(np.sin(rr)), ':', color='grey', label='sharp rectangle')
    ax.set_xlabel('stroke vs nib axis (deg)')
    ax.set_ylabel('width (mm)')
    ax.legend()
    ax.set_title('angle fan')
    ax = fig.add_subplot(2, 3, 3)
    sp = np.array(res['speed'])
    ax.plot(sp[:, 0], sp[:, 1], 'o-', label='width (mm)')
    ax2 = ax.twinx()
    ax2.plot(sp[:, 0], sp[:, 2], 's--', color='C1', label='darkness')
    ax.set_xlabel('speed (mm/s)')
    ax.set_ylabel('width (mm)')
    ax2.set_ylabel('darkness')
    ax.set_title('speed ladder (o width, s darkness)')
    ax = fig.add_subplot(2, 3, 5)
    for v, m in meas['pause'] + [('first stroke', meas['ref1'][0][1])]:
        s, a = np.array(m['s']), np.array(m['along'])
        ax.plot(s, a, label='pause %s s' % v if not isinstance(v, str) else v)
    ax.set_xlim(-3, 20)
    ax.set_xlabel('mm from the stroke start')
    ax.set_ylabel('darkness on the centre line')
    ax.legend(fontsize=8)
    ax.set_title('dry start')
    ax = fig.add_subplot(2, 3, 6)
    for name, mk in (('gap_thick', 'o-'), ('gap_thin', 's-')):
        g = res[name]
        ax.plot([x['nominal'] for x in g], [x['gap'] for x in g], mk, label=name)
    ax.plot([0, 2], [0, 2], 'k:', lw=0.8)
    ax.set_xlabel('planned gap, felt edge to felt edge (mm)')
    ax.set_ylabel('white gap on the paper (mm)')
    ax.legend()
    ax.set_title('gap combs')
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, 'marker_report.png'), dpi=80)


def _arm_offset(ink, a, b, size):
    """Offset across (mm, + = left) of a cross arm a -> b, from its two halves (the middle,
    where the other arm crosses, left out)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    offs = []
    for s0, s1 in ((0.05, 0.35), (0.65, 0.95)):
        m = measure_line(ink, {'pts': [a + (b - a) * s0, a + (b - a) * s1]}, size, trim=0.0, half=3.0)
        if np.isfinite(m['offset']):
            offs.append(m['offset'])
    return float(np.mean(offs)) if offs else float('nan')


def validated_correction(result, tilt, compact=False):
    """Reject incomplete angle coverage, unreliable registration and poor fits."""
    fit = result['residual_fit']
    new = result['new_correction']
    cells = [r for r in result['cells'] if np.all(np.isfinite(r['e_base']))]
    quadrants = {int(r['c'] % 360 // 90) for r in cells}
    delta = np.linalg.norm(fit['t_base']) + np.linalg.norm(fit['d_base'])
    extent = np.linalg.norm(new['t_base']) + np.linalg.norm(new['d_base'])
    if not (len(cells) >= (4 if compact else 16) and len(quadrants) == 4 and result['align']['ecc'] >= 0.4
            and fit['rms_mm'] <= 1.0 and fit['rms_mm'] < fit['raw_rms_mm']
            and delta <= 6 and extent <= 9):
        raise ValueError('Pen position fit uncertain. Previous correction kept. See lean_fit.json.')
    return dict(tilt=tilt, t_base=new['t_base'], d_base=new['d_base'],
                fit_resid_mm=fit['rms_mm'], samples=len(cells))


def fit_lean(run_dir, photo_dir, plot=True):
    """The lean test (`draw leantest`): per cell, the thick strokes and hairlines of both twins
    against the vertical-pen '+' -> landing e(C) (the residual after the correction the plan
    already had) and widths vs C; fit e = t + R(C) d in base XY."""
    import cv2
    from . import drawing as D
    with open(os.path.join(run_dir, 'plan.json')) as f:
        plan = json.load(f)
    card, cs = plan['card'], plan['stroke_c']
    paper = D.Paper(plan['paper'])
    with open(os.path.join(photo_dir, 'pose.json')) as f:
        pose = json.load(f)['reached']
    und = cv2.imread(os.path.join(photo_dir, 'undistorted.png'))
    size = (paper.width, paper.height)
    ink0, _ = _paper_raster(und, pose, paper, size)
    ink, warp, cc = _align(ink0, _render(card, size, 4.3, 1.1))
    return fit_offsets(run_dir, plan, paper, ink, warp, cc, plot)


def fit_offsets(run_dir, plan, paper, ink, warp, cc, plot=False):
    card, cs = plan['card'], plan['stroke_c']
    size = (paper.width, paper.height)
    res = {'align': {'ecc': cc, 'shift_mm': float(np.hypot(*warp[:, 2]) / R)}}
    cross = {}
    for pc in card:
        if pc['section'] == 'vcross':
            cross.setdefault(pc['value'], []).append(pc)
    X = {}
    for k, (h, v) in cross.items():                     # h: +u arm (offset = v), v: -v arm (offset = +u)
        X[k] = np.array([_arm_offset(ink, *v['pts'], size), _arm_offset(ink, *h['pts'], size)])
    rows = {}
    for pc, c in zip(card, cs):
        if pc['section'] not in ('thick', 'hair'):
            continue
        k = pc['value']
        n = math.radians(pc['n'])
        d = np.array([math.cos(n), math.sin(n)])
        m_ = np.array([-d[1], d[0]])
        r = rows.setdefault((k, pc['twin']), {'cell': k, 'twin': pc['twin'], 'c': c[0], 'n': pc['n']})
        me = measure_line(ink, pc, size, half=4.0 if pc['section'] == 'thick' else 3.0)
        if pc['section'] == 'thick':                    # direction d, left = m: offset across = along m
            r['across'] = me['offset'] - X[k] @ m_
            r['w_thick'] = me['width']
        else:                                           # direction m, left = -d
            r['along'] = -me['offset'] - X[k] @ d
            r['w_hair'] = me['width']
    out = []
    for r in rows.values():
        n = math.radians(r['n'])
        d = np.array([math.cos(n), math.sin(n)])
        m_ = np.array([-d[1], d[0]])
        e_uv = r.get('along', np.nan) * d + r.get('across', np.nan) * m_
        r['e_uv'] = e_uv.tolist()
        r['e_base'] = (e_uv[0] * paper.ex[:2] + e_uv[1] * paper.ey[:2]).tolist()
        out.append(r)
    out.sort(key=lambda r: r['c'])
    res['cells'] = out
    ok = [r for r in out if np.all(np.isfinite(r['e_base']))]
    if len(ok) < 4:
        raise ValueError('Too few clear pen marks to measure position')
    # e = t + R(C) d: [1 0 cos -sin; 0 1 sin cos] [tx ty dx dy]
    A, y = [], []
    for r in ok:
        a = math.radians(r['c'])
        A += [[1, 0, math.cos(a), -math.sin(a)], [0, 1, math.sin(a), math.cos(a)]]
        y += list(r['e_base'])
    A, y = np.array(A), np.array(y)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = (y - A @ sol).reshape(-1, 2)
    res['residual_fit'] = {'t_base': sol[:2].tolist(), 'd_base': sol[2:].tolist(),
                           'rms_mm': float(np.sqrt((resid ** 2).sum(1).mean())),
                           'raw_rms_mm': float(np.sqrt((y.reshape(-1, 2) ** 2).sum(1).mean())), 'n': len(ok)}
    old = plan.get('tilt_correction') or {'t_base': [0.0, 0.0], 'd_base': [0.0, 0.0]}
    res['new_correction'] = {'t_base': (np.asarray(old['t_base']) + sol[:2]).tolist(),
                             'd_base': (np.asarray(old['d_base']) + sol[2:]).tolist(), 'old': old}
    # widths vs C: w = a + b cos C + c sin C
    for key in ('w_thick', 'w_hair'):
        q = [(math.radians(r['c']), r[key]) for r in out if np.isfinite(r.get(key, np.nan))]
        if len(q) >= 4:
            a_, w_ = np.array(q).T
            B = np.c_[np.ones_like(a_), np.cos(a_), np.sin(a_)]
            s_, *_ = np.linalg.lstsq(B, w_, rcond=None)
            res[key] = {'mean': float(s_[0]), 'amp': float(np.hypot(s_[1], s_[2])),
                        'widest_at_c': float(math.degrees(math.atan2(s_[2], s_[1]))),
                        'rms': float(np.std(w_ - B @ s_)), 'min': float(w_.min()), 'max': float(w_.max())}
    with open(os.path.join(run_dir, 'lean_fit.json'), 'w') as f:
        json.dump(res, f, indent=1)
    if plot:
        _lean_report(run_dir, res, ink, card, size)
    return res


def _lean_report(run_dir, res, ink, card, size):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].imshow(1 - ink, cmap='gray', extent=(0, size[0], 0, size[1]))
    for pc in card:
        p = np.array(pc['pts'])
        ax[0].plot(p[:, 0], p[:, 1], 'r-', lw=0.6)
    ax[0].set_xlim(0, 160)
    ax[0].set_ylim(0, size[1])
    ax[0].set_title('ink (black) vs planned centre lines (red)')
    cs = np.array([r['c'] for r in res['cells']])
    e = np.array([r['e_base'] for r in res['cells']])
    rf = res['residual_fit']
    cc = np.linspace(cs.min(), cs.max(), 200)
    a = np.radians(cc)
    t, d = np.array(rf['t_base']), np.array(rf['d_base'])
    model = t + np.c_[np.cos(a) * d[0] - np.sin(a) * d[1], np.sin(a) * d[0] + np.cos(a) * d[1]]
    for j, lab in enumerate('xy'):
        ax[1].plot(cs, e[:, j], 'o', label='base %s measured' % lab)
        ax[1].plot(cc, model[:, j], '-', label='base %s: t + R(C) d' % lab)
    ax[1].axhline(0, color='k', lw=0.5)
    ax[1].set_xlabel('C (deg)')
    ax[1].set_ylabel('landing vs the vertical pen (mm)')
    ax[1].set_title('landing (rms %.2f -> %.2f mm after the fit)' % (rf['raw_rms_mm'], rf['rms_mm']))
    ax[1].legend(fontsize=8)
    for key, mk in (('w_thick', 'o'), ('w_hair', 's')):
        ax[2].plot(cs, [r.get(key, np.nan) for r in res['cells']], mk + '-', label=key)
    ax[2].set_xlabel('C (deg)')
    ax[2].set_ylabel('width (mm)')
    ax[2].legend()
    ax[2].set_title('mark width vs C')
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, 'lean_report.png'), dpi=90)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == '--lean':
        res = fit_lean(argv[1], argv[2])
        print('alignment: ECC %.3f, shift %.2f mm' % (res['align']['ecc'], res['align']['shift_mm']))
        for r in res['cells']:
            print('C %6.1f %s: landing base (%+.2f, %+.2f) mm, thick %.2f, hair %.2f'
                  % (r['c'], r['twin'], *r['e_base'], r.get('w_thick', np.nan), r.get('w_hair', np.nan)))
        rf = res['residual_fit']
        print('residual landing fit t %s d %s: rms %.2f -> %.2f mm (n %d)'
              % (np.round(rf['t_base'], 2), np.round(rf['d_base'], 2), rf['raw_rms_mm'], rf['rms_mm'], rf['n']))
        nc = res['new_correction']
        print('correction: t %s d %s -> t %s d %s' % (np.round(nc['old']['t_base'], 2), np.round(nc['old']['d_base'], 2),
                                                     np.round(nc['t_base'], 2), np.round(nc['d_base'], 2)))
        for k in ('w_thick', 'w_hair'):
            if k in res:
                print('%s: mean %.2f, +-%.2f (widest at C %.0f), rest rms %.2f, range %.2f..%.2f' % (
                    k, res[k]['mean'], res[k]['amp'], res[k]['widest_at_c'], res[k]['rms'], res[k]['min'], res[k]['max']))
        return
    res = fit(argv[0], argv[1])
    m = res['mark']
    print('alignment: ECC %.3f, shift %.2f mm' % (res['align']['ecc'], res['align']['shift_mm']))
    print('mark: long %.2f mm, thin %.2f mm, roundness p %.2f (fan rms %.2f; sharp rectangle rms %.2f)'
          % (m['long_mm'], m['thin_mm'], m['roundness_p'], m['fan_rms_mm'], m['rect_rms_mm']))
    print('fan widths:', ' '.join('%g:%.2f' % (v, w) for v, w, _ in m['fan']))
    for k in ('speed', 'press'):
        print(k, ' '.join('%g: w %.2f d %.2f' % t for t in res[k]))
    print('reference first w %.2f d %.2f, last w %.2f d %.2f' % (*res['ref']['first'], *res['ref']['last']))
    for d in res['dry_start']:
        print('dry start pause %s: first ink %.1f mm after the start, 90%% at %.1f mm (full %.2f)'
              % (d['pause_s'], d['start_gap_mm'], d['mm_to_90'], d['dark']))
    for l in res['landing']:
        print('landing %s %g: C %.0f across %+.2f along %+.2f' % (l['section'], l['value'], l['c'], l['across'], l['along']))
    for k in ('gap_thick', 'gap_thin'):
        print(k, ' '.join('%.1f->%.2f(dip %.2f)' % (g['nominal'], g['gap'], g['dip']) for g in res[k]),
              ' min open', res[k + '_min_open'])
    for s in res['shapes']:
        print('%s %g: iou %.2f, missing %.1f mm2, extra %.1f mm2' % (s['section'], s['value'], s['iou'], s['missing_mm2'], s['extra_mm2']))


if __name__ == '__main__':
    main()
