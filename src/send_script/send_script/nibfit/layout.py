"""nibfit as the analyzer of nib-faithful layout items (fonts.item_faithful).

The item (a lettering picture, or text in a real font) is rasterised to a 0/1
mask at NIBFIT_PX_PER_MM on the paper, the chisel nib is OUR pen's mark (the
tilted pen's w_thick x w_thin rectangle from fonts.pen_model, i.e. the stroke
model), and generate.trajectory_for fits strokes to the ink (NIBFIT_MODE). The
robot can only re-orient with the pen lifted, so every pen-down keeps one nib
angle (turns=False); each stroke still picks its own angle (NIBFIT_ANGLE_RANGE
around the layout's nib angle).

Image px (x right, y down; a nib yaw a turns the long edge clockwise on screen)
-> item units (y up) -> paper uv. Long edge at -a in units, so on the paper the
nib axis (thin direction, fonts.mark_width) is rotate - a + 90.

The fit itself (5-30 s) is cached on disk (data/cache/nibfit_*.json, keyed by
everything it depends on); placing / turning the item reuses it.

Result = item_faithful's dict: pieces [{'pts', 'tilt', 'nib', 'nib_c', 'opt'}]
plus 'iou' (fit vs the item's own ink), 'n_strokes', 'analyzer', 'mode'.
"""
import hashlib
import json
import math
import os

import numpy as np

from .. import params as P

VERSION = 11                                        # bump when the conversion changes (disk cache)


def item_mask(item, ppm):
    """-> (0/1 mask, to_units(px), px per item unit, box) at about ppm px per paper mm."""
    import cv2
    from .. import fonts as F
    k = float(item.get('size_mm', 20.0))           # mm per item unit
    if item.get('image'):
        ink = F.image_ink(item['image'], item.get('image_px'), item.get('dark'))
        h0, w0 = ink.shape
        h = int(min(max(40, round(k * ppm)), P.NIBFIT_MAX_PX))
        w = max(1, int(round(w0 * h / h0)))
        if (h, w) != ink.shape:
            ink = (cv2.resize(ink.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)
        pad = 6
        mask = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
        mask[pad:pad + h, pad:pad + w] = ink

        def to_units(xy_px):
            xy_px = np.asarray(xy_px, float)
            return np.stack([(xy_px[:, 0] - pad) / h, (h - (xy_px[:, 1] - pad)) / h], 1)
        return mask, to_units, float(h), (0.0, 0.0, w / float(h), 1.0)
    contours, box = F.text_layout(item['text'], item.get('font', F.BUILTIN), item.get('spacing', 0.0),
                                  item.get('line_gap', 1.0), item.get('align', 'left'))
    ext = max(box[2] - box[0], box[3] - box[1], 1e-9)
    ppu = min(k * ppm, P.NIBFIT_MAX_PX / ext)
    mask, to_units = F.rasterize(contours, ppu)
    return mask, to_units, ppu, box


def mark(m, st):
    """-> (long, thin) mm of the mark our pen really leaves: the felt (pen_model) plus
    the ink spread on both sides."""
    if m.get('measured_ink'):
        return m['w_thick'], m['w_thin']
    return m['w_thick'] + 2 * st.get('spread', 0.0), m['w_thin'] + 2 * st.get('spread', 0.0)


def target_mask(item, m, st):
    """item_mask, with the stroke widths mapped onto our pen's range when st['fit_widths']
    (fit.fit_widths: the picture's thin strokes -> the nib's thin width, its thick ones
    -> the nib's thick width, letters keep their size). -> (mask, to_units, ppu, box)"""
    mask, to_units, ppu, box = item_mask(item, st['ppm'])
    if st.get('fit_widths'):
        from .fit import fit_widths
        mm_px = ppu / float(item.get('size_mm', 20.0))
        w_long, w_thin = mark(m, st)
        mask, _ = fit_widths(mask > 0, w_thin * mm_px, w_long * mm_px)
        mask = mask.astype(np.uint8)
    return mask, to_units, ppu, box


def _cache_path(key):
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return P.data_path('cache', 'nibfit_%s.json' % h)


def settings(item, m, pen=None):
    """-> (fit settings, disk cache path) of one item."""
    from .. import fonts as F
    pen = pen or {}
    st = {'ppm': float(pen.get('nibfit_px_per_mm') or P.NIBFIT_PX_PER_MM),
          'rng': float(pen.get('nibfit_angle_range', P.NIBFIT_ANGLE_RANGE)),
          'mode': pen.get('nibfit_mode') or P.NIBFIT_MODE,
          'repair': int(pen.get('nibfit_repair', P.NIBFIT_REPAIR_PASSES)),
          'nib': float(pen.get('nib_deg', 130.0)),
          'split': pen.get('nibfit_split_corners',       # only when strokes have their own angles
                           P.NIBFIT_SPLIT_CORNER_DEG if float(pen.get('nibfit_angle_range', P.NIBFIT_ANGLE_RANGE)) else None),
          'split_cost': float(pen.get('nibfit_split_cost', P.NIBFIT_SPLIT_COST)),
          'turns': bool(pen.get('nibfit_turns', False)),   # nib may turn while down (`draw turn`)
          'fit_widths': bool(pen.get('nibfit_fit_widths', False)),   # stroke widths -> the pen's thin..thick
          'spread': float(pen.get('ink_spread_mm', P.INK_SPREAD_MM)),   # ink past the felt, per side
          'corners': pen.get('nibfit_corner_deg',            # likewise
                             P.NIBFIT_CORNER_DEG if float(pen.get('nibfit_angle_range', P.NIBFIT_ANGLE_RANGE)) else None),
          'reach': bool(pen.get('nibfit_reach',               # likewise
                                P.NIBFIT_REACH_ONLY and float(pen.get('nibfit_angle_range', P.NIBFIT_ANGLE_RANGE))))}
    src = item.get('image')
    stamp = os.path.getmtime(F.image_path(src)) if src and os.path.isfile(F.image_path(src)) else None
    key = dict(st, measured_ink=m.get('measured_ink', False), v=VERSION, stamp=stamp, tol=P.NIBFIT_TOLERANCE_PX, over=P.NIBFIT_OVERDRAW,
               item={k: item.get(k) for k in ('image', 'image_px', 'dark', 'text', 'font', 'spacing', 'line_gap',
                                              'align', 'size_mm')},
               m={k: m[k] for k in ('w_thick', 'w_thin', 'tilt')})
    return st, _cache_path(key)


def is_cached(item, m, pen=None):
    """True if the item's fit is on disk (item_pieces is then quick)."""
    return os.path.isfile(settings(item, m, pen)[1])


def item_pieces(item, m, pen=None, log=None):
    """Nib-faithful pieces of one layout item fitted by nibfit (see module doc).
    m: fonts.pen_model(pen); pen: the layout's pen dict (nib_deg = reference angle).

    Like a scribe, the pen keeps ONE nib angle for the item when the angle range is
    0 (NIBFIT_ANGLE_RANGE); with NIBFIT_AUTO_NIB that angle is chosen among
    NIBFIT_NIB_CANDIDATES (the calligraphic range) by match with the letters minus
    NIBFIT_STROKE_COST per stroke. Pieces come in the fit's own order and direction
    (letters left to right, strokes pulled down), 'ordered': True."""
    pen = dict(pen or {})
    if (float(pen.get('nibfit_angle_range', P.NIBFIT_ANGLE_RANGE)) == 0.0
            and pen.get('nibfit_auto_nib', P.NIBFIT_AUTO_NIB) and 'nibfit_nib_fixed' not in pen):
        best = None
        for nib in P.NIBFIT_NIB_CANDIDATES:
            r = item_pieces(item, m, dict(pen, nib_deg=float(nib), nibfit_nib_fixed=True), log)
            score = r['iou'] - P.NIBFIT_STROKE_COST * len(r['pieces'])
            if best is None or score > best[0]:
                best = (score, r)
        return dict(best[1], auto_nib=True)
    pen.pop('nibfit_nib_fixed', None)
    return _item_pieces(item, m, pen, log)


def _item_pieces(item, m, pen, log=None):
    from .generate import diagnose, trajectory_for
    st, path = settings(item, m, pen)
    ppm, rng, mode, repair, nib_letters = st['ppm'], st['rng'], st['mode'], st['repair'], st['nib']
    fit = None
    if os.path.isfile(path):
        try:
            with open(path) as f:
                fit = json.load(f)
        except (OSError, ValueError):
            fit = None
    mask, to_units, ppu, box = target_mask(item, m, st)
    k = float(item.get('size_mm', 20.0))
    if fit is None:
        mm_px = ppu / k                                 # px per paper mm actually used
        w_long, w_thin = mark(m, st)
        tip = {'shape': 'rectangle', 'width_ratio': w_long * mm_px / min(mask.shape),
               'depth_ratio': w_thin / w_long, 'bevel': 0.0, 'offset_local_px': [0.0, 0.0],
               'reference_angle_deg': 90.0 - nib_letters}
        if log:
            log('nibfit (%s): %d x %d px mask (%.1f px/mm), nib %.1f x %.1f px, angle %.0f +- %.0f deg ...'
                % (mode, mask.shape[1], mask.shape[0], mm_px, w_long * mm_px, w_thin * mm_px,
                   tip['reference_angle_deg'], rng))
        traj, ink = trajectory_for(mask > 0, tip, tip['reference_angle_deg'], rng, 0, P.NIBFIT_TOLERANCE_PX,
                                   P.NIBFIT_OVERDRAW, repair_passes=repair, writing=mode == 'writing', turns=st['turns'],
                                   split_corners=st['split'], split_cost=st['split_cost'], reach=st['reach'],
                                   corners=st['corners'])
        met, _, _ = diagnose(mask > 0, ink)
        fit = {'trajectory': traj, 'metrics': met, 'turns': st['turns']}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = '%s.%d.tmp' % (path, os.getpid())
        with open(tmp, 'w') as f:
            json.dump(fit, f)
        os.replace(tmp, path)                            # never a half-written cache file
    traj = fit['trajectory']

    mid = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    rot = float(item.get('rotate', 0.0))
    a = math.radians(rot)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    c = np.array([item.get('u', 0.0), item.get('v', 0.0)], float)
    pieces = []
    turns = bool(fit.get('turns'))
    for st in traj['strokes']:
        runs, cur = [], []
        for wp in st['waypoints']:                      # pen-down runs with one nib angle each (turns: any)
            if wp['pen'] != 'down' or (cur and not turns and abs(wp['angle_deg'] - cur[-1]['angle_deg']) > 1e-3):
                if cur:
                    runs.append(cur)
                cur = [wp] if wp['pen'] == 'down' else []
                continue
            cur.append(wp)
        if cur:
            runs.append(cur)
        for run in runs:
            xy = np.array([(w['x'], w['y']) for w in run], float)
            yaw = np.degrees(np.unwrap(np.radians([w['angle_deg'] for w in run])))
            d = xy[-1] - xy[0]                          # image px, y down: a scribe pulls strokes down
            if (d[1] < 0) if abs(d[1]) >= abs(d[0]) else (d[0] < 0):   # ... and across left to right
                xy, yaw = xy[::-1], yaw[::-1]
            keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 1e-6]
            uv = ((to_units(xy[keep]) - mid) * k) @ R.T + c
            nibs = rot - yaw[keep] + 90.0                # paper deg, continuous along the stroke
            nibs -= 180.0 * math.floor(nibs[0] / 180.0)
            nib = float(nibs[0])
            pc = {'pts': uv, 'tilt': m['tilt'], 'nib': nib, 'nib_c': nib, 'opt': None,
                  'kind': st.get('type'), 'ordered': True}
            if turns:
                pc['nibs'] = nibs                        # the nib turns along the stroke (`draw turn`)
            pieces.append(pc)
    return {'pieces': pieces, 'iou': float(fit['metrics']['iou']), 'n_strokes': len(traj['strokes']),
            'analyzer': 'nibfit', 'mode': mode, 'nib_deg': nib_letters, 'angle_range': rng, 'err_mm': float('nan'), 'too_wide': 0.0, 'p90_cap': 0.0}
