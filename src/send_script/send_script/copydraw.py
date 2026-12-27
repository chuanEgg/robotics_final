"""`draw copy`: photograph what someone drew on the sheet and draw a copy of it beside it.

1. the drawing: the overview photo of the sheet -> the ink blocks (as `draw mimic`: block 1 =
   the most ink, --block N for another, --sample-box X0,Y0,X1,Y1 sheet mm) -> a close-up from
   as low as it still fits -> the drawing cut out upright at a known scale (px per mm).
   Offline: --sample-image IMG --sample-px-per-mm K (a photo or scan) and --center U,V.
2. its ink: darkness relative to the local paper -> 0/1 mask, specks removed, cropped.
3. where: the same size (--scale F to resize), right of the original, else under it, above
   it, left of it - the first place inside the drawable area that keeps COPY_GAP_MM clear of
   it; or --center U,V.
4. how (--copy-style):
     line    (default) the ink's centre lines, drawn with the pen vertical: a line drawing
             is copied line for line
     chisel  the ink's shape fitted with the turning chisel (nibfit, widths mapped onto the
             pen), like the lettering: for bold, filled drawings
5. RUN/copy_preview.png (what was seen, the mask, the planned copy on the sheet), then drawn
   with the `draw turn` executor (it asks once before the pen goes down).
--look-only stops after step 2 (RUN/ink.png + copy.json): the drawing interface then places the
copy like a picture, on a new sheet or beside the original, and draws it as a layout.
"""
import json
import math
import os

import numpy as np

from . import params as P
from .robot import RobotError

COPY_GAP_MM = 10.0              # free space between the original and the copy
COPY_MIN_SPECK_MM2 = 0.4        # ink blobs smaller than this are dirt / noise
COPY_PALE = 0.6                 # ink blobs paler than this x the ink's darkness are shadows
COPY_EDGE_MIN_MM = 60.0         # a straight blob this long reaching the picture's border is a paper edge
COPY_EDGE_STRAIGHT = 0.06       # ... straight: its width spread below this x its length spread
COPY_BORDER_MM = 6.0            # ... reaching: within this of the picture's border
COPY_STEP_MM = 1.0              # centre lines resampled to about this step
COPY_STYLES = ('line', 'chisel')
COPY_CHISEL_PEN = {'mode': 'nib', 'nib_deg': 130.0, 'analyzer': 'nibfit', 'nibfit_angle_range': 45.0,
                   'nibfit_px_per_mm': 8.0, 'nibfit_turns': True, 'nibfit_fit_widths': True}


def ink_mask(img, k):
    """Upright photo / scan (BGR or grey) at k px/mm -> 0/1 ink mask cropped to the ink,
    and the ink darkness (0..1) it came from."""
    import cv2
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    win = int(2 * round(P.CANVAS_BG_MM * k / 2) + 1)
    bg = cv2.dilate(g, np.ones((5, 5), np.uint8))                 # the paper around the ink
    bg = cv2.medianBlur(bg.astype(np.uint8), min(win, 255)).astype(np.float32)
    dark = np.clip(1.0 - g / np.maximum(bg, 1.0), 0.0, 1.0)
    dark = cv2.GaussianBlur(dark, (0, 0), max(0.5, 0.08 * k))
    thr, _ = cv2.threshold((dark * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(thr / 255.0, P.PENGPT_INK_THR * 0.8)                # a clean sheet must not turn into ink
    m = (dark > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = np.zeros(n, bool)
    small[1:] = st[1:, 4] < COPY_MIN_SPECK_MM2 * k * k
    # shadows (a card's edge, a fold) are greyer than pen ink: keep blobs nearly as dark as the ink
    tone = np.zeros(n)
    for i in range(1, n):
        if not small[i]:
            tone[i] = float(np.percentile(dark[lab == i], 75))
    ink_tone = np.percentile(tone[1:][~small[1:]], 75) if (~small[1:]).any() else 0.0
    pale = np.zeros(n, bool)
    pale[1:] = tone[1:] < COPY_PALE * ink_tone
    # the edge of a card / sheet lying on the paper: a long straight line running out of the picture
    edge = np.zeros(n, bool)
    Hm, Wm = m.shape
    bd = COPY_BORDER_MM * k
    for i in range(1, n):
        if small[i] or pale[i] or max(st[i, 2], st[i, 3]) < COPY_EDGE_MIN_MM * k:
            continue
        ys_, xs_ = np.nonzero(lab == i)
        q = np.c_[xs_, ys_].astype(float)
        sv = np.linalg.svd(q - q.mean(0), compute_uv=False) / math.sqrt(len(q))
        touches = xs_.min() < bd or ys_.min() < bd or xs_.max() > Wm - 1 - bd or ys_.max() > Hm - 1 - bd
        edge[i] = sv[1] < COPY_EDGE_STRAIGHT * sv[0] and touches
    m[(small | pale | edge)[lab]] = 0
    ys, xs = np.nonzero(m)
    if not len(xs):
        raise RobotError('no ink found in the picture (threshold %.2f)' % thr)
    pad = int(math.ceil(k))
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, m.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, m.shape[1])
    return m[y0:y1, x0:x1], dark[y0:y1, x0:x1]


def line_pieces(mask, k, scale, centre):
    """Ink mask (rows down, k px/mm) -> centre-line strokes in paper uv mm, drawn with the
    pen vertical, the mask's centre at `centre`, scaled by `scale`."""
    from . import fonts as F
    H, W = mask.shape
    mid = np.array([W / 2.0, H / 2.0])
    to_mm = lambda px: (np.asarray(px, float) - mid) * np.array([1.0, -1.0]) / k   # x right, y up
    out = []
    for pts, _w in F.skeleton_mask(mask.astype(np.uint8), to_mm, k):
        pts = np.asarray(pts, float) * scale + centre
        if len(pts) == 1:                                      # a dot: a tiny upright dash
            pts = np.array([pts[0] + (0.0, 0.4), pts[0] - (0.0, 0.4)])
        keep = [0]
        for j in range(1, len(pts)):
            if np.hypot(*(pts[j] - pts[keep[-1]])) >= COPY_STEP_MM or j == len(pts) - 1:
                keep.append(j)
        pts = pts[keep]
        if len(pts) >= 2:
            out.append({'pts': pts, 'nibs': np.zeros(len(pts)), 'tilt': 0.0})
    return out


def chisel_pieces(mask, k, scale, centre, path):
    """Ink mask -> the turning chisel's strokes (nibfit on the mask, saved as the picture
    `path`, as a picture item)."""
    import cv2
    from . import fonts as F
    cv2.imwrite(path, np.where(mask > 0, 0, 255).astype(np.uint8))
    item = {'image': path, 'image_px': int(mask.shape[0]), 'text': '', 'style': 'faithful',
            'size_mm': mask.shape[0] / k * scale, 'u': float(centre[0]), 'v': float(centre[1]), 'rotate': 0.0}
    res = F.item_faithful(item, COPY_CHISEL_PEN)
    return [pc for pc in res['pieces'] if len(pc['pts'])], item


def _reachable(paper, uv):
    """The vertical pen can reach paper point uv (and PEN_SAFE_DZ above it)."""
    from . import task
    x, y = paper.to_base(uv)
    return bool(task.reachable(x, y)[0])


def place(size, orig_uv, paper):
    """Copy size (w, h) mm, the original's corners (paper uv) -> the copy's centre (uv):
    right of / under / above / left of the original, inside the drawable area and the arm's
    reach."""
    w, h = size
    m = P.PEN_MARGIN_MM
    lo, hi = orig_uv.min(0), orig_uv.max(0)
    mid = (lo + hi) / 2
    cands = [('right of', (hi[0] + COPY_GAP_MM + w / 2, mid[1])),
             ('under', (mid[0], lo[1] - COPY_GAP_MM - h / 2)),
             ('above', (mid[0], hi[1] + COPY_GAP_MM + h / 2)),
             ('left of', (lo[0] - COPY_GAP_MM - w / 2, mid[1]))]
    for where, (cu, cv) in cands:
        # slide along the sheet if it pokes out at the far ends, but never onto the original
        cu = min(max(cu, m + w / 2), paper.width - m - w / 2)
        cv = min(max(cv, m + h / 2), paper.height - m - h / 2)
        box = np.array([[cu - w / 2, cv - h / 2], [cu + w / 2, cv + h / 2]])
        inside = (box[0] >= m - 1e-6).all() and box[1, 0] <= paper.width - m + 1e-6 and box[1, 1] <= paper.height - m + 1e-6
        clear = (box[0, 0] >= hi[0] + COPY_GAP_MM - 1e-6 or box[1, 0] <= lo[0] - COPY_GAP_MM + 1e-6
                 or box[0, 1] >= hi[1] + COPY_GAP_MM - 1e-6 or box[1, 1] <= lo[1] - COPY_GAP_MM + 1e-6)
        reach = all(_reachable(paper, q) for q in
                    [(box[i, 0], box[j, 1]) for i in (0, 1) for j in (0, 1)] + [(cu, cv)])
        if inside and clear and reach:
            return np.array([cu, cv]), where
    raise RobotError('a %.0f x %.0f mm copy fits nowhere beside the original (inside the sheet and the arm\'s '
                     'reach): --scale smaller or --center U,V'
                     % (w, h))


def preview(path, sample, dark, mask, pieces, paper, orig_uv, centre, size, style):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 6), gridspec_kw={'width_ratios': [1, 1, 1.6]})
    ax[0].imshow(sample if sample.ndim == 2 else sample[..., ::-1], cmap='gray')
    ax[0].set_title('1  what the camera saw')
    ax[1].imshow(1 - mask, cmap='gray')
    ax[1].set_title('2  its ink: %.0f x %.0f mm' % (mask.shape[1] / size[2], mask.shape[0] / size[2]))
    a = ax[2]
    a.add_patch(plt.Rectangle((0, 0), paper.width, paper.height, fill=False, color='0.6'))
    if orig_uv is not None:
        q = np.r_[orig_uv, orig_uv[:1]]
        a.plot(q[:, 0], q[:, 1], '--', color='tab:blue', label='the original')
    for i, pc in enumerate(pieces):
        p = np.asarray(pc['pts'])
        a.plot(p[:, 0], p[:, 1], '-', color='k', lw=1.2 if style == 'line' else 3.0, solid_capstyle='butt')
    w, h = size[:2]
    a.add_patch(plt.Rectangle((centre[0] - w / 2, centre[1] - h / 2), w, h, fill=False, color='tab:red', ls=':',
                              label='the copy (%s pen)' % ('vertical' if style == 'line' else 'chisel')))
    a.set_xlim(-5, paper.width + 5)
    a.set_ylim(-5, paper.height + 5)
    a.set_aspect('equal')
    a.legend(loc='upper right', fontsize=8)
    a.set_title('3  the copy on the sheet: %d strokes' % len(pieces))
    for x in ax[:2]:
        x.set_xticks([])
        x.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def look(dr, paper, mask, k, orig_uv):
    """--look-only: the drawing is photographed and its ink saved (RUN/ink.png); where and how
    large to draw the copy is chosen later (the drawing interface: a new sheet, or beside it).
    -> RUN/copy.json: px_per_mm, the ink's size in mm, the original's corners on this sheet
    (paper uv) and the first free place beside it (None if there is none)."""
    ys, xs = np.nonzero(mask)
    size = [float(xs.max() - xs.min() + 1) / k, float(ys.max() - ys.min() + 1) / k]
    beside = where = None
    if orig_uv is not None:
        try:
            c, where = place((size[0], size[1]), orig_uv, paper)
            beside = c.tolist()
        except RobotError as exc:
            dr.note('no room for a same-size copy beside the drawing on this sheet: %s' % exc)
    info = {'px_per_mm': float(k), 'ink_mm': size, 'image': os.path.join(dr.run_dir, 'ink.png'),
            'original_uv': None if orig_uv is None else np.asarray(orig_uv, float).tolist(),
            'beside': beside, 'where': where, 'paper_mtime': os.path.getmtime(P.data_path('paper.json'))}
    with open(os.path.join(dr.run_dir, 'copy.json'), 'w') as f:
        json.dump(info, f, indent=1)
    dr.note('the drawing: %.0f x %.0f mm of ink (%.1f px/mm)%s' % (size[0], size[1], k, (', room for the copy %s it'
                                                                                         % where) if where else ''))
    dr.note('copy photographed: %s' % dr.run_dir)


def run(dr):
    import cv2
    from .pengpt import mimic as MM
    o = dr.opts
    style = o.copy_style or 'line'
    if style not in COPY_STYLES:
        raise RobotError('--copy-style %s: use %s' % (style, ' or '.join(COPY_STYLES)))
    if o.copy_from:                                            # draw what an earlier run planned
        path = os.path.join(o.copy_from, 'copy_pieces.json')
        if not os.path.isfile(path):
            raise RobotError('no %s (plan it first: draw copy --plan-only)' % path)
        with open(path) as f:
            saved = json.load(f)
        pieces = [dict(pc, pts=np.asarray(pc['pts'], float), nibs=np.asarray(pc.get('nibs') or [pc['nib']] * len(pc['pts']), float)) for pc in saved['pieces']]
        dr.note('the copy planned in %s: %s style, %d strokes' % (o.copy_from, saved['style'], len(pieces)))
        dr.turn(pieces=pieces, name='copy_' + saved['style'])
        return
    dr.make_dir('copy')
    paper = dr.paper()
    orig_uv = None
    if o.sample_image:                                         # a photo / scan instead of the camera
        sample = cv2.imread(o.sample_image)
        if sample is None:
            raise RobotError('cannot read %s' % o.sample_image)
        if not o.sample_px_per_mm:
            raise RobotError('--sample-image needs --sample-px-per-mm (its scale)')
        k = float(o.sample_px_per_mm)
        if o.center is None and not getattr(o, 'look_only', False):
            raise RobotError('--sample-image needs --center U,V (where to draw the copy)')
    else:
        sample, k, box, rmap = MM.photograph_writing(dr, paper, 0.0)
        orig_uv = rmap.to_uv(MM.box_corners(box, 0.0))
    cv2.imwrite(os.path.join(dr.run_dir, 'sample.png'), sample)
    mask, dark = ink_mask(sample, k)
    cv2.imwrite(os.path.join(dr.run_dir, 'ink.png'), np.where(mask > 0, 0, 255).astype(np.uint8))
    if getattr(o, 'look_only', False):
        look(dr, paper, mask, k, orig_uv)
        return
    scale = float(o.scale or 1.0)
    w, h = mask.shape[1] / k * scale, mask.shape[0] / k * scale
    if o.center is not None:
        centre, where = np.asarray(o.center, float), 'at --center'
    else:
        centre, where = place((w, h), orig_uv, paper)
    dr.note('the drawing: %.0f x %.0f mm of ink (%.1f px/mm); the copy %.0f x %.0f mm %s it, centre u,v %.0f, %.0f'
            % (mask.shape[1] / k, mask.shape[0] / k, k, w, h, where if o.center is not None else where + ' the original',
               centre[0], centre[1]))
    if style == 'line':
        pieces = line_pieces(mask, k, scale, centre)
    else:
        pieces, item = chisel_pieces(mask, k, scale, centre, os.path.join(dr.run_dir, 'ink_chisel.png'))
        with open(os.path.join(dr.run_dir, 'item.json'), 'w') as f:
            json.dump(item, f, indent=1)
    if not pieces:
        raise RobotError('no strokes from the drawing')
    L = sum(float(np.hypot(*np.diff(np.asarray(pc['pts']), axis=0).T).sum()) for pc in pieces)
    dr.note('%s copy: %d strokes, %.0f mm of line' % (style, len(pieces), L))
    pv = os.path.join(dr.run_dir, 'copy_preview.png')
    preview(pv, sample, dark, mask, pieces, paper, orig_uv, centre, (w, h, k), style)
    dr.note('preview: %s' % pv)
    with open(os.path.join(dr.run_dir, 'copy_pieces.json'), 'w') as f:
        json.dump({'style': style, 'pieces': [{k_: (v.tolist() if isinstance(v, np.ndarray) else v) for k_, v in pc.items()
                                               if k_ in ('pts', 'nibs', 'tilt', 'nib')} for pc in pieces]}, f)
    run_dir = dr.run_dir
    dr.turn(pieces=pieces, name='copy_' + style, plan_only=bool(o.plan_only))
    if o.plan_only:
        dr.note('to draw it: draw copy --copy-from %s' % run_dir)
