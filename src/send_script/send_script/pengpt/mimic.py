"""`draw mimic`: write in the hand of whoever wrote on the sheet.

1. overview photo of the whole sheet with the wrist camera (PENGPT_OVERVIEW_Z),
   warped onto the true A4 from the sheet corners (canvas.py;
   the direct camera mapping if the sheet finder fails) -> blocks of ink,
   numbered by amount of ink in canvas_blocks.png; the human writing = block 1
   (--block N, or --sample-box X0,Y0,X1,Y1 in the text frame)
2. close-up photo centred on that block from as low as it still fits
   (>= PENGPT_CLOSE_Z_MIN, ~0.09-0.13 mm/px) -> the writing cut out upright
   (--sample-rotate: the direction the human wrote along, sheet deg; 0 = along
   paper u, the way the robot writes)
3. handfit.py in the PenGPT venv (torch, InkSight): words traced, a PenGPT
   style vector fitted -> data/pengpt/hands/NAME.{npy,json,png,_sample.png}
4. the reply (--text) written by PenGPT in that hand at the human's x-height
   (within PENGPT_MIN/MAX_XH_MM), under the human's lines (else above), with the
   tilted chisel at PENGPT_NIB_DEG to the letters, in the model's stroke order;
   then the normal `draw run` (asks once before the pen goes down)

Offline / partial: --sample-image IMG (a photo or scan of handwriting instead of
the camera; --sample-px-per-mm for its scale), --hand NAME (skip 1-3: a hand
fitted before), --fit-only (stop after 3 and save a preview).
"""
import json
import math
import os
import re
import shutil
import subprocess
import time

import numpy as np

from .. import params as P
from ..robot import RobotError
from . import hand_path, handwrite


def home():
    return P.PENGPT_HOME or os.path.normpath(os.path.join(P.data_dir(), '..', '..', '..', '.pengpt'))


def _rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _dh():
    return P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE


# ----------------------------------------------------------------------------
# camera geometry
# ----------------------------------------------------------------------------
def plane_to_pixel(cam, xy, pose, dh):
    """Inverse of papercv.pixel_to_plane: base XY on the paper plane -> undistorted px."""
    nad = np.array(P.CAM_NADIR_XY, float)
    D = P.CAM_HEIGHT_ABOVE_TOP
    dxy = np.array(pose[:2], float) - np.array(P.PHOTO_POSE[:2], float)
    k = (D + pose[2] - P.PHOTO_POSE[2] - dh) / D
    b = nad + (np.atleast_2d(np.asarray(xy, float)) - nad - dxy) / k
    return np.array([cam.base_to_pixel(*p) for p in b])


def centred_pose(dr, cam, at, z):
    """The photo pose `draw photo --at X,Y --photo-z Z` would use (no motion)."""
    from .. import papercv
    pose = list(dr._load_photo_at() or P.PEN_PHOTO_POSE)
    pose[2] = float(z)
    c0 = papercv.pixel_to_plane(cam, [[cam.size[0] / 2.0, cam.size[1] / 2.0]], pose, _dh())[0]
    pose[0] += at[0] - c0[0]
    pose[1] += at[1] - c0[1]
    return pose


def photo_canvas(dr, cam, paper, raw, pose, k, corners):
    """Photo -> (Canvas, RobotMap canvas -> paper uv, grey canvas, valid mask).
    corners: true sheet from its detected corners; else (or if that fails) the
    camera mapping, with canvas = paper uv."""
    import cv2
    from .. import canvas as CV
    from .. import papercv
    und = cam.undistort(raw)
    tip = np.asarray(paper.d.get('tip_offset_applied', [0.0, 0.0]), float)
    cv = None
    if corners:
        try:
            _, s, _, _ = dr._detect_a4(und, cam, pose, False, cam.frame_mask(raw))
            uv = paper.to_paper(papercv.pixel_to_plane(cam, s['corners_px'], pose, _dh()) - tip)
            # an A4 has equal opposite sides: glare / the black table merged into the sheet makes a
            # trapezoid (2026-12-08: top 1262 px vs bottom 1446 px) that would warp everything
            q = np.asarray(uv, float)
            side = [np.hypot(*(q[(i + 1) % 4] - q[i])) for i in range(4)]
            skew = max(abs(side[0] - side[2]) / max(side[0], side[2]), abs(side[1] - side[3]) / max(side[1], side[3]))
            if skew > P.PENGPT_SHEET_SKEW:
                raise ValueError('found "sheet" is not a rectangle (opposite sides differ %.0f%%)' % (100 * skew))
            cv, rmap = CV.Canvas.from_corners(s['corners_px'], uv, k), CV.RobotMap.from_corners(uv)
            dr.note('sheet corners found: canvas = the true sheet')
        except Exception as exc:                               # glare etc.
            dr.note('WARNING: sheet finder failed (%s): camera mapping (can be ~10 mm off)' % exc)
    if cv is None:
        h, w = und.shape[:2]
        px = np.array([[x, y] for x in np.linspace(0, w - 1, 5) for y in np.linspace(0, h - 1, 5)])
        uvp = paper.to_paper(papercv.pixel_to_plane(cam, px, pose, _dh()) - tip)
        H, _ = cv2.findHomography(px.astype(np.float32), uvp.astype(np.float32))
        # canvas = paper uv shifted by pad, reaching pad past the calibrated area on every side
        # (people write right up to the sheet edge, outside paper.json's inset area)
        pad = P.PENGPT_CANVAS_PAD_MM
        cv = CV.Canvas(np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1]], float) @ H, k)
        cv.L, cv.S = paper.width + 2 * pad, paper.height + 2 * pad
        cv.shape = (int(round(cv.S * k)), int(round(cv.L * k)))
        rmap = CV.RobotMap([[1, 0, -pad], [0, 1, -pad]], 'camera')
    grey = cv.warp(und)
    M = np.diag([cv.k, cv.k, 1.0]) @ cv.H
    valid = cv2.warpPerspective(cv2.erode(cam.frame_mask(raw), np.ones((25, 25), np.uint8)), M,
                                (cv.shape[1], cv.shape[0]), flags=cv2.INTER_NEAREST) > 0
    return cv, rmap, grey, valid


# ----------------------------------------------------------------------------
# where the human wrote, and the upright sample image
# ----------------------------------------------------------------------------
def find_blocks(ink, k, rotate=0.0, valid=None):
    """Ink darkness (canvas, rows = v) -> blocks of writing, most ink first
    (blocks reaching the canvas edge - table, tape, the sheet's border - last):
    [(ink points canvas mm (u, v), box in the text frame (x0, y0, x1, y1))]
    (text frame: x along the writing, y up = canvas rotated by -rotate)."""
    import cv2
    m = (ink > P.PENGPT_INK_THR).astype(np.uint8)
    if valid is not None:
        m[~valid] = 0
    e = int(P.PENGPT_EDGE_MM * k)
    m[:e], m[-e:], m[:, :e], m[:, -e:] = 0, 0, 0, 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.isin(lab, 1 + np.flatnonzero(st[1:, 4] >= P.PENGPT_MIN_MARK_MM2 * k * k))
    if not keep.any():
        return []
    kw, kh = int(P.PENGPT_MERGE_MM[0] * k) | 1, int(P.PENGPT_MERGE_MM[1] * k) | 1
    if abs(math.sin(math.radians(rotate))) > 0.7:
        kw, kh = kh, kw
    n, lab, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(keep.astype(np.uint8), np.ones((kh, kw), np.uint8)))
    out = []
    pad = P.PENGPT_SAMPLE_PAD_MM
    for i in range(1, n):
        rows, cols = np.nonzero(keep & (lab == i))
        if len(rows) < P.PENGPT_MIN_BLOCK_MM2 * k * k:
            continue
        pts = np.c_[cols, rows] / k
        t = pts @ _rot(rotate)                                 # R^T applied to each point
        near = (e + 2 * k) / k                                 # mm from the canvas border
        edge = bool((pts.min(0) < near).any() or (pts[:, 0].max() > ink.shape[1] / k - near)
                    or (pts[:, 1].max() > ink.shape[0] / k - near))
        out.append((pts, (t[:, 0].min() - pad, t[:, 1].min() - pad, t[:, 0].max() + pad, t[:, 1].max() + pad), edge))
    out.sort(key=lambda b: (b[2], -len(b[0])))
    return [(pts, box) for pts, box, _ in out]


def draw_blocks(grey, k, blocks, rotate, path):
    """canvas_blocks.png: the sheet seen from above (v up) with the blocks numbered."""
    import cv2
    img = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    R = _rot(rotate)
    for i, (_, (x0, y0, x1, y1)) in enumerate(blocks, 1):
        c = (np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ R.T * k).astype(np.int32)
        cv2.polylines(img, [c], True, (0, 0, 255) if i == 1 else (0, 160, 255), 2)
    img = img[::-1].copy()
    for i, (_, (x0, y0, x1, y1)) in enumerate(blocks, 1):
        c = R @ np.array([x0, y1]) * k
        cv2.putText(img, str(i), (int(c[0]) + 4, int(img.shape[0] - c[1]) + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)
    cv2.imwrite(path, img)


def cut_sample(grey, k, box, rotate=0.0):
    """Canvas grey -> the text-frame box as an upright image (x right, y up)."""
    import cv2
    x0, y0, x1, y1 = box
    R = _rot(rotate)
    M = np.c_[R @ np.diag([1.0, -1.0]), k * R @ np.array([x0, y1])]
    w, h = int(round((x1 - x0) * k)), int(round((y1 - y0) * k))
    return cv2.warpAffine(grey, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def box_corners(box, rotate):
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ _rot(rotate).T     # canvas mm


def photograph_writing(dr, paper, rotate):
    """Steps 1-2 on the robot -> (upright sample image, its px/mm, box in the
    overview's text frame, overview RobotMap)."""
    import cv2
    from .. import vision
    o = dr.opts
    cam = vision.Camera()
    # 1. overview
    o.at, o.photo_z = None, P.PENGPT_OVERVIEW_Z
    raw, _, pose = dr._photo_centred(cam)
    cv2.imwrite(os.path.join(dr.run_dir, 'overview_raw.png'), raw)
    cv, rmap, grey, valid = photo_canvas(dr, cam, paper, raw, pose, P.PENGPT_OVERVIEW_PX_PER_MM, True)
    blocks = find_blocks(cv.ink(grey), cv.k, rotate, valid)
    draw_blocks(grey, cv.k, blocks, rotate, os.path.join(dr.run_dir, 'canvas_blocks.png'))
    for i, (pts, b) in enumerate(blocks, 1):
        dr.note('ink block %d: %.0f x %.0f mm at text-frame x %.0f..%.0f, y %.0f..%.0f'
                % (i, b[2] - b[0], b[3] - b[1], b[0], b[2], b[1], b[3]))
    if o.sample_box:
        box = tuple(o.sample_box)
    else:
        if not blocks:
            raise RobotError('no writing found on the sheet (ink threshold %.2f): write a few words, dark and '
                             'large (x-height ~1 cm), or give --sample-box' % P.PENGPT_INK_THR)
        if not 1 <= (o.block or 1) <= len(blocks):
            raise RobotError('--block %d: there are %d blocks (see %s/canvas_blocks.png)'
                             % (o.block, len(blocks), dr.run_dir))
        box = blocks[(o.block or 1) - 1][1]
    dr.note('the writing: %.0f x %.0f mm (block %s; numbered in %s/canvas_blocks.png)'
            % (box[2] - box[0], box[3] - box[1], 'given' if o.sample_box else o.block or 1, dr.run_dir))

    # 2. close-up: the lowest pose that has the whole block in view
    tip = np.asarray(paper.d.get('tip_offset_applied', [0.0, 0.0]), float)
    corners_b = paper.to_base(rmap.to_uv(box_corners(box, rotate))) + tip
    at = corners_b.mean(0)
    W, H = cam.size
    mgn = P.PENGPT_CLOSE_MARGIN_PX
    z = None
    for zc in np.arange(P.PENGPT_CLOSE_Z_MIN, P.PENGPT_OVERVIEW_Z + 1e-6, 10.0):
        pose_c = centred_pose(dr, cam, at, zc)
        px = plane_to_pixel(cam, corners_b, pose_c, _dh())
        if (px >= mgn).all() and (px[:, 0] <= W - mgn).all() and (px[:, 1] <= H - mgn).all():
            z = float(zc)
            break
    if z is None or z >= P.PENGPT_OVERVIEW_Z - 1e-6:
        dr.note('the writing is too large for a closer photo: sample from the overview')
        return cut_sample(grey, cv.k, box, rotate), cv.k, box, rmap
    o.at, o.photo_z = [float(v) for v in at], z
    raw2, pose2 = dr._take_photo(dr._photo_pose())
    cv2.imwrite(os.path.join(dr.run_dir, 'closeup_raw.png'), raw2)
    cv2_, rmap2, grey2, valid2 = photo_canvas(dr, cam, paper, raw2, pose2, P.PENGPT_SAMPLE_PX_PER_MM, False)
    # the same writing in the close-up. Its camera mapping can be ~25 mm off (Z 350, 2026-12-08), so look
    # only in a window around where the overview puts the writing (the black table outside the sheet
    # would look like ink), take the block nearest the expected centre, and give up if it is cut off
    want = rmap.to_uv(box_corners(box, rotate))
    win = (rmap2.to_canvas(want) @ _rot(rotate))               # close-up text frame
    win = np.r_[win.min(0) - P.PENGPT_CLOSE_MATCH_MM, win.max(0) + P.PENGPT_CLOSE_MATCH_MM]
    look = np.zeros(valid2.shape, np.uint8)
    cv2.fillConvexPoly(look, (box_corners(win, rotate) * cv2_.k).astype(np.int32), 1)
    look = valid2 & (look > 0)
    near = [(np.hypot(*(rmap2.to_uv(pts.mean(0)) - want.mean(0))), b) for pts, b in
            find_blocks(cv2_.ink(grey2), cv2_.k, rotate, look)]
    if not near:
        dr.note('WARNING: the writing was not found again in the close-up: sample from the overview')
        return cut_sample(grey, cv.k, box, rotate), cv.k, box, rmap
    d, box2 = min(near, key=lambda t: t[0])
    inside = cut_sample((valid2 * 255).astype(np.uint8), cv2_.k, box2, rotate)
    if (inside < 128).mean() > 0.002:
        dr.note('WARNING: the writing is cut off in the close-up: sample from the overview')
        return cut_sample(grey, cv.k, box, rotate), cv.k, box, rmap
    dr.note('close-up from Z %.0f (%.2f mm/px): writing found %.1f mm from where the overview put it' % (
        z, _mm_per_px(cam, pose2), d))
    return cut_sample(grey2, cv2_.k, box2, rotate), cv2_.k, box, rmap


def _mm_per_px(cam, pose):
    from .. import papercv
    c = np.array(cam.size, float) / 2
    q = papercv.pixel_to_plane(cam, [c, c + [100.0, 0.0]], pose, _dh())
    return float(np.hypot(*(q[1] - q[0])) / 100.0)


# ----------------------------------------------------------------------------
# style fit (PenGPT venv)
# ----------------------------------------------------------------------------
def fit_hand(dr, sample_png, name, written, preview_text):
    h = home()
    py = os.path.join(h, 'venv', 'bin', 'python')
    need = [py, os.path.join(h, 'repo', 'inference', 'hand.py'), os.path.join(h, 'inksight', 'weights.npz')]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        raise RobotError('PenGPT photo tools not installed (%s): see README "PenGPT"' % ', '.join(missing))
    from . import model
    model()                                                    # makes sure hand.npz is downloaded
    out = hand_path(name)[:-4]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = [py, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'handfit.py'), sample_png,
           '--repo', os.path.join(h, 'repo'), '--inksight', os.path.join(h, 'inksight'),
           '--model', P.data_path('pengpt', P.PENGPT_MODEL), '--out', out, '--written', written or '',
           '--text', preview_text]
    dr.note('fitting the hand (InkSight + PenGPT on the CPU, ~1-3 min)...')
    t0 = time.time()
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME')}   # not ROS's packages
    env['PYTHONNOUSERSITE'] = '1'
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    lines = []
    for line in proc.stdout:
        line = line.rstrip()
        lines.append(line)
        if line:
            print('  [handfit] ' + line, flush=True)
    if proc.wait() != 0 or not os.path.isfile(out + '.npy'):
        raise RobotError('hand fit failed: %s' % (lines[-1] if lines else 'no output'))
    with open(out + '.json') as f:
        meta = json.load(f)
    dr.note('hand %s fitted in %.0f s from: %s (temperature %.2f)'
            % (name, time.time() - t0, ' '.join(meta['words']), meta['temperature']))
    return meta


def _save_meta(name, extra):
    path = hand_path(name)[:-4] + '.json'
    with open(path) as f:
        meta = json.load(f)
    meta.update(extra)
    with open(path, 'w') as f:
        json.dump(meta, f, indent=1)
    return meta


# ----------------------------------------------------------------------------
# where the reply goes
# ----------------------------------------------------------------------------
def place_reply(ss, xh, box, region, rotate, margin):
    """Reply strokes (x-height units) at xh mm/unit -> its centre in the text frame,
    under the sample box (left-aligned), else above it, inside region (the drawable
    area's corners, canvas mm)."""
    lo = np.min([s.min(0) for s in ss], 0)
    hi = np.max([s.max(0) for s in ss], 0)
    W, H = (hi - lo) * xh
    gap = max(P.PENGPT_REPLY_GAP_XH * xh, P.PENGPT_REPLY_GAP_MM)
    x0, y0, x1, y1 = box
    corners = np.asarray(region, float) @ _rot(rotate)          # text frame
    tlo, thi = corners.min(0) + margin, corners.max(0) - margin
    cx = min(max(x0 + W / 2, tlo[0] + W / 2), thi[0] - W / 2)
    for cy, where in ((y0 - gap - H / 2, 'under'), (y1 + gap + H / 2, 'above')):
        if cy - H / 2 >= tlo[1] and cy + H / 2 <= thi[1] and W <= thi[0] - tlo[0]:
            return np.array([cx, cy]), where, (W, H)
    raise RobotError('the reply (%.0f x %.0f mm) fits neither under nor above the writing: shorter --text, '
                     'smaller letters (--scale MM x-height) or --center U,V' % (W, H))


def _width_per_char(ss, text):
    from . import _width, x_height
    return _width(ss) / max(1, max(len(t) for t in re.split(r'[|\n]', text))) / x_height(ss)


def run(dr):
    import cv2
    from .. import canvas as CV
    o = dr.opts
    if not o.text:
        raise RobotError('mimic needs --text "what the robot writes"')
    dr.make_dir('mimic')
    paper = dr.paper(required=not (o.sample_image or o.hand))
    rotate = float(o.sample_rotate or 0.0)
    name = o.hand or o.hand_name or time.strftime('hand_%m%d_%H%M%S')
    if not re.match(r'^[A-Za-z0-9_.-]+$', name):
        raise RobotError('hand name %r: letters, digits, _ . - only' % name)
    box, rmap = None, None
    if o.hand:                                                 # fitted before
        if not os.path.isfile(hand_path(name)):
            raise RobotError('no hand %s' % hand_path(name))
        with open(hand_path(name)[:-4] + '.json') as f:
            meta = json.load(f)
        dr.note('hand %s (fitted %s from: %s)' % (name, meta.get('time', '?'), ' '.join(meta.get('words', []))))
        if meta.get('box_text') and o.center is None:
            box, rotate = meta['box_text'], float(meta.get('rotate', rotate))
            rmap = CV.RobotMap(meta['rmap_A'], 'stored')
            dr.note('placed by the writing found when the hand was fitted (the sheet must not have moved)')
    else:
        if o.sample_image:                                     # a photo / scan instead of the camera
            sample = cv2.imread(o.sample_image)
            if sample is None:
                raise RobotError('cannot read %s' % o.sample_image)
            k = o.sample_px_per_mm
        else:
            sample, k, box, rmap = photograph_writing(dr, paper, rotate)
        sample_png = hand_path(name)[:-4] + '_sample.png'
        os.makedirs(os.path.dirname(sample_png), exist_ok=True)
        cv2.imwrite(sample_png, sample)
        shutil.copy(sample_png, os.path.join(dr.run_dir, 'sample.png'))
        meta = fit_hand(dr, sample_png, name, o.written, o.text)
        extra = {'rotate': rotate, 'px_per_mm': k, 'written': o.written or ''}
        if box is not None:
            extra.update(box_text=[float(v) for v in box], rmap_A=rmap.A.tolist())
        meta = _save_meta(name, extra)
        for ext in ('.png', '.json'):
            shutil.copy(hand_path(name)[:-4] + ext, os.path.join(dr.run_dir, 'hand' + ext))

    # size: the reply's letters as big as the human's (their x-height, measured on the traced words; the
    # reply's own measured the same way - a hand's letters can be ~0.6 of the model's nominal x-height,
    # 2026-12-08), at least PENGPT_MIN_XH_MM for the chisel
    from . import x_height
    xh_px, kk = meta.get('xheight_px'), meta.get('px_per_mm')
    xh_human = xh_px / kk if (xh_px and kk) else None
    target = float(np.clip(xh_human or P.PENGPT_DEFAULT_XH_MM, P.PENGPT_MIN_XH_MM, P.PENGPT_MAX_XH_MM))
    seed = o.seed or 0
    margin = P.PEN_MARGIN_MM + 3.0
    wrap = P.PENGPT_WRAP
    region = None
    if box is not None:                                        # the calibrated area, canvas mm; wrap before its edge
        region = rmap.to_canvas([[0, 0], [paper.width, 0], [0, paper.height], [paper.width, paper.height]])
        corners = region @ _rot(rotate)
    ss0 = handwrite(o.text, name, seed, None, P.PENGPT_TOP_K)
    xh = o.scale or target / x_height(ss0)                     # mm per model x-height unit
    dr.note('size: human x-height %s -> letters %.1f mm (%.1f mm per model unit; the hand writes %.2f of it)'
            % ('%.1f mm' % xh_human if xh_human else '?', target, xh, x_height(ss0)))
    if box is not None:
        wrap = min(wrap, (corners[:, 0].max() - margin - max(box[0], corners[:, 0].min() + margin)) / xh)
    # spacing: the human's letters per width (their box / what they wrote), not the model's looser one
    density = None
    said = meta.get('written') or ' '.join(meta.get('words', []))
    if P.PENGPT_PACK and meta.get('box_text') and xh_human and said:
        bx = meta['box_text']
        density = (bx[2] - bx[0] - 2 * P.PENGPT_SAMPLE_PAD_MM) / len(said) / xh_human
    o.src = 'pengpt[writer=%s,seed=%d,wrap=%.2f%s]:%s' % (name, seed, wrap, ',pack=%.3f' % density if density else '',
                                                        o.text)
    from . import strokes_for
    ss, _ = strokes_for(o.src)
    if density:
        dr.note('spacing: %.2f x-heights per character like the human (%r); the model alone: %.2f'
                % (density, said, _width_per_char(handwrite(o.text, name, seed, None, P.PENGPT_TOP_K, wrap), o.text)))
    o.scale, o.size, o.keep_order = xh, None, True
    if o.center is None and box is not None:
        c_text, where, (W, H) = place_reply(ss, xh, box, region, rotate, margin)
        o.center = tuple(float(v) for v in rmap.to_uv(_rot(rotate) @ c_text))
        o.rotate = (o.rotate or 0.0) + rmap.angle_to_uv(rotate)
        dr.note('reply %.0f x %.0f mm %s the writing, centre u,v (%.1f, %.1f), rotated %.1f deg'
                % (W, H, where, o.center[0], o.center[1], o.rotate))
    elif o.center is None:
        dr.note('no sheet position known: the reply goes in the middle of the paper (or --center U,V)')
    if o.thin:
        dr.note('thin lines: pen vertical (~%.1f mm, the same width in every direction)' % P.NIB_W_VERTICAL_MM)
    elif o.fixed_nib is None and not o.broad:
        o.fixed_nib = (P.PENGPT_NIB_DEG + (o.rotate or 0.0)) % 180.0
    dr.note('source: %s' % o.src)
    if o.fit_only:
        return dr.preview()
    return dr.run()
