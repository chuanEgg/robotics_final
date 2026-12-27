"""Letters -> strokes -> predicted ink, for the window (studio/app.py). Runs in its own process.

    python3 -m send_script.studio.worker serve        one JSON request per line in, one answer per line out
    python3 -m send_script.studio.worker plan JSON    plan the request in the file JSON; the answer is
                                                      written to <its "out" folder>/result.json

A request ("spec"): kind 'letters' | 'picture' | 'copy', text, lettering, height (mm), u, v (centre of the
ink on the paper, mm), picture (path), run (the folder of a `draw copy --look-only` run: its ink.png and
copy.json), copy_style ('chisel' | 'line'), avoid (u0, v0, u1, v1: keep clear of this when placing - the
original drawing, when the copy goes on the same sheet).

Pictures in an answer are PNGs at PPM px per paper mm covering "box" (u0, v0, u1, v1), v up.
"""
import contextlib
import io
import json
import math
import os
import re
import sys
import traceback

import cv2
import numpy as np

from .. import drawing as D
from .. import fonts as F
from .. import params as P
from .. import task
from .. import toolmodel as T
from ..nibfit import layout as NL

PPM = 8.0                       # px per paper mm of the pictures
PAD_MM = 4.0                    # white around the ink in them
GRID_MM = 4.0                   # cells of the reach map
S_PER_STROKE = 4.4              # drawing time = pen-down time + this per stroke (at 100% project speed): fitted to the
                                # logged runs (ROBOT 204 s, NTUCSIE 257 s, A-Z 1004 s)
GLYPHS = 'old_english_caps'      # lettering 'glyphs'; 'glyphs:NAME' = data/images/glyphs/NAME (glyphsheet split)
MAX_DRAFT_MM = 600.0            # a larger drawing is not shown
LINE_PITCH = 1.5                # lines of capitals from a glyph sheet, in cap heights
LETTERING = [('Old English capitals', 'glyphs'),
             ('Calligraphy alphabet (capitals)', 'glyphs:calligraphy_caps'),
             ('Gothic (Unifraktur)', 'data:UnifrakturMaguntia-Book.ttf'),
             ('Chancery script (Z003)', 'file:Z003-MediumItalic'),
             ('Roman (Palatino)', 'file:P052-Roman'),
             ('Bold sans (URW Gothic)', 'file:URWGothic-Demi'),
             ('Thin lines (no method, to compare)', 'builtin')]
PEN = {'mode': 'nib', 'nib_deg': 130.0, 'analyzer': 'nibfit', 'nibfit_angle_range': 45.0,
       'nibfit_px_per_mm': PPM, 'nibfit_turns': True, 'nibfit_fit_widths': True}


class UserError(Exception):
    """Shown to the user as it is."""


# -- what can be drawn -----------------------------------------------------------------------
def letterings():
    """[(label, key)]: ours first, then every font on this computer."""
    fonts = F.list_fonts()
    out = []
    for label, key in LETTERING:
        if key.startswith('glyphs:'):
            key = key if os.path.isfile(P.data_path('images', 'glyphs', key[7:], 'glyphs.json')) else None
        elif key.startswith('data:'):
            path = P.data_path('fonts', key[5:])
            key = path if os.path.isfile(path) else None
        elif key.startswith('file:'):
            key = next((k for _, k in fonts if os.path.splitext(os.path.basename(k))[0] == key[5:]), None)
        if key:
            out.append((label, key))
    have = {k for _, k in out}
    out += [(lab.lstrip('* '), k) for lab, k in fonts if k not in have and k != F.BUILTIN]
    return out


def glyph_lines(text, sheet=GLYPHS):
    """Capitals from a glyph sheet -> per line [(letter, x, top, image)] in px at cap height CAP, and the missing
    letters."""
    d = P.data_path('images', 'glyphs', sheet)
    with open(os.path.join(d, 'glyphs.json')) as f:
        meta = json.load(f)
    cap = float(meta['cap_px'])
    lines, missing = [], []
    for ln in text.upper().split('\n'):
        x, parts = 0, []
        for ch in ln:
            if ch.isspace():
                x += int(0.5 * cap)
                continue
            g = meta['letters'].get(ch)
            if g is None:
                missing.append(ch)
                continue
            im = cv2.imread(os.path.join(d, g['file']), cv2.IMREAD_GRAYSCALE)
            parts.append((ch, x, int(round(g['top'])), im))
            x += im.shape[1] + int(0.12 * cap)
        lines.append(parts)
    return lines, cap, sorted(set(missing))


def slug(text):
    """A file name for the text; different texts never share one."""
    import hashlib
    s = re.sub(r'[^A-Za-z0-9]+', '_', text).strip('_')[:24] or 'text'
    return '%s_%s' % (s, hashlib.sha1(text.encode()).hexdigest()[:6])


def write_png(path, img):
    """Write img unless the file already holds it (a new time stamp would refit it)."""
    ok, data = cv2.imencode('.png', img)
    data = data.tobytes()
    if os.path.isfile(path):
        with open(path, 'rb') as f:
            if f.read() == data:
                return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = '%s.%d.tmp.png' % (path, os.getpid())
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)


def build(spec):
    """-> (layout items, notes). The ink of all items together is centred on spec u, v."""
    kind, h = spec['kind'], float(spec['height'])
    notes, items = [], []
    if not 5.0 <= h <= 200.0:
        raise UserError('The letter height must be between 5 and 200 mm.')
    base = {'text': '', 'style': 'faithful', 'rotate': 0.0}
    if kind == 'letters':
        text = '\n'.join(ln.rstrip() for ln in spec['text'].strip('\n').split('\n'))
        key = spec['lettering']
        if not text.strip():
            raise UserError('Type something to draw.')
        if key == 'glyphs' or key.startswith('glyphs:'):
            sheet = key[7:] or GLYPHS
            who = next((lab for lab, k in LETTERING if k == key), 'This lettering').split(' (')[0].replace(' capitals', '')
            lines, cap, missing = glyph_lines(text, sheet)
            if missing:
                notes.append('%s has only the letters A–Z, so these are left out: %s' % (who, ' '.join(missing)))
            k = h / cap                                          # mm per px: h = the height of a capital
            for i, parts in enumerate(lines):
                if not parts:
                    continue
                top = min(t for _, _, t, _ in parts)
                bot = max(t + im.shape[0] for _, _, t, im in parts)
                w = max(x + im.shape[1] for _, x, _, im in parts)
                x0 = min(x for _, x, _, _ in parts)
                if bot - top > 30000 or w - x0 > 30000:      # more than OpenCV can handle
                    raise UserError('That is too much text for one line.')
                pad = 20
                can = np.full((bot - top + 2 * pad, w - x0 + 2 * pad), 255, np.uint8)
                for _, x, t, im in parts:
                    win = can[t - top + pad:t - top + pad + im.shape[0], x - x0 + pad:x - x0 + pad + im.shape[1]]
                    np.minimum(win, im, out=win)
                name = 'ui_%s.png' % slug(('oe' if sheet == GLYPHS else sheet) + ':' + ''.join(c for c, _, _, _ in parts) + ':%s' % [p[1] for p in parts])
                write_png(P.data_path('images', name), can)
                ys = np.nonzero((can < 128).any(1))[0]
                ink_h = float(ys.max() - ys.min() + 1)
                mid = (ys.max() + ys.min() + 1) / 2 - pad + top                      # below the baseline, px
                items.append(dict(base, image=name, size_mm=ink_h * k, u=0.0,
                                  v=-(i * LINE_PITCH * cap + mid) * k))
            if not items:
                raise UserError('None of these letters can be drawn in %s. It has only A–Z.' % who)
        else:
            it = dict(base, text=text, font=key, size_mm=h, u=0.0, v=0.0, align='center',
                      style='centerline' if key == F.BUILTIN else 'faithful')
            if key == F.BUILTIN:
                missing = F.text_strokes(text, F.BUILTIN)[1][4]
            else:
                missing = F.text_layout(text, key)[1][4]
            missing = [c for c in missing if not c.isspace()]
            if missing:
                notes.append('This lettering does not have: %s' % ' '.join(missing))
            items.append(it)
    elif kind == 'picture':
        path = spec.get('picture') or ''
        if not os.path.isfile(path):
            raise UserError('Choose a picture first.')
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise UserError('That file is not a picture this program can read.')
        if img.ndim == 3 and img.shape[2] == 4:                  # transparent = white paper
            a = img[..., 3:].astype(float) / 255.0
            img = (img[..., :3] * a + 255.0 * (1 - a)).astype(np.uint8)
        g = img if img.ndim == 2 else cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
        name = 'ui_%s.png' % slug('pic:' + os.path.basename(path))
        write_png(P.data_path('images', name), g)
        if int(g.max()) - int(g.min()) < 40:
            raise UserError('The picture has no clear dark drawing on a light background.')
        ink = F.image_ink(name)
        share = float(ink.mean())
        if not ink.any() or share > 0.85:
            raise UserError('The picture has no clear dark drawing on a light background.')
        items.append(dict(base, image=name, size_mm=h, u=0.0, v=0.0))
    elif kind == 'copy':
        run = spec.get('run') or ''
        path = os.path.join(run, 'ink.png')
        if not os.path.isfile(path):
            raise UserError('Photograph the drawing first.')
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None or not (img < 128).any():
            raise UserError('The photographed drawing has no ink. Photograph it again.')
        it = dict(base, image=path, image_px=int(img.shape[0]), size_mm=h, u=0.0, v=0.0)
        if spec.get('copy_style') == 'line':
            it['style'] = 'centerline'                       # its centre lines, the pen vertical
        items.append(it)
    else:
        raise UserError('Unknown kind %r' % kind)
    lo, hi = ink_box(items)
    off = np.array([float(spec['u']), float(spec['v'])]) - (lo + hi) / 2
    for it in items:
        it['u'], it['v'] = float(it['u'] + off[0]), float(it['v'] + off[1])
        it['size_mm'] = float(it['size_mm'])
    return items, notes


def is_thin(it):
    """Drawn as centre lines with the pen vertical (the thin-line lettering, a copy in thin lines)."""
    return it.get('style') == 'centerline'


def ink_box(items):
    """The ink of the items: (lo, hi) in paper mm."""
    los, his = [], []
    for it in items:
        k, c = float(it['size_mm']), np.array([it['u'], it['v']])
        if is_thin(it):
            ss = F.item_strokes(it)
            if not ss:
                raise UserError('None of these letters can be drawn in this lettering.')
            q = np.vstack(ss)
            los.append(q.min(0) - P.NIB_W_VERTICAL_MM / 2)
            his.append(q.max(0) + P.NIB_W_VERTICAL_MM / 2)
            continue
        if it.get('image'):
            ink = F.image_ink(it['image'], it.get('image_px'))
            if not ink.any():
                raise UserError('There is no ink in the picture.')
            half = np.array([ink.shape[1] / ink.shape[0], 1.0]) * k / 2
            los.append(c - half)
            his.append(c + half)
        else:
            cont, box = F.text_layout(it['text'], it['font'], 0.0, 1.0, it.get('align', 'left'))
            if not cont:
                raise UserError('None of these letters can be drawn in this lettering.')
            q = np.vstack(cont)
            mid = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            los.append((q.min(0) - mid) * k + c)
            his.append((q.max(0) - mid) * k + c)
    return np.min(los, 0), np.max(his, 0)


# -- pictures on the paper -------------------------------------------------------------------
class Canvas:
    """A picture of the paper from box = (u0, v0, u1, v1), PPM px per mm, v up."""

    def __init__(self, lo, hi):
        self.lo = np.floor(np.asarray(lo) - PAD_MM)
        self.hi = np.ceil(np.asarray(hi) + PAD_MM)
        self.W, self.H = [int(round(v)) for v in (self.hi - self.lo) * PPM]
        self.box = [float(v) for v in (*self.lo, *self.hi)]

    def blank(self):
        return np.zeros((self.H, self.W), np.uint8)

    def px(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float))
        return np.stack([(uv[:, 0] - self.lo[0]) * PPM, (self.hi[1] - uv[:, 1]) * PPM], 1)

    def put(self, out, mask, to_units, box, it):
        """Add an item's mask (as nibfit places it, rotate 0) to out."""
        k, c = float(it['size_mm']), np.array([it['u'], it['v']])
        mid = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        q = self.px((to_units(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])) - mid) * k + c)
        M = np.array([[q[1, 0] - q[0, 0], q[2, 0] - q[0, 0], q[0, 0]],
                      [q[1, 1] - q[0, 1], q[2, 1] - q[0, 1], q[0, 1]]])
        w = cv2.warpAffine((mask > 0).astype(np.uint8) * 255, M, (self.W, self.H), flags=cv2.INTER_LINEAR)
        out[w > 127] = 1


def sweep(canvas, strokes, size, dot):
    """The ink the plan leaves (the mark swept along the strokes) -> 0/1 picture.
    size = (long, thin) mm of the tilted pen's mark; dot = the vertical pen's width."""
    ss = 3                                         # drawn larger: fillConvexPoly also paints its border
    out = np.zeros((canvas.H * ss, canvas.W * ss), np.uint8)
    sh = 4
    fill = lambda q: cv2.fillConvexPoly(out, cv2.convexHull(np.round((q * ss - 0.5) * (1 << sh)).astype(np.int32)),
                                        255, cv2.LINE_8, sh)
    for s in strokes:
        pts, nibs = np.asarray(s['pts'], float), np.asarray(s['nibs'], float)
        if s['tilt'] == 0.0:
            r = dot / 2 * np.stack([np.cos(np.arange(16) * math.pi / 8), np.sin(np.arange(16) * math.pi / 8)], 1)
            rect = lambda p, n: canvas.px(r + p)
        else:
            def rect(p, n):                        # the long side is across the nib axis
                a = math.radians(n)
                ax = np.array([math.cos(a), math.sin(a)]) * size[1] / 2
                pr = np.array([-math.sin(a), math.cos(a)]) * size[0] / 2
                return canvas.px(np.array([ax + pr, -ax + pr, -ax - pr, ax - pr]) + p)
        prev = rect(pts[0], nibs[0])
        fill(prev)
        for j in range(1, len(pts)):
            n = max(1, int(math.ceil(abs(nibs[j] - nibs[j - 1]) / 2.0)))
            for i in range(1, n + 1):
                t = i / n
                cur = rect(pts[j - 1] + t * (pts[j] - pts[j - 1]), nibs[j - 1] + t * (nibs[j] - nibs[j - 1]))
                fill(np.vstack([prev, cur]))
                prev = cur
    return (cv2.resize(out, (canvas.W, canvas.H), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)


def rgba(mask, colour):
    """0/1 picture -> that colour on transparent (BGRA)."""
    out = np.zeros((*mask.shape, 4), np.uint8)
    out[mask > 0] = (*colour[::-1], 255)
    return out


def match_picture(target, ink):
    out = rgba(target & ink, (60, 60, 60))
    out[(target > 0) & (ink == 0)] = (30, 110, 240, 255)          # missed: orange (BGRA)
    out[(target == 0) & (ink > 0)] = (220, 130, 30, 255)          # spilled: blue
    return out


def overlap(a, b):
    u = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / u) if u else 0.0


# -- the sheet ------------------------------------------------------------------------------
def reach_map(paper):
    """Cells (GRID_MM) of the drawing area where the tilted pen can get at every nib angle -> bool [v][u]."""
    offs = {}

    def flange_off(c):
        if c not in offs:
            x, y = T.tcp_pose([0.0, 0.0, 0.0], T.tilted_R(P.BROAD_TILT, c + P.BROAD_LEAN, c))[:2]
            sh = D.tilt_shift(c, P.BROAD_TILT)
            offs[c] = (x - sh[0], y - sh[1])
        return offs[c]
    yaw = math.degrees(math.atan2(paper.ex[1], paper.ex[0]))
    nu, nv = int(paper.width // GRID_MM) + 1, int(paper.height // GRID_MM) + 1
    ok = np.zeros((nv, nu), bool)
    for iv in range(nv):
        for iu in range(nu):
            x, y = paper.to_base([min((iu + 0.5) * GRID_MM, paper.width), min((iv + 0.5) * GRID_MM, paper.height)])
            ok[iv, iu] = all(any(task.reachable(x + o[0], y + o[1])[0]
                                 for o in (flange_off(yaw + n), flange_off(yaw + n + 180.0)))
                             for n in range(0, 180, 20))
    return ok


def sheet_info():
    paper = D.Paper.load()
    if paper is None:
        return {'sheet': None}
    ok = reach_map(paper)
    sc = paper.d.get('sheet_corners_base')
    if paper.d.get('verified_edges'):
        inset = paper.d['inset_mm']
        sc = paper.to_base([[-inset, -inset], [paper.width+inset, -inset],
                            [paper.width+inset, paper.height+inset], [-inset, paper.height+inset]]).tolist()
    path = P.data_path('paper.json')
    return {'sheet': {'width': paper.width, 'height': paper.height, 'mtime': os.path.getmtime(path),
                      'surface_points': len(paper.surface_pts), 'verified': bool(paper.d.get('verified_edges')),
                      'corners': paper.to_paper(np.array(sc, float)).tolist() if sc else None,
                      'grid': GRID_MM, 'reach': ok.astype(int).tolist(),
                      'centre_base': paper.to_base([paper.width / 2, paper.height / 2]).tolist()}}


def find_place(w, h, avoid=None):
    """Where a w x h mm drawing fits (on the sheet, in reach), nearest the middle -> (u, v) or None.
    avoid: (u0, v0, u1, v1) it must stay COPY_GAP_MM clear of (the original of a copy)."""
    paper = D.Paper.load()
    if paper is None:
        raise UserError('No sheet yet: press Find the sheet.')
    correction = P.data_path(P.TILT_CORRECTION_FILE)
    key = (os.path.getmtime(P.data_path('paper.json')), P.BROAD_TILT,
           os.path.getmtime(correction) if os.path.exists(correction) else None)
    ok = find_place.map if getattr(find_place, 'key', None) == key else None
    if ok is None:
        ok = find_place.map = reach_map(paper)
        find_place.key = key
    bad = np.pad(np.cumsum(np.cumsum(~ok, 0), 1), ((1, 0), (1, 0)))
    from ..copydraw import COPY_GAP_MM as gap
    best = None
    for u in np.arange(w / 2, paper.width - w / 2 + 1e-6, 2.0):
        for v in np.arange(h / 2, paper.height - h / 2 + 1e-6, 2.0):
            i0, i1 = int((u - w / 2) // GRID_MM), min(int((u + w / 2) // GRID_MM), ok.shape[1] - 1)
            j0, j1 = int((v - h / 2) // GRID_MM), min(int((v + h / 2) // GRID_MM), ok.shape[0] - 1)
            if bad[j1 + 1, i1 + 1] - bad[j0, i1 + 1] - bad[j1 + 1, i0] + bad[j0, i0]:
                continue
            if avoid is not None and (u + w / 2 > avoid[0] - gap and u - w / 2 < avoid[2] + gap
                                      and v + h / 2 > avoid[1] - gap and v - h / 2 < avoid[3] + gap):
                continue
            d = math.hypot(u - paper.width / 2, v - paper.height / 2)
            if best is None or d < best[0] - 1e-9:
                best = (d, float(u), float(v))
    return best and best[1:]


# -- requests -------------------------------------------------------------------------------
def draft(spec, out):
    """The letters as they will be placed, without planning."""
    items, notes = build(spec)
    lo, hi = ink_box(items)
    cv = Canvas(lo, hi)
    if max(cv.W, cv.H) > MAX_DRAFT_MM * PPM:
        return {'ok': False, 'error': 'This is much bigger than the sheet. Make it smaller, or press Place it for me.', 'too_big': True}
    mask = cv.blank()
    for it in items:
        if is_thin(it):
            for s in F.item_strokes(it):
                cv2.polylines(mask, [np.round(cv.px(s)).astype(np.int32)], False, 1, int(round(P.NIB_W_VERTICAL_MM * PPM)))
        else:
            m, to_units, _, box = NL.item_mask(it, PPM)
            cv.put(mask, m, to_units, box, it)
    path = os.path.join(out, 'draft.png')
    cv2.imwrite(path, rgba(mask, (23, 20, 15)), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return {'ok': True, 'ink': [*lo.tolist(), *hi.tolist()], 'box': cv.box, 'picture': path, 'notes': notes}


def place(spec):
    """Keep the size if it fits somewhere, else the largest that does -> u, v, height."""
    def size(h):
        lo, hi = ink_box(build(dict(spec, height=h, u=0.0, v=0.0))[0])
        return hi - lo + 2.0                                  # a little air
    h0 = float(spec['height'])
    w0 = size(h0)
    avoid = spec.get('avoid')
    uv = find_place(*w0, avoid=avoid)
    if uv:
        return {'ok': True, 'u': uv[0], 'v': uv[1], 'height': h0, 'shrunk': False}
    good = None
    for h in np.arange(math.floor(h0) - 0.0, 4.9, -1.0):      # sizes scale with h
        uv = find_place(*((w0 - 2.0) * h / h0 + 2.0), avoid=avoid)
        if uv:
            good = (float(h), uv)
            break
    if good is None:
        raise UserError('This does not fit on the sheet at any size%s.' % (' beside the drawing' if avoid else ''))
    return {'ok': True, 'u': good[1][0], 'v': good[1][1], 'height': good[0], 'shrunk': True}


def explain(msg):
    """A planner message in plain words."""
    if 'joint 6 range' in msg:
        return 'The arm cannot turn the pen far enough for one of the strokes. Try another size or place.'
    if re.search(r'radius|table edge|Z_MIN', msg):
        return ('The arm cannot reach all of it there. Move it towards the middle of the sheet, make it smaller, '
                'or press Place it for me.')
    if 'calibrate first' in msg:
        return 'No sheet yet: press Find the sheet.'
    return msg


def dry_run(layout_name, out):
    """`draw turn layout:NAME --dry-run`, exactly as the robot will run it -> (pen-down s, nib turning deg).
    Its plan and log go to out instead of a new folder in data/drawings."""
    from .. import draw

    def make_dir(self, name):
        self.run_dir = out
        return out
    draw.Drawer.make_dir = make_dir
    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            draw.main(['turn', 'layout:' + layout_name, '--dry-run'])
    except SystemExit as exc:
        text = said.getvalue()
        if exc.code:
            m = re.search(r'ABORT: (.*)', text)
            raise UserError(explain(m.group(1) if m else (text.strip() or 'planning failed')))
        m = re.search(r'nib turns (\d+) deg.*pen-down ~(\d+) s', text)
        if not m:
            raise UserError('The planner gave no plan:\n' + text[-400:])
        return float(m.group(2)), float(m.group(1))
    raise UserError('the planner did not finish')


def plan(spec):
    """Plan spec as the robot will draw it -> the answer (see app.py)."""
    out = spec['out']
    os.makedirs(out, exist_ok=True)
    paper = D.Paper.load()
    if paper is None:
        raise UserError('No sheet yet: press Find the sheet.')
    paper_time = os.path.getmtime(P.data_path('paper.json'))
    res = {'ok': True, 'notes': [], 'paper_mtime': paper_time, 'pictures': {}}
    items, res['notes'] = build(spec)
    if spec['kind'] == 'letters':
        name = 'ui_' + slug(spec['text'])
    elif spec['kind'] == 'copy':
        name = 'ui_' + slug('copy_%s_%s' % (os.path.basename(spec['run'].rstrip('/')), spec.get('copy_style')))
    else:
        name = 'ui_' + slug('picture_' + os.path.basename(spec['picture']))
    res['name'] = name
    # before the slow fit: does it fit at all?
    lo, hi = ink_box(items)
    check_on_sheet(lo, hi, paper)
    F.save_layout(name, {'version': 1, 'items': items, 'pen': PEN, 'view_rot': 0})
    pieces = []
    for i, it in enumerate(items):
        print('step Fitting strokes%s' % (' (line %d of %d)' % (i + 1, len(items)) if len(items) > 1 else ''), flush=True)
        if is_thin(it):
            from ..draw import _hairline_pieces
            pieces += [dict(pc, tilt=0.0) for pc in _hairline_pieces(F.item_strokes(it))]
        else:
            pieces += [pc for pc in F.item_faithful(it, PEN)['pieces'] if len(pc['pts'])]
    if paper.d.get('upright_only'):
        pieces = [dict(pc, tilt=0.) for pc in pieces]
        res['notes'].append('Upright lettering only. Repeat one-sheet calibration for broad strokes.')
    strokes = [{'pts': np.asarray(pc['pts'], float).tolist(),
                'nibs': np.asarray(pc['nibs'] if pc.get('nibs') is not None else [pc['nib']] * len(pc['pts']), float).tolist(),
                'tilt': P.BROAD_TILT if pc.get('tilt') is None else float(pc['tilt'])} for pc in pieces]
    if not strokes:
        raise UserError('No strokes came out of this. Try a larger size.')
    size = NL.mark(F.pen_model(PEN), {'spread': P.INK_SPREAD_MM})
    allp = np.vstack([s['pts'] for s in strokes])
    reach = max(size) / 2 if any(s['tilt'] for s in strokes) else P.NIB_W_VERTICAL_MM / 2
    lo, hi = allp.min(0) - reach, allp.max(0) + reach
    cv = Canvas(lo, hi)
    ink = sweep(cv, strokes, size, P.NIB_W_VERTICAL_MM)
    ys, xs = np.nonzero(ink)                       # the real extent of the ink, not its worst case
    lo = np.array([cv.lo[0] + xs.min() / PPM, cv.hi[1] - (ys.max() + 1) / PPM])
    hi = np.array([cv.lo[0] + (xs.max() + 1) / PPM, cv.hi[1] - ys.min() / PPM])
    check_on_sheet(lo, hi, paper)
    print('step Checking that the arm can reach it', flush=True)
    res['pen_down'], res['turning'] = dry_run(res['name'], out)
    with open(os.path.join(out, 'plan.json')) as f:
        res['arcs'] = len(json.load(f).get('arc_via', {}))
    pics = {'ink': rgba(ink, (23, 20, 15))}
    if items and not any(is_thin(it) for it in items):
        whole, target = cv.blank(), cv.blank()
        st = NL.settings(items[0], F.pen_model(PEN), PEN)[0]
        for it in items:
            m, to_units, _, box = NL.item_mask(it, st['ppm'])
            cv.put(whole, m, to_units, box, it)
            m, to_units, _, box = NL.target_mask(it, F.pen_model(PEN), st)
            cv.put(target, m, to_units, box, it)
        pics.update(letters=rgba(whole, (23, 20, 15)), target=rgba(target, (205, 205, 205)),
                    match=match_picture(target, ink))
        res.update(score=overlap(target, ink), score_original=overlap(whole, ink))
    for k, img in pics.items():
        p = os.path.join(out, k + '.png')
        cv2.imwrite(p, img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        res['pictures'][k] = p
    res.update(strokes=strokes, box=cv.box, ink=[*lo.tolist(), *hi.tolist()], mark=list(size),
               dot=P.NIB_W_VERTICAL_MM, seconds=res['pen_down'] + S_PER_STROKE * len(strokes))
    res['layout'] = P.data_path('layouts', res['name'] + '.json')         # what the robot will draw:
    res['layout_mtime'] = os.path.getmtime(res['layout'])                 # the window checks that nobody replaced it
    if os.path.getmtime(P.data_path('paper.json')) != paper_time:
        raise UserError('The sheet was found again while planning. Plan once more.')
    return res


def check_on_sheet(lo, hi, paper):
    over = [name for name, mm in (('left', -lo[0]), ('bottom', -lo[1]), ('right', hi[0] - paper.width),
                                  ('top', hi[1] - paper.height)) if mm > 0.05]
    if over:
        raise UserError('It runs off the %s of the drawing area. Move it, make it smaller, or press Place it for me.'
                        % ' and '.join(over))


def answer(fn, *a):
    try:
        return fn(*a)
    except UserError as exc:
        return {'ok': False, 'error': str(exc)}
    except Exception as exc:                       # a bug or a bad file: say what, keep going
        traceback.print_exc(file=sys.stderr)
        return {'ok': False, 'error': '%s: %s' % (type(exc).__name__, exc), 'bug': True}


def serve():
    proto = sys.stdout
    sys.stdout = sys.stderr                        # stray prints must not break the JSON lines
    for line in sys.stdin:
        try:
            req = json.loads(line)
        except ValueError:
            continue
        P.BROAD_TILT = P.saved_pen_tilt()
        op = req.get('op')
        if op == 'hello':
            r = answer(lambda: {'ok': True, 'letterings': letterings()})
        elif op == 'sheet':
            r = answer(lambda: dict(sheet_info(), ok=True))
        elif op == 'draft':
            r = answer(draft, req['spec'], req['out'])
        elif op == 'place':
            r = answer(place, req['spec'])
        else:
            r = {'ok': False, 'error': 'unknown request %r' % op}
        proto.write(json.dumps(dict(r, op=op, seq=req.get('seq'))) + '\n')
        proto.flush()


def main():
    if sys.argv[1:] == ['serve']:
        serve()
    elif len(sys.argv) == 3 and sys.argv[1] == 'plan':
        with open(sys.argv[2]) as f:
            spec = json.load(f)
        r = answer(plan, spec)
        os.makedirs(spec['out'], exist_ok=True)
        tmp = os.path.join(spec['out'], 'result.json.tmp')
        with open(tmp, 'w') as f:
            json.dump(r, f)
        os.replace(tmp, os.path.join(spec['out'], 'result.json'))
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
