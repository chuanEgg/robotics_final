"""Text -> pen strokes with real fonts (no ROS).

Any TrueType / OpenType font on the machine (or dropped into data/fonts/) can
be used, in one of two styles:

  centerline  the font is rasterised and thinned to its centre line
              (lineart skeleton): ONE pen pass per letter stroke, like
              handwriting. Best with the tilted fixed nib, which puts the
              thick/thin contrast back.
  outline     the exact glyph outlines (hollow letters); every letter stroke
              is drawn twice (both edges).
  faithful    the centre line, with the chisel nib oriented piece by piece so
              the mark width follows the font's own stroke width (thick stems,
              hairlines): the font's shape comes from how the pen is held.

plus the hand-made single-stroke font of drawing.py ('builtin').

Units: everything returned here is in "cap units" (capital-letter height = 1,
baseline at y = 0, y up, first line starts at x = 0).
"""
import glob
import json
import math
import os

import numpy as np

from . import params as P

BUILTIN = 'builtin'
STYLES = ('faithful', 'centerline', 'outline')
FONT_DIRS = ['/usr/share/fonts', os.path.expanduser('~/.fonts'), os.path.expanduser('~/.local/share/fonts')]

# shown first in the font list (by file name stem), if installed
FAVOURITES = [
    ('Z003-MediumItalic', 'Chancery script (Z003)'),
    ('URWGothic-Book', 'Gothic sans (URW Gothic)'),
    ('C059-Roman', 'Century serif (C059)'),
    ('C059-Italic', 'Century italic (C059)'),
    ('P052-Roman', 'Palatino serif (P052)'),
    ('P052-Italic', 'Palatino italic (P052)'),
    ('NimbusRoman-Regular', 'Times serif (Nimbus Roman)'),
    ('NimbusSans-Regular', 'Helvetica sans (Nimbus Sans)'),
    ('NimbusMonoPS-Regular', 'Courier mono (Nimbus Mono)'),
    ('DejaVuSans', 'DejaVu Sans'),
    ('DejaVuSans-Bold', 'DejaVu Sans Bold'),
    ('Lato-Regular', 'Lato'),
    ('Ubuntu-R', 'Ubuntu'),
    ('OpenSans-Regular', 'Open Sans'),
    ('DroidSansFallbackFull', 'Droid Sans Fallback (Chinese / CJK only)'),
]
_SKIP = ('emoji', 'symbol', 'math', 'dingbat', 'd050000l', 'cmex', 'cmsy', 'cmmi', 'msam', 'msbm', 'esint',
         'opens___', 'wasy', 'rsfs', 'music')

# skeleton rasterisation: capital height in pixels
CAP_PX = 110


# ----------------------------------------------------------------------------
# Font catalogue
# ----------------------------------------------------------------------------
def user_font_dir():
    return P.data_path('fonts')


def _scan_files():
    files = []
    for d in FONT_DIRS + [user_font_dir()]:
        for ext in ('ttf', 'otf', 'TTF', 'OTF'):
            files += glob.glob(os.path.join(d, '**', '*.' + ext), recursive=True)
    return sorted(set(files))


def _font_label(path):
    from fontTools.ttLib import TTFont
    f = TTFont(path, lazy=True, fontNumber=0)
    try:
        cmap = f.getBestCmap() or {}
        latin = ord('A') in cmap and ord('a') in cmap
        cjk = 0x4E2D in cmap and 0x6587 in cmap   # 中 文
        if not latin and not cjk:
            return None                            # no Latin or Chinese letters (symbols, other scripts)
        name = f['name']
        fam = name.getDebugName(16) or name.getDebugName(1) or os.path.basename(path)
        sub = name.getDebugName(17) or name.getDebugName(2) or ''
        lab = fam if sub.lower() in ('', 'regular', 'book', 'roman') else '%s %s' % (fam, sub)
        return lab if latin else lab + ' (CJK only)'
    finally:
        f.close()


def list_fonts(refresh=False):
    """-> [(label, key)], favourites first; key is BUILTIN or a font file path.
    The scan is cached in data/fonts_index.json (keyed by file mtime)."""
    cache_path = P.data_path('fonts_index.json')
    cache = {}
    if not refresh and os.path.isfile(cache_path):
        try:
            with open(cache_path) as f:
                cache = json.load(f)
        except (OSError, ValueError):
            cache = {}
    out, changed = {}, False
    for path in _scan_files():
        low = os.path.basename(path).lower()
        if any(s in low for s in _SKIP):
            continue
        mt = os.path.getmtime(path)
        c = cache.get(path)
        if c is None or c.get('mtime') != mt:
            try:
                lab = _font_label(path)
            except Exception:                      # broken / unsupported font file
                lab = None
            c = {'mtime': mt, 'label': lab}
            cache[path] = c
            changed = True
        if c['label']:
            out[path] = c['label']
    if changed:
        try:
            with open(cache_path, 'w') as f:
                json.dump(cache, f, indent=0)
        except OSError:
            pass
    fav, used = [('Single stroke (built-in, a-z)', BUILTIN)], set()
    stems = {os.path.splitext(os.path.basename(p))[0]: p for p in out}
    for stem, label in FAVOURITES:
        if stem in stems:
            fav.append(('* ' + label, stems[stem]))
            used.add(stems[stem])
    user = [('[data/fonts] ' + out[p], p) for p in out if p.startswith(user_font_dir()) and p not in used]
    used.update(p for _, p in user)
    rest, seen = [], set()
    for p, lab in sorted(out.items(), key=lambda kv: kv[1].lower()):
        if p in used or lab in seen:               # same family in .ttf and .otf: keep one
            continue
        seen.add(lab)
        rest.append((lab, p))
    return fav + user + rest


def font_label(key, fonts=None):
    for lab, k in fonts or list_fonts():
        if k == key:
            return lab
    return os.path.basename(key)


# ----------------------------------------------------------------------------
# Outlines from the font file
# ----------------------------------------------------------------------------
_FONTS = {}


def _load(path):
    if not os.path.isfile(path) and os.path.basename(path) == path:
        path = os.path.join(user_font_dir(), path)
    if path not in _FONTS:
        from fontTools.ttLib import TTFont
        if not os.path.isfile(path):
            raise ValueError('font file %s not found' % path)
        f = TTFont(path, fontNumber=0)
        upm = f['head'].unitsPerEm
        os2 = f['OS/2'] if 'OS/2' in f else None
        cap = getattr(os2, 'sCapHeight', 0) if os2 is not None else 0
        gs = f.getGlyphSet()
        cmap = f.getBestCmap()
        if not cap:                                # measure the H
            cap = _glyph_bounds(gs, cmap.get(ord('H')))[1] or 0.7 * upm
        hhea = f['hhea']
        line = (hhea.ascent - hhea.descent + hhea.lineGap) or 1.2 * upm
        _FONTS[path] = {'font': f, 'gs': gs, 'cmap': cmap, 'upm': upm, 'cap': float(cap),
                        'line': float(line), 'hmtx': f['hmtx']}
    return _FONTS[path]


def _glyph_bounds(gs, gname):
    if gname is None:
        return (0, 0)
    from fontTools.pens.boundsPen import BoundsPen
    bp = BoundsPen(gs)
    gs[gname].draw(bp)
    return (bp.bounds[1], bp.bounds[3]) if bp.bounds else (0, 0)


def _flat_pen(gs, step, dx, dy, k):
    """fontTools pen that flattens a glyph to polylines (cap units)."""
    from fontTools.pens.basePen import BasePen

    class FlatPen(BasePen):
        def __init__(self):
            super().__init__(gs)
            self.contours, self.cur = [], None

        def _pt(self, p):
            return ((p[0] + dx) * k, (p[1] + dy) * k)

        def _moveTo(self, p):
            self.cur = [self._pt(p)]

        def _lineTo(self, p):
            self.cur.append(self._pt(p))

        def _bez(self, ctrl):
            ctrl = np.array([self.cur[-1]] + [self._pt(p) for p in ctrl])
            n = max(3, int(math.ceil(np.sum(np.hypot(*np.diff(ctrl, axis=0).T)) / step)))
            t = np.linspace(0, 1, n + 1)[1:, None]
            if len(ctrl) == 3:
                pts = (1 - t) ** 2 * ctrl[0] + 2 * (1 - t) * t * ctrl[1] + t ** 2 * ctrl[2]
            else:
                pts = ((1 - t) ** 3 * ctrl[0] + 3 * (1 - t) ** 2 * t * ctrl[1]
                       + 3 * (1 - t) * t ** 2 * ctrl[2] + t ** 3 * ctrl[3])
            self.cur += [tuple(p) for p in pts]

        def _qCurveToOne(self, p1, p2):
            self._bez([p1, p2])

        def _curveToOne(self, p1, p2, p3):
            self._bez([p1, p2, p3])

        def _closePath(self):
            if self.cur and len(self.cur) > 1:
                if self.cur[0] != self.cur[-1]:
                    self.cur.append(self.cur[0])
                self.contours.append(np.array(self.cur))
            self.cur = None

        _endPath = _closePath
    return FlatPen()


def text_layout(text, path, spacing=0.0, line_gap=1.0, align='left'):
    """-> (contours, box). contours: closed polylines in cap units, all glyphs,
    laid out line by line (\\n). box = (x0, y0, x1, y1): the text block (lines
    from cap top of the first to the baseline of the last). Missing glyphs are
    skipped and listed in box[4]."""
    F = _load(path)
    k = 1.0 / F['cap']
    lines = text.split('\n')
    line_h = F['line'] * k * line_gap
    contours, widths, missing = [], [], set()
    placed = []
    for li, ln in enumerate(lines):
        x, glyphs = 0.0, []
        for ch in ln:
            g = F['cmap'].get(ord(ch))
            if g is None:
                if not ch.isspace():
                    missing.add(ch)
                g = F['cmap'].get(32)
                adv = F['hmtx'][g][0] if g else F['upm'] * 0.3
                x += adv * k + spacing
                continue
            glyphs.append((g, x))
            x += F['hmtx'][g][0] * k + spacing
        w = max(0.0, x - spacing) if ln else 0.0
        widths.append(w)
        placed.append((glyphs, -li * line_h))
    W = max(widths) if widths else 0.0
    for (glyphs, y), w in zip(placed, widths):
        off = {'left': 0.0, 'center': (W - w) / 2, 'right': W - w}[align]
        for g, x in glyphs:
            pen = _flat_pen(F['gs'], 0.02, (x + off) / k, y / k, k)
            F['gs'][g].draw(pen)
            contours += pen.contours
    y_last = -(len(lines) - 1) * line_h
    return contours, (0.0, y_last, W, 1.0, sorted(missing))


def _signed_area(c):
    x, y = c[:, 0], c[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def rasterize(contours, px_per_unit, pad=6):
    """Non-zero-winding fill of glyph contours -> (0/1 mask, to_units(px) fn)."""
    import cv2
    allp = np.vstack(contours)
    lo, hi = allp.min(0), allp.max(0)
    W = int(math.ceil((hi[0] - lo[0]) * px_per_unit)) + 2 * pad
    H = int(math.ceil((hi[1] - lo[1]) * px_per_unit)) + 2 * pad
    wind = np.zeros((H, W), np.int16)
    sh = 4                                          # sub-pixel bits for fillPoly
    for c in contours:
        if len(c) < 3:
            continue
        px = np.stack([(c[:, 0] - lo[0]) * px_per_unit + pad, (hi[1] - c[:, 1]) * px_per_unit + pad], 1)
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(px * (1 << sh)).astype(np.int32)], 1, cv2.LINE_8, sh)
        # y is flipped in the image, so a counter-clockwise font contour turns clockwise
        wind += m.astype(np.int16) * (1 if _signed_area(c) > 0 else -1)
    mask = (wind != 0).astype(np.uint8)

    def to_units(xy_px):
        xy_px = np.asarray(xy_px, float)
        return np.stack([(xy_px[:, 0] - pad) / px_per_unit + lo[0], hi[1] - (xy_px[:, 1] - pad) / px_per_unit], 1)
    return mask, to_units


def _smooth(s, n=2):
    """Moving average (window 2n+1) keeping the end points; closed loops wrap."""
    if len(s) < 2 * n + 2:
        return s
    closed = np.allclose(s[0], s[-1])
    if closed:
        body = s[:-1]
        ext = np.vstack([body[-n:], body, body[:n]])
        k = np.ones(2 * n + 1) / (2 * n + 1)
        out = np.stack([np.convolve(ext[:, i], k, 'valid') for i in range(2)], 1)
        return np.vstack([out, out[:1]])
    k = np.ones(2 * n + 1) / (2 * n + 1)
    ext = np.vstack([np.repeat(s[:1], n, 0), s, np.repeat(s[-1:], n, 0)])
    out = np.stack([np.convolve(ext[:, i], k, 'valid') for i in range(2)], 1)
    out[0], out[-1] = s[0], s[-1]
    return out


def skeleton(contours, cap_px=CAP_PX):
    """Glyph contours (cap units) -> [(centre line (N,2), full stroke width (N,))],
    both in cap units. Dots (i, j, punctuation) come as one-point strokes with
    the dot's diameter."""
    import cv2
    from . import lineart as LA
    if not contours:
        return []
    mask, to_units = rasterize(contours, cap_px)
    return skeleton_mask(mask, to_units, cap_px)


def skeleton_mask(mask, to_units, cap_px):
    """skeleton() of a 0/1 ink mask; to_units maps pixels to units, cap_px = px per unit."""
    import cv2
    from . import lineart as LA
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    sk = LA.clean_staircase(LA.zhang_suen(mask))
    on = dist[sk > 0]
    stroke_w = 2.0 * float(np.median(on)) if on.size else 4.0
    sk = LA.prune_spurs(sk, max(6, int(1.2 * stroke_w)))
    pieces = [np.array(ln, float)[:, ::-1] for ln in LA.trace_skeleton(sk) if len(ln) >= 2]
    pieces = LA.link_strokes(pieces, max_gap=3.0)
    H, W = mask.shape
    out, kept = [], []
    for s in pieces:
        L = float(np.sum(np.hypot(*np.diff(s, axis=0).T)))
        if L < 0.6 * stroke_w:                      # leftover specks
            continue
        kept.append(s)
        ix = np.clip(np.round(s).astype(int), 0, [W - 1, H - 1])
        w = np.maximum(2.0 * dist[ix[:, 1], ix[:, 0]] - 1.0, 1.0)   # centre-to-edge x 2, pixel-centre corrected
        out.append((to_units(_smooth(s)), _smooth(np.c_[w, w])[:, 0] / cap_px))
    # dots: blobs whose skeleton got pruned away / was too short
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    covered = np.zeros(n, bool)
    for s in kept:
        for x, y in s[:: max(1, len(s) // 8)].astype(int):
            covered[lab[min(y, H - 1), min(x, W - 1)]] = True
    for i in range(1, n):
        if not covered[i] and st[i, 4] > 4:
            out.append((to_units(cen[i:i + 1]), np.array([2.0 * math.sqrt(st[i, 4] / math.pi) / cap_px])))
    return out


def centerlines(contours, cap_px=CAP_PX):
    """Glyph contours (cap units) -> centre-line strokes (cap units)."""
    return [p for p, _ in skeleton(contours, cap_px)]


# ----------------------------------------------------------------------------
# Nib-faithful strokes: choose the chisel orientation so the mark width follows
# the font's own stroke width
# ----------------------------------------------------------------------------
def pen_model(pen=None):
    """Mark-width model (mm) + planner settings; pen (a layout's 'pen' dict) overrides."""
    m = {'w_thick': P.NIB_W_THICK_MM, 'w_thin': P.NIB_W_THIN_MM, 'w_vertical': P.NIB_W_VERTICAL_MM,
         'switch': P.FAITHFUL_SWITCH_COST, 'step': P.FAITHFUL_STEP_MM, 'nib_step': P.FAITHFUL_NIB_STEP_DEG,
         'tilt': P.BROAD_TILT, 'allow_vertical': True, 'fill': P.FAITHFUL_FILL}
    if not any((pen or {}).get(k) is not None for k in ('w_thin', 'w_thick', 'ink_spread_mm')):
        try:
            with open(P.data_path('pen_width.json')) as f:
                widths = json.load(f)
            thin, thick = float(widths['w_thin']), float(widths['w_thick'])
            if 0 < thin < thick <= 10:
                m.update(w_thin=thin, w_thick=thick, measured_ink=True)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    for k in m:
        if pen and pen.get(k) is not None:
            m[k] = type(m[k])(pen[k])
    return m


def pen_options(m):
    """[(tilt deg, nib axis on the paper deg or None for the vertical pen)]."""
    opts = [(m['tilt'], float(d)) for d in np.arange(0.0, 180.0 - 1e-9, m['nib_step'])]
    if m['allow_vertical']:
        opts.append((0.0, None))
    return opts


def mark_width(theta_deg, opt, m):
    """Mark width (mm) of a stroke running at theta_deg (paper) for one pen option."""
    tilt, nib = opt
    if nib is None:
        return np.full(np.shape(theta_deg), m['w_vertical'], float)
    a = np.radians(np.asarray(theta_deg, float) - nib)
    return m['w_thick'] * np.abs(np.cos(a)) + m['w_thin'] * np.abs(np.sin(a))


def _resample(pts, w, step):
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-9:
        return pts[:1], w[:1]
    n = max(1, int(math.ceil(s[-1] / step)))
    t = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1), np.interp(t, s, w)


def orient_stroke(pts, w, m, opts):
    """Viterbi over one centre line: per segment, the pen option whose mark width
    is closest to the font width w; changing option costs m['switch'] (the pen
    lifts and re-orients). -> [(option index, piece points, font widths)], segment errors."""
    pts, w = _resample(np.asarray(pts, float), np.asarray(w, float), m['step'])
    if len(pts) < 2:
        return [], None
    d = np.diff(pts, axis=0)
    L = np.hypot(*d.T)
    th = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    wt = 0.5 * (w[:-1] + w[1:])
    wm = np.stack([mark_width(th, o, m) for o in opts], 1)            # (n, K)
    cost = L[:, None] * (wm - wt[:, None]) ** 2
    n, K = cost.shape
    D = cost[0].copy()
    back = np.zeros((n, K), int)
    idx = np.arange(K)
    for k in range(1, n):
        b = int(D.argmin())
        sw = D[b] + m['switch']
        back[k] = np.where(D <= sw, idx, b)
        D = np.minimum(D, sw) + cost[k]
    lab = np.zeros(n, int)
    lab[-1] = int(D.argmin())
    for k in range(n - 1, 0, -1):
        lab[k - 1] = back[k, lab[k]]
    pieces, a = [], 0
    for k in range(1, n + 1):
        if k == n or lab[k] != lab[a]:
            p0 = max(0, a - 1)                     # overlap the previous piece by one step
            pieces.append((int(lab[a]), pts[p0:k + 1], w[p0:k + 1]))
            a = k
    err = np.abs(wm[np.arange(n), lab] - wt)
    return pieces, (L, err, wt)


def fill_passes(pts, w, nib, m, min_off=0.6, min_len=1.5):
    """Extra passes (same pen orientation) where the font stroke is wider than
    the mark: one along each edge, offset (w - mark)/2 from the centre line so the
    outer mark edge follows the font's edge (plus a middle pass on each side where
    the stroke is wider than ~2.8 marks). Only where the offset > min_off mm."""
    pts, w = np.asarray(pts, float), np.asarray(w, float)
    if len(pts) < 2:
        return []
    d = np.gradient(pts, axis=0)
    ok = np.hypot(*d.T) > 1e-9
    if not ok.any():
        return []
    d[~ok] = d[ok][0]
    d /= np.hypot(*d.T)[:, None]
    nrm = np.c_[-d[:, 1], d[:, 0]]
    mw = mark_width(np.degrees(np.arctan2(d[:, 1], d[:, 0])), (m['tilt'], nib), m)
    off = np.clip(w / 2 - mw / 2, 0.0, None)
    if len(off) >= 5:                               # no jitter in the offset
        off = np.convolve(np.r_[off[:2], off, off[-2:]], np.ones(5) / 5, 'valid')
    out = []

    def runs(q, keep):
        i = 0
        while i < len(q):
            if not keep[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(q) and keep[j + 1]:
                j += 1
            seg = q[i:j + 1]
            if len(seg) >= 2 and np.sum(np.hypot(*np.diff(seg, axis=0).T)) >= min_len:
                out.append(seg)
            i = j + 1
    for sgn in (1.0, -1.0):
        runs(pts + sgn * off[:, None] * nrm, off > min_off)
        runs(pts + sgn * 0.5 * off[:, None] * nrm, w > 2.8 * mw)
    return out


_FCACHE = {}


def is_faithful(item):
    """True if the item is drawn nib-faithfully (a real font in 'faithful' style, or an image)."""
    if item.get('image'):
        return item.get('style') != 'centerline'      # a picture in centre lines: the pen vertical, line for line
    return item.get('style') == 'faithful' and item.get('font', BUILTIN) != BUILTIN


def image_path(path):
    """Image item path: absolute, or relative to data/images/."""
    return path if os.path.isabs(path) else P.data_path('images', path)


def image_ink(path, height_px=None, dark=None):
    """Dark ink of a picture (e.g. a lettering sample), 0/1, cropped to the ink;
    the picture is first resampled to height_px (FAITHFUL_IMAGE_PX)."""
    import cv2
    img = cv2.imread(image_path(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError('cannot read image %s' % image_path(path))
    H = height_px or P.FAITHFUL_IMAGE_PX
    if img.shape[0] != H:
        img = cv2.resize(img, None, fx=H / img.shape[0], fy=H / img.shape[0], interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(img, (3, 3), 0)
    if dark is None:
        dark, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (g < dark).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = np.zeros(n, bool)
    small[1:] = st[1:, 4] < max(6, (H / 300.0) ** 2 * 4)     # specks / JPEG noise
    ink[small[lab]] = 0
    ys, xs = np.nonzero(ink)                        # crop to the ink: size_mm = height of the letters
    if len(xs):
        ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return ink


def image_skeleton(path, height_px=None, dark=None):
    """Dark ink of a picture -> (skeleton() strokes, box). The picture is cropped
    to its ink. Units: ink height = 1, y up, origin at the lower-left corner."""
    ink = image_ink(path, height_px, dark)
    h, w = ink.shape
    pad = 6
    mask = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    mask[pad:pad + h, pad:pad + w] = ink

    def to_units(xy_px):
        xy_px = np.asarray(xy_px, float)
        return np.stack([(xy_px[:, 0] - pad) / h, (h - (xy_px[:, 1] - pad)) / h], 1)
    return skeleton_mask(mask, to_units, float(h)), (0.0, 0.0, w / float(h), 1.0)


ANALYZERS = ('nibfit', 'skeleton')


def item_analyzer(item, pen=None):
    """'nibfit' or 'skeleton': the item's own choice, else the layout pen's, else FAITHFUL_ANALYZER."""
    a = item.get('analyzer') or (pen or {}).get('analyzer') or P.FAITHFUL_ANALYZER
    if a not in ANALYZERS:
        raise ValueError('analyzer %r: use one of %s' % (a, ', '.join(ANALYZERS)))
    return a


def item_faithful(item, pen=None):
    """Nib-faithful plan of one text item, in paper mm:
    {'pieces': [{'pts', 'tilt', 'nib' (paper deg, None = vertical), 'opt'}],
     'err_mm': mean |mark - font width|, 'too_wide': share of length wider than
     the thick nib, 'p90_cap': 90th-percentile font stroke width / capital height}."""
    m = pen_model(pen)
    key = (json.dumps(item, sort_keys=True), json.dumps(m, sort_keys=True), json.dumps(pen or {}, sort_keys=True))
    if key in _FCACHE:
        return _FCACHE[key]
    font = item.get('font', BUILTIN)
    if not item.get('image') and (font == BUILTIN or not item.get('text', '').strip()):
        res = {'pieces': [], 'err_mm': 0.0, 'too_wide': 0.0, 'p90_cap': 0.0}
        _FCACHE[key] = res
        return res
    if item_analyzer(item, pen) == 'nibfit':       # fit swept-nib strokes to the ink (nibfit/)
        from .nibfit import layout as NF
        res = NF.item_pieces(item, m, pen)
        if len(_FCACHE) > 100:
            _FCACHE.clear()
        _FCACHE[key] = res
        return res
    if item.get('image'):                           # picture: size_mm = height of its ink on the paper
        ck = ('img', item['image'], item.get('image_px'), item.get('dark'))
        if ck not in _CACHE:
            _CACHE[ck] = image_skeleton(item['image'], item.get('image_px'), item.get('dark'))
        sk, box = _CACHE[ck]
    else:
        contours, box = text_layout(item['text'], font, item.get('spacing', 0.0), item.get('line_gap', 1.0),
                                    item.get('align', 'left'))
        ck = ('skel', item['text'], font, item.get('spacing', 0.0), item.get('line_gap', 1.0), item.get('align'))
        if ck not in _CACHE:
            _CACHE[ck] = skeleton(contours, P.FAITHFUL_CAP_PX)
        sk = _CACHE[ck]
    k = float(item.get('size_mm', 20.0))
    mid = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    a = math.radians(item.get('rotate', 0.0))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    c = np.array([item.get('u', 0.0), item.get('v', 0.0)], float)
    opts = pen_options(m)
    pieces, Ls, errs, wts = [], [], [], []
    for pts, w in sk:
        P_ = ((pts - mid) * k) @ R.T + c
        W_ = w * k
        if len(P_) == 1:                            # dot: a short stroke along a tilted nib axis makes a
            d = W_[0]                               # w_thick x (length + w_thin) block ~ the dot's size
            ti = [i for i, o in enumerate(opts) if o[1] is not None]
            if d <= 1.3 * m['w_vertical'] or not ti:
                vi = [i for i, o in enumerate(opts) if o[1] is None]
                oi = vi[0] if vi else ti[0]
                pieces.append({'pts': P_, 'opt': oi, 'tilt': opts[oi][0], 'nib': opts[oi][1]})
                continue
            oi = min(ti, key=lambda i: abs(((opts[i][1] - item.get('rotate', 0.0) - 90.0) + 90.0) % 180.0 - 90.0))
            a_ = math.radians(opts[oi][1])
            half = 0.5 * max(0.0, min(d, m['w_thick']) - m['w_thin']) * np.array([math.cos(a_), math.sin(a_)])
            pieces.append({'pts': np.vstack([P_[0] - half, P_[0] + half]) if half.any() else P_,
                           'opt': oi, 'tilt': opts[oi][0], 'nib': opts[oi][1]})
            continue
        res, st = orient_stroke(P_, W_, m, opts)
        for oi, pp, ww in res:
            pieces.append({'pts': pp, 'opt': oi, 'tilt': opts[oi][0], 'nib': opts[oi][1]})
            if m['fill'] and opts[oi][1] is not None:
                for fp in fill_passes(pp, ww, opts[oi][1], m):
                    pieces.append({'pts': fp, 'opt': oi, 'tilt': opts[oi][0], 'nib': opts[oi][1], 'fill': True})
        if st is not None:
            Ls.append(st[0])
            errs.append(st[1])
            wts.append(st[2])
    if Ls:
        L, E, WT = np.concatenate(Ls), np.concatenate(errs), np.concatenate(wts)
        err = float((L * E).sum() / max(L.sum(), 1e-9))
        too = float(L[WT > 1.15 * m['w_thick']].sum() / max(L.sum(), 1e-9))
        order = np.argsort(WT)
        cum = np.cumsum(L[order])
        p90 = float(WT[order][np.searchsorted(cum, 0.9 * cum[-1])]) / k
    else:
        err, too, p90 = 0.0, 0.0, 0.0
    # vertical pieces: any nib rotation works; keep the item's most used one (less turning)
    used = [pc['nib'] for pc in pieces if pc['nib'] is not None]
    keep = max(set(used), key=used.count) if used else (item.get('rotate', 0.0) + 90.0) % 180.0
    for pc in pieces:
        pc['nib_c'] = pc['nib'] if pc['nib'] is not None else keep
    res = {'pieces': pieces, 'err_mm': err, 'too_wide': too, 'p90_cap': p90}
    if len(_FCACHE) > 100:
        _FCACHE.clear()
    _FCACHE[key] = res
    return res


def mark_shapes(piece, m):
    """Simulated ink of one piece (paper mm): ('poly', [quad/hexagon arrays]) for the
    tilted chisel (a w_thick x w_thin rectangle swept along the piece, its long
    side across the nib axis), ('line', pts, width) for the vertical pen."""
    pts = np.asarray(piece['pts'], float)
    if piece['nib'] is None:
        return ('line', pts, m['w_vertical'])
    a = math.radians(piece['nib'])
    ax = np.array([math.cos(a), math.sin(a)]) * m['w_thin'] / 2       # along the nib axis: thin side
    pr = np.array([-math.sin(a), math.cos(a)]) * m['w_thick'] / 2     # across it: the chisel edge
    rect = np.array([ax + pr, -ax + pr, -ax - pr, ax - pr])
    if len(pts) == 1:
        return ('poly', [rect + pts[0]])
    polys = []
    for p, q in zip(pts[:-1], pts[1:]):
        polys.append(_hull(np.vstack([rect + p, rect + q])))
    return ('poly', polys)


def _hull(pts):
    """Convex hull (monotone chain), counter-clockwise."""
    P_ = sorted(map(tuple, np.round(pts, 6)))
    if len(P_) < 3:
        return np.array(P_)

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, hi = half(P_), half(P_[::-1])
    return np.array(lo[:-1] + hi[:-1])


def item_outline(item):
    """The font's true glyph outlines for an item (paper mm), for comparison."""
    font = item.get('font', BUILTIN)
    if font == BUILTIN or not item.get('text', '').strip():
        return []
    return item_strokes(dict(item, style='outline'))


# ----------------------------------------------------------------------------
# Built-in single-stroke font
# ----------------------------------------------------------------------------
BUILTIN_CAP = 1.6          # the built-in font's ascender height (its x-height is 1)


def _builtin_layout(text, spacing=0.0, line_gap=1.0, align='left'):
    from . import drawing as D
    g = D._glyphs()
    lines = text.lower().split('\n')
    line_h = 2.6 * line_gap
    strokes, missing, rows = [], set(), []
    for li, ln in enumerate(lines):
        x, row = 0.0, []
        for ch in ln:
            if ch not in g:
                missing.add(ch)
                ch = ' '
            w, ss = g[ch]
            row += [np.asarray(s, float) + [x, -li * line_h] for s in ss]
            x += w + 0.3 + spacing * BUILTIN_CAP
        rows.append((row, max(0.0, x - 0.3 - spacing * BUILTIN_CAP) if ln else 0.0))
    W = max(w for _, w in rows) if rows else 0.0
    for row, w in rows:
        off = {'left': 0.0, 'center': (W - w) / 2, 'right': W - w}[align]
        strokes += [s + [off, 0.0] for s in row]
    k = 1.0 / BUILTIN_CAP
    strokes = [s * k for s in strokes]
    return strokes, (0.0, -(len(lines) - 1) * line_h * k, W * k, 1.0, sorted(missing))


# ----------------------------------------------------------------------------
# Public: text -> strokes
# ----------------------------------------------------------------------------
_CACHE = {}


def text_strokes(text, font=BUILTIN, style='centerline', spacing=0.0, line_gap=1.0, align='left'):
    """-> (strokes, box) in cap units (see module doc). box = (x0, y0, x1, y1,
    missing_chars). Cached."""
    key = (text, font, style, round(spacing, 4), round(line_gap, 4), align)
    if key in _CACHE:
        return _CACHE[key]
    if not text.strip():
        res = ([], (0.0, 0.0, 0.0, 1.0, []))
    elif font == BUILTIN:
        res = _builtin_layout(text, spacing, line_gap, align)
    else:
        if style not in STYLES:
            raise ValueError('style %r: use one of %s' % (style, ', '.join(STYLES)))
        contours, box = text_layout(text, font, spacing, line_gap, align)
        if style == 'outline':
            res = (contours, box)
        elif style == 'faithful':                   # centre lines at the width-measuring resolution
            res = ([p for p, _ in skeleton(contours, P.FAITHFUL_CAP_PX)], box)
        else:
            res = (centerlines(contours), box)
    if len(_CACHE) > 200:
        _CACHE.clear()
    _CACHE[key] = res
    return res


def item_strokes(item):
    """One layout item -> strokes in paper mm (u, v).

    item: text, font, style, size_mm (capital height), u, v (centre of the text
    block on the paper), rotate (deg, counter-clockwise seen from above),
    spacing (extra letter spacing, in cap heights), line_gap, align.
    A picture item (image): the centre lines of its ink, size_mm = the ink's height."""
    if item.get('image'):
        sk, box = image_skeleton(item['image'], item.get('image_px'), item.get('dark'))
        strokes = [p for p, _ in sk]
    else:
        strokes, box = text_strokes(item.get('text', ''), item.get('font', BUILTIN), item.get('style', 'centerline'),
                                    item.get('spacing', 0.0), item.get('line_gap', 1.0), item.get('align', 'left'))
    k = float(item.get('size_mm', 20.0))
    mid = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    a = math.radians(item.get('rotate', 0.0))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    c = np.array([item.get('u', 0.0), item.get('v', 0.0)], float)
    return [((np.asarray(s, float) - mid) * k) @ R.T + c for s in strokes]


def item_box(item):
    """Corners (4x2, paper mm) of an item's text block, and the missing chars."""
    _, box = text_strokes(item.get('text', ''), item.get('font', BUILTIN), item.get('style', 'centerline'),
                          item.get('spacing', 0.0), item.get('line_gap', 1.0), item.get('align', 'left'))
    k = float(item.get('size_mm', 20.0))
    x0, y0, x1, y1 = box[:4]
    y0 -= 0.25                                       # room for descenders
    mid = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    pts = (np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) - mid) * k
    a = math.radians(item.get('rotate', 0.0))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return pts @ R.T + [item.get('u', 0.0), item.get('v', 0.0)], box[4]


# ----------------------------------------------------------------------------
# Layout files (data/layouts/NAME.json), written by draw_ui, drawn by `draw run layout:NAME`
# ----------------------------------------------------------------------------
def layout_path(name):
    if name.endswith('.json') and os.path.sep in name:
        return name
    return P.data_path('layouts', os.path.splitext(name)[0] + '.json')


def load_layout(name):
    path = layout_path(name)
    if not os.path.isfile(path):
        raise ValueError('no layout %s' % path)
    with open(path) as f:
        return json.load(f)


def save_layout(name, layout):
    path = layout_path(name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(layout, f, indent=1)
    return path


def layout_strokes(layout):
    """-> list of (item, strokes in paper mm) for the non-empty items."""
    out = []
    for it in layout.get('items', []):
        s = item_strokes(it)
        if s:
            out.append((it, s))
    return out
