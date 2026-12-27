"""PenGPT handwriting as a stroke source for the drawing pipeline.

PenGPT (https://github.com/greydanus/pengpt, Apache-2.0; pen.py here is its
numpy-only inference file, vendored verbatim) is a small transformer that
writes text as pen strokes in the style of one of ~1,200 writers. It knows
only WHERE the pen goes (centre lines, pen up/down): no pressure or width.
The width comes from our own pen: drawn with the tilted chisel at a fixed nib
angle (`--fixed-nib`), every stroke gets the thick/thin of a broad-nib pen
from its direction alone, which is what a calligrapher's pen does.

Sources (drawing.load_source):

    pengpt:hello world
    pengpt[writer=1xbo4,seed=3,temp=0.5]:hello world|second line

options: writer (an id from `writers`, its index, or the name of a hand
fitted from a photo by `draw mimic`: data/pengpt/hands/NAME.npy), seed, temp
(0 = the most likely ink; 0.3..0.7 = livelier; a fitted hand has its own), topk, wrap (line width in
x-heights before a new line; '|' also starts one), pack (tighten the
letter gaps to at most this many measured x-heights per character). Defaults: params PENGPT_*.
Strokes come out y up, x-height 1, baseline of the first line at y 0, in
writing order (draw with --keep-order to write like a hand).

    python -m send_script.pengpt writers
    python -m send_script.pengpt sheet "robot" [--n 12] [--temp 0.5] [--nib 130]
        -> data/pengpt/sheet_*.png: one sample per writer, rendered with our
           chisel, so a nice hand can be picked for the demo
"""
import argparse
import os
import re

import numpy as np

from .. import params as P

X_HEIGHT = 0.123          # PenGPT's handwriting x-height (training frame units)
_SPEC = re.compile(r'^pengpt(?:\[([^\]]*)\])?:(.*)$', re.S)
_PEN = {}


def model():
    """The handwriting model (downloaded once into data/pengpt/, ~6 MB)."""
    path = P.data_path('pengpt', P.PENGPT_MODEL)
    if path not in _PEN:
        from . import pen
        _PEN[path] = pen.Pen(path)
    return _PEN[path]


def writers():
    return [w for w in model().writers if w]


def hand_path(name):
    """A hand fitted from a photo (`draw mimic`): data/pengpt/hands/NAME.npy."""
    return name if name.endswith('.npy') else P.data_path('pengpt', 'hands', name + '.npy')


def hands():
    d = P.data_path('pengpt', 'hands')
    return sorted(f[:-4] for f in os.listdir(d) if f.endswith('.npy')) if os.path.isdir(d) else []


def _writer(w):
    """-> (writer for Pen.write: id string or style vector, the hand's own temperature or None)."""
    if w in (None, ''):
        return '', None
    if isinstance(w, np.ndarray):
        return w, None
    w = str(w)
    if os.path.isfile(hand_path(w)):
        style = np.load(hand_path(w))
        return style[:-1].astype(np.float32), float(style[-1])
    names = model().writers
    if w in names:
        return w, None
    if w.isdigit() and int(w) < len(names):
        return names[int(w)], None
    raise ValueError('pengpt: unknown writer %r: not a hand in data/pengpt/hands (%s) nor a PenGPT writer '
                     '(`python -m send_script.pengpt writers`)' % (w, ', '.join(hands()) or 'none'))


def parse(src):
    """'pengpt[k=v,...]:text' -> (text, options dict)."""
    m = _SPEC.match(src)
    if not m:
        raise ValueError('not a pengpt source: %r' % src)
    opts = {'writer': P.PENGPT_WRITER, 'seed': P.PENGPT_SEED, 'temp': None,
            'topk': P.PENGPT_TOP_K, 'wrap': P.PENGPT_WRAP, 'pack': None}
    for kv in filter(None, (s.strip() for s in (m.group(1) or '').split(','))):
        k, _, v = kv.partition('=')
        k = {'temperature': 'temp', 'top_k': 'topk', 'w': 'writer'}.get(k.strip(), k.strip())
        if k not in opts:
            raise ValueError('pengpt option %r: use %s' % (k, ', '.join(opts)))
        v = v.strip()
        opts[k] = v if k == 'writer' else (int(v) if k in ('seed', 'topk') else float(v))
    return m.group(2), opts


def handwrite(text, writer='', seed=0, temp=None, topk=None, wrap=None):
    """Text -> strokes [(N,2)], y up, x-height 1, in writing order. writer: a
    PenGPT writer id / index, a fitted hand's name, or a style vector; temp None:
    the hand's own temperature (fitted hands), else PENGPT_TEMPERATURE."""
    from . import pen
    pm = model()
    writer, own_temp = _writer(writer)
    if temp is None:
        temp = own_temp if own_temp is not None else P.PENGPT_TEMPERATURE
    gap = 0.55                                  # baseline to baseline (as pen.layout: ~4.5 x-heights)
    space = 0.16
    width = (wrap or 1e9) * X_HEIGHT
    out, y = [], 0.0
    for li, ln in enumerate(re.split(r'[|\n]', text)):
        words = pm.write(ln, writer, float(temp), int(topk) if topk else None, int(seed) + 1000 * li) \
            if ln.strip() else []
        x = 0.0
        for p in words:                         # each word: (N,3) x, y (down), pen flag
            if not len(p):
                continue
            p = p - [p[:, 0].min(), 0.0, 0.0]
            if x > 0 and x + p[:, 0].max() > width:
                x, y = 0.0, y + gap
            for a, b in pen.strokes(p):
                s = p[a:b, :2] + [x, y]
                keep = np.r_[True, (np.abs(np.diff(s, axis=0)) > 1e-9).any(1)]
                out.append(s[keep] * [1.0, -1.0] / X_HEIGHT)
            x += p[:, 0].max() + space
        y += gap
    return out


def x_height(strokes, frac=0.25):
    """Measured x-height of handwriting strokes (units: the model's nominal x-height),
    first line only (y 0 = its baseline; later lines sit 4.5 x-heights lower): the
    median height of strokes that stay in the x-height zone (o, c, i, r... no
    ascender or descender); with fewer than 3 of those, PenGPT's tracing.core_band
    'band' estimate (overestimates on one word: ascender ink widens the band;
    claude_bot 'robotics': letters 0.49-0.81, band 0.89, 2026-12-08)."""
    ss = [np.asarray(s, float) for s in strokes if len(s) and np.asarray(s, float)[:, 1].mean() > -2.0] or \
        [np.asarray(s, float) for s in strokes if len(s)]
    short = [np.ptp(s[:, 1]) for s in ss if len(s) > 2 and s[:, 1].min() > -0.35 and s[:, 1].max() < 1.25
             and np.ptp(s[:, 1]) > 0.25]
    if len(short) >= 3:
        return float(np.median(short))
    pts = []
    for s in ss:                                          # densify: ink, not sample points
        if len(s) < 2:
            pts.append(s)
            continue
        seg = np.diff(s, axis=0)
        n = np.maximum(1, (np.hypot(*seg.T) / 0.01).astype(int))
        pts.append(np.concatenate([s[i] + seg[i] * np.linspace(0, 1, n[i], endpoint=False)[:, None]
                                   for i in range(len(seg))] + [s[-1:]]))
    y = np.concatenate(pts)[:, 1]
    hist, edges = np.histogram(y, bins=40)
    hist = np.convolve(hist, np.ones(3) / 3, 'same')
    lo = hi = peak = int(hist.argmax())
    while hi + 1 < len(hist) and hist[hi + 1] >= frac * hist[peak]:
        hi += 1
    while lo > 0 and hist[lo - 1] >= frac * hist[peak]:
        lo -= 1
    return float(edges[hi + 1] - edges[lo])


def _tighten_line(ss, f):
    """Shrink the gaps between strokes (left to right, in writing order) to f of
    their width, keeping every stroke's shape. A stroke that starts inside the ink
    already placed (t crossbar, i dot, a delayed accent) moves with the stroke it
    lies on, so it stays on its letter."""
    out, placed, right, shift = [], [], -np.inf, 0.0
    for s in ss:
        x0, x1 = float(s[:, 0].min()), float(s[:, 0].max())
        if x0 > right:                                   # a gap to the ink so far: shrink it
            if np.isfinite(right):
                shift -= (1.0 - f) * (x0 - right)
            sh = shift
        else:                                            # on earlier ink: that stroke's shift
            mid = (x0 + x1) / 2
            best = min(placed, key=lambda q: 0.0 if q[0] <= mid <= q[1] else min(abs(mid - q[0]), abs(mid - q[1])))
            sh = best[2]
        placed.append((x0, x1, sh))
        out.append(s + [sh, 0.0])
        right = max(right, x1)
    return out


def _width(ss):
    return max(s[:, 0].max() for s in ss) - min(s[:, 0].min() for s in ss)


def pack(strokes, text, density, f_min=0.2):
    """Tighten each line's letter gaps until it is at most `density` x-heights wide
    per character (the human's measured spacing; PenGPT's fitted hands can space
    letters ~1.4x wider than the person, 2026-12-08). x-height = x_height(strokes)."""
    xh = x_height(strokes)
    lines = {}
    for s in strokes:                                    # lines are 4.47 x-heights apart (handwrite)
        lines.setdefault(int(round(-float(np.asarray(s)[:, 1].mean()) / (0.55 / X_HEIGHT))), []).append(np.asarray(s, float))
    texts = re.split(r'[|\n]', text)
    out = []
    for li in sorted(lines):
        ss = lines[li]
        n = len(texts[li]) if 0 <= li < len(texts) else len(text)
        target = density * n * xh
        if _width(ss) <= target:
            out += ss
            continue
        lo, hi = f_min, 1.0                              # width grows with f: bisect
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if _width(_tighten_line(ss, mid)) <= target else (lo, mid)
        out += _tighten_line(ss, lo)
    return out


def strokes_for(src):
    """drawing.load_source hook: -> (strokes, info)."""
    text, o = parse(src)
    if not text.strip():
        raise ValueError('pengpt: no text')
    ss = handwrite(text, o['writer'], o['seed'], o['temp'], o['topk'], o['wrap'])
    if o['pack']:
        ss = pack(ss, text, o['pack'])
    name = 'pengpt_' + re.sub(r'[^A-Za-z0-9]+', '_', text).strip('_')[:40]
    return ss, {'kind': 'pengpt', 'name': name, 'units': 'font', 'pengpt': dict(o, text=text)}


# ----------------------------------------------------------------------------
# Picking a hand: contact sheet rendered with our chisel at a fixed nib angle
# ----------------------------------------------------------------------------
def render(strokes, xh_mm, nib_deg, px_per_mm=6.0, w_thick=None, w_thin=None, pad_mm=6.0):
    """Strokes (x-height units, y up) at x-height xh_mm -> grey image of the
    chisel's ink (w_thick x w_thin rectangle, long side across the nib axis,
    as fonts.mark_width)."""
    import cv2
    wt = (w_thick or P.NIB_W_THICK_MM) + 2 * P.INK_SPREAD_MM
    wn = (w_thin or P.NIB_W_THIN_MM) + 2 * P.INK_SPREAD_MM
    pts = [np.asarray(s, float) * xh_mm for s in strokes if len(s)]
    allp = np.vstack(pts)
    lo, hi = allp.min(0) - pad_mm, allp.max(0) + pad_mm
    W, H = (np.ceil((hi - lo) * px_per_mm)).astype(int) + 1
    img = np.full((H, W), 255, np.uint8)
    a = np.radians(nib_deg)
    ax = np.array([np.cos(a), np.sin(a)]) * wn / 2          # as fonts.piece_ink: thin side along the nib
    pr = np.array([-np.sin(a), np.cos(a)]) * wt / 2         # axis, chisel edge across it -> strokes ALONG
    #                                                         the axis are thick (fonts.mark_width)
    rect = np.array([ax + pr, -ax + pr, -ax - pr, ax - pr])

    def to_px(q):
        q = (q - lo) * px_per_mm
        return np.stack([q[:, 0], H - 1 - q[:, 1]], 1)
    for s in pts:
        if len(s) == 1:
            s = np.vstack([s, s])
        for p, q in zip(s[:-1], s[1:]):
            poly = cv2.convexHull(np.round(to_px(np.vstack([rect + p, rect + q])) * 16).astype(np.int32))
            cv2.fillConvexPoly(img, poly, 30, cv2.LINE_AA, 4)
    return img


def sheet(text, n=12, temp=0.5, seed=0, nib_deg=130.0, xh_mm=12.0, writers_=None, out=None):
    import cv2
    ws = writers_ or writers()[:n]
    tiles = []
    for w in ws:
        img = render(handwrite(text, w, seed, temp, P.PENGPT_TOP_K), xh_mm, nib_deg, px_per_mm=4.0)
        img = cv2.copyMakeBorder(img, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(img, 'writer=%s' % w, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 90, 1, cv2.LINE_AA)
        tiles.append(img)
    tw, th = max(t.shape[1] for t in tiles), max(t.shape[0] for t in tiles)
    cols = 3
    rows = -(-len(tiles) // cols)
    big = np.full((rows * (th + 8), cols * (tw + 8)), 255, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        big[r * (th + 8):r * (th + 8) + t.shape[0], c * (tw + 8):c * (tw + 8) + t.shape[1]] = t
    out = out or P.data_path('pengpt', 'sheet_%s.png' % re.sub(r'\W+', '_', text)[:30])
    cv2.imwrite(out, big)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m send_script.pengpt', description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('writers', help='list the writer ids')
    s = sub.add_parser('sheet', help='one sample per writer, rendered with our chisel -> PNG')
    s.add_argument('text')
    s.add_argument('--n', type=int, default=12, help='first N writers')
    s.add_argument('--writers', help='comma-separated ids instead')
    s.add_argument('--temp', type=float, default=0.5)
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--nib', type=float, default=130.0, help='nib axis on the paper (deg), as --fixed-nib')
    s.add_argument('--xh', type=float, default=12.0, help='x-height (mm)')
    s.add_argument('--out')
    a = ap.parse_args(argv)
    if a.cmd == 'writers':
        print('\n'.join(writers()))
        return
    print(sheet(a.text, a.n, a.temp, a.seed, a.nib, a.xh, a.writers.split(',') if a.writers else None, a.out))


if __name__ == '__main__':
    main()
