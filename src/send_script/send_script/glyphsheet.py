"""Letters from a picture of an alphabet (e.g. a sheet of Old English capitals)
-> one image per letter -> word pictures for image layout items.

  python3 -m send_script.glyphsheet split data/images/old_english_caps.png ABCDEF GHIJKLMNOP QRSTUVWXYZ
        [--crop-bottom 735]   -> data/images/glyphs/old_english_caps/{A..Z}.png + glyphs.json
  python3 -m send_script.glyphsheet word old_english_caps ROBOT   -> data/images/old_english_caps_ROBOT.png

split: the ink (Otsu) is cut into rows (one string of letters per row, in reading
order); within a row a piece belongs to the letter (biggest pieces first) under
which at least 30% of its width lies (inline cuts split letters into several
pieces); if there are still more letters than named, the closest neighbours are
joined (a letter drawn as separate strokes). Every letter is scaled to the same cap
height (rows of different size) and keeps its place relative to the row's
baseline (the row's most common letter bottom), so descenders stay descenders.
"""
import argparse
import json
import os
import sys

import numpy as np

from . import params as P

CAP_PX = 300                       # letters are stored at this cap height


def _rows(ink, n_rows):
    """Split the ink into n_rows bands at the emptiest horizontal lines."""
    prof = ink.sum(axis=1).astype(float)
    ys = np.nonzero(prof)[0]
    y0, y1 = ys.min(), ys.max() + 1
    cuts = [y0]
    for k in range(1, n_rows):
        target = y0 + (y1 - y0) * k / n_rows
        lo, hi = int(target - (y1 - y0) / (2 * n_rows)), int(target + (y1 - y0) / (2 * n_rows))
        seg = prof[lo:hi]
        cuts.append(lo + int(np.argmin(seg)))
    cuts.append(y1)
    return list(zip(cuts[:-1], cuts[1:]))


def split(path, rows, out_dir=None, crop_bottom=None, min_area=60):
    import cv2
    img = cv2.imread(path)
    if img is None:
        raise ValueError('cannot read %s' % path)
    if crop_bottom:
        img = img[:crop_bottom]
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr, _ = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (grey <= thr).astype(np.uint8)            # as THRESH_BINARY: above thr is paper
    name = os.path.splitext(os.path.basename(path))[0]
    out_dir = out_dir or P.data_path('images', 'glyphs', name)
    os.makedirs(out_dir, exist_ok=True)
    meta = {'source': path, 'cap_px': CAP_PX, 'letters': {}}
    for (ya, yb), letters in zip(_rows(ink, len(rows)), rows):
        band = ink[ya:yb]
        n, lab, st, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
        comps = sorted([i for i in range(1, n) if st[i, 4] >= min_area], key=lambda i: -st[i, 4])
        groups = []                                  # pieces mostly under one letter = that letter (a tail
        for i in comps:                              # reaching under the next letter does not join them)
            x0, x1 = st[i, 0], st[i, 0] + st[i, 2]
            share = [(min(x1, g['x1']) - max(x0, g['x0'])) / max(1, x1 - x0) for g in groups]
            k = int(np.argmax(share)) if groups else -1
            if k >= 0 and share[k] >= 0.3:
                groups[k]['ids'].append(i)
                groups[k]['x0'], groups[k]['x1'] = min(groups[k]['x0'], x0), max(groups[k]['x1'], x1)
            else:
                groups.append({'ids': [i], 'x0': x0, 'x1': x1})
        groups.sort(key=lambda g: g['x0'])
        while len(groups) > len(letters):            # a letter of separate strokes (e.g. a U of two): join the
            k = min(range(len(groups) - 1), key=lambda j: groups[j + 1]['x0'] - groups[j]['x1'])   # closest pair
            groups[k]['ids'] += groups[k + 1]['ids']
            groups[k]['x1'] = max(groups[k]['x1'], groups.pop(k + 1)['x1'])
        if len(groups) != len(letters):
            raise ValueError('row %r: found %d letters in the picture' % (letters, len(groups)))
        masks = [np.isin(lab, g['ids']) for g in groups]
        bottoms = [np.nonzero(m.any(axis=1))[0].max() for m in masks]
        tops = [np.nonzero(m.any(axis=1))[0].min() for m in masks]
        base = int(np.median(bottoms))               # the row's baseline
        cap = max(1, base - int(np.median(tops)))    # its cap height
        s = CAP_PX / cap
        for ch, m in zip(letters, masks):
            ys, xs = np.nonzero(m)
            crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            fn = '%s.png' % ch
            cv2.imwrite(os.path.join(out_dir, fn), 255 - crop)
            meta['letters'][ch] = {'file': fn, 'top': float((ys.min() - base) * s), 'w': crop.shape[1]}
    with open(os.path.join(out_dir, 'glyphs.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    return out_dir, meta


def word(sheet, text, out=None, spacing=0.12):
    """Compose text from a split sheet -> image path (data/images/<sheet>_<text>.png).
    spacing: gap between letters, in cap heights; a space = 0.5 cap."""
    import cv2
    d = P.data_path('images', 'glyphs', sheet)
    with open(os.path.join(d, 'glyphs.json')) as f:
        meta = json.load(f)
    cap = meta['cap_px']
    parts, x = [], 0
    for ch in text:
        if ch == ' ':
            x += int(0.5 * cap)
            continue
        g = meta['letters'].get(ch) or meta['letters'].get(ch.upper())
        if g is None:
            raise ValueError('no letter %r in %s' % (ch, sheet))
        im = cv2.imread(os.path.join(d, g['file']), cv2.IMREAD_GRAYSCALE)
        parts.append((x, int(round(g['top'])), im))
        x += im.shape[1] + int(spacing * cap)
    top = min(t for _, t, _ in parts)
    bot = max(t + im.shape[0] for _, t, im in parts)
    pad = 20
    canvas = np.full((bot - top + 2 * pad, x + 2 * pad), 255, np.uint8)
    for x0, t, im in parts:
        y0 = t - top + pad
        canvas[y0:y0 + im.shape[0], x0 + pad:x0 + pad + im.shape[1]] = np.minimum(
            canvas[y0:y0 + im.shape[0], x0 + pad:x0 + pad + im.shape[1]], im)
    out = out or P.data_path('images', '%s_%s.png' % (sheet, text.replace(' ', '_')))
    cv2.imwrite(out, canvas)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('split')
    a.add_argument('image')
    a.add_argument('rows', nargs='+')
    a.add_argument('--crop-bottom', type=int)
    b = sub.add_parser('word')
    b.add_argument('sheet')
    b.add_argument('text')
    b.add_argument('--spacing', type=float, default=0.12)
    o = ap.parse_args(argv)
    if o.cmd == 'split':
        d, meta = split(o.image, o.rows, crop_bottom=o.crop_bottom)
        print('%d letters -> %s' % (len(meta['letters']), d))
    else:
        print(word(o.sheet, o.text, spacing=o.spacing))


if __name__ == '__main__':
    sys.exit(main())
