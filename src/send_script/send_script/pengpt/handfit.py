#!/usr/bin/env python3
"""A picture of a few handwritten words -> a PenGPT style vector (that hand).

Runs in the PenGPT venv (torch; see ../../README.md "PenGPT"), NOT in the ROS
process: `draw mimic` calls it as a subprocess. Adapted from PenGPT's
inference/hand.py (https://github.com/greydanus/pengpt, Apache-2.0; the repo
checkout is passed with --repo and its functions are used as they are), with
one change: hand.py has Claude read the words (needs an API key); here
InkSight's own reading ("Recognize and derender.") labels each word, snapped
to the nearest of the words the operator says were written (--written).

    handfit.py SAMPLE.png --repo R --inksight DIR --model hand.npz --out PREFIX
               [--written "the words on the sheet"] [--text "preview text"]
-> PREFIX.npy (style vector + sampling temperature, as hand.py's me.npy),
   PREFIX.json (words used, x-height in sample pixels), PREFIX.png (figure).
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np


def label_words(T, found, written):
    """crop index -> word, from InkSight's plain reads (snapped to --written)."""
    vocab = [w for w in re.findall(r'\S+', written or '')]
    labels = {}
    for i, cands in enumerate(found):
        reads = [r.strip() for _, _, _, r in cands if r and r.strip() and ' ' not in r.strip()]
        if not reads:
            continue
        if vocab:
            d, w = min((T.levenshtein(T.plain(r), T.plain(w)), w) for r in reads for w in vocab)
            if d <= max(1, len(w) // 3):
                labels[i] = w
        else:
            r = reads[0]
            if 2 <= len(r) <= 12 and r.isascii() and any(c.islower() for c in r):
                labels[i] = r
    return labels


def trace_words(T, tracer, crops, h, written, n=8, enough=5):
    """As hand.trace_words, with label_words instead of the Claude transcriber."""
    preps = []
    for crop in crops:
        img, scale = T.shrink(crop.convert('RGB'))
        preps.append({'row': {'text': 'x' * max(1, round(crop.width / h))}, 'scale': scale, 'variants': T.variants(img)})
    found = T.trace_round(tracer, preps, [('mono', T.PLAIN), ('raw', T.PLAIN)], 64)
    labels = label_words(T, found, written)
    good = sorted(labels)
    for i in good:
        preps[i]['row']['text'] = labels[i]
    judge = lambda i, cands, best=None: T.pick((preps[i]['variants']['clean'], labels[i], cands, best))
    best = {i: judge(i, found[i]) for i in good}
    again = [i for i in good if not best[i].get('key', (False,))[0]]
    if len(good) - len(again) < enough and again:
        for i, cands in zip(again, T.trace_round(tracer, [preps[i] for i in again], [('clean', T.TEXT), ('mono', T.TEXT)], 64)):
            best[i] = judge(i, cands, best[i])
    passed = sorted((i for i in good if best[i].get('key', (False,))[0]), key=lambda i: -best[i]['key'][1])[:n]
    words = [{'text': labels[i], 'strokes': [np.asarray(s, float) / preps[i]['scale'] for s in best[i]['strokes']],
              'image': crops[i]} for i in passed]
    rows = T.standardize([{**w, 'frame': 'me', 'writer': 'me', 'style': 'me', 'source': 'photo', 'license': '',
                           'baseline': None} for w in words]) if words else []
    xh_px = []
    for w, r in zip(words, rows):
        w['points'] = np.concatenate([np.r_[np.c_[s, np.ones(len(s))], [[*s[-1], 0]]] for s in map(np.asarray, r['strokes'])])
        a, b = np.ptp(np.concatenate(w['strokes'])[:, 0]), np.ptp(np.concatenate([np.asarray(s) for s in r['strokes']])[:, 0])
        if a > 0 and b > 0:
            xh_px.append(T.X_HEIGHT * a / b)          # standardize scaled the word by X_HEIGHT / x-height
    return words, labels, (float(np.median(xh_px)) if xh_px else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('sample')
    ap.add_argument('--repo', required=True, help='PenGPT checkout (its inference/ is imported)')
    ap.add_argument('--inksight', required=True, help='folder with InkSight weights.npz + spm.model')
    ap.add_argument('--model', required=True, help='hand.npz')
    ap.add_argument('--out', required=True, help='output prefix')
    ap.add_argument('--written', default='', help='the words that were written (helps reading); empty: trust InkSight')
    ap.add_argument('--text', default='written by a robot in your hand', help='text for the preview figure')
    ap.add_argument('--temperature', type=float, help='default: matched to the sample (as hand.py)')
    ap.add_argument('--min-words', type=int, default=2)
    a = ap.parse_args()
    sys.path[:0] = [os.path.join(a.repo, 'inference'), a.repo]
    import hand as H
    import pen as mini
    import tracing as T
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

    t0 = time.time()
    photo, plain = H.load_photo(a.sample)
    from PIL import Image
    with Image.open(a.sample) as im:
        shrink = photo.width / im.width           # load_photo may have scaled the sample down
    crops, h = H.find_words(photo)
    print('%d word boxes (letter height ~%.0f px)' % (len(crops), h), flush=True)
    if len(crops) < a.min_words:
        raise SystemExit('found %d words in the sample, need at least %d: write a few words, dark and large enough'
                         % (len(crops), a.min_words))
    tracer = T.InkSight(a.inksight)
    words, labels, xh_px = trace_words(T, tracer, crops, h, a.written)
    print('read: %s; traced cleanly: %s (%.0f s)' % (' '.join(labels.values()) or '-', ' '.join(w['text'] for w in words),
                                                    time.time() - t0), flush=True)
    if len(words) < a.min_words:
        raise SystemExit('only %d word(s) traced cleanly (need %d): larger / darker writing, or pass --written'
                         % (len(words), a.min_words))
    pen, texts = mini.Pen(a.model), [w['text'] for w in words]
    style, temperature = H.fit_style(pen, texts, [w['points'] for w in words])
    temperature = temperature if a.temperature is None else a.temperature
    np.save(a.out + '.npy', np.r_[style, temperature])
    # how big the model writes this hand: the same words, model units vs sample px (a hand's letters can
    # come out much smaller than the nominal x-height: 2026-12-08 'claude good bot' at ~0.6 of it)
    # (letter heights, not word widths: the model may space letters wider), by PenGPT's own x-height
    # estimator run on both
    same = pen.write(' '.join(texts), style, temperature, 5, 0)
    xh_h, how_h = T.group_xheight([{'text': w['text'], 'strokes': w['strokes']} for w in words])
    xh_m, how_m = T.group_xheight([{'text': t, 'strokes': [p[i:j, :2] for i, j in mini.strokes(p)]}
                                   for p, t in zip(same, texts) if len(p)])
    px_per_unit = float(xh_h / xh_m) / shrink if (xh_h and xh_m) else None
    print('letter size: photo %s px, model %s units (%s/%s)' % (xh_h, xh_m, how_h, how_m), flush=True)
    with open(a.out + '.json', 'w') as f:
        json.dump({'words': texts, 'read': list(labels.values()), 'temperature': float(temperature),
                   'xheight_px': None if xh_px is None else xh_px / shrink, 'px_per_pen_unit': px_per_unit,
                   'pen_x_height': float(T.X_HEIGHT), 'sample': os.path.abspath(a.sample),
                   'time': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=1)
    print('style fitted, temperature %.2f (%.0f s)' % (temperature, time.time() - t0), flush=True)
    try:
        written = pen.write(a.text, style, temperature, 5, 0)
        H.figure(words, same, written, plain).save(a.out + '.png')
    except Exception as exc:                       # the figure is only for looking at
        print('(no figure: %s)' % exc)
    print('-> %s.npy' % a.out)


if __name__ == '__main__':
    main()
