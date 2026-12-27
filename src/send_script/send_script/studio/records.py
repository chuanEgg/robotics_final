"""The record of every drawing made with the window, and the table of all results. No cv2 here (see __init__).

data/measurements/<time>_<what>/
    record.json     what was drawn and when, and the folder of its run
    plan.json       the plan as it was drawn (strokes, box, ...)
    *.png           the plan's pictures: ink, and letters / target if there are any
    run_plan.json, tip_track.npy   copies from the run's folder (that one may be cleaned away)
    photo_<time>/   one folder per measurement: report.json, match.png, strokes.png, paper.png
data/measurements/results.csv      one line per measurement (written again after every change)
"""
import csv
import glob
import json
import os
import re
import shutil
import time

from .. import params as P

# every number of a report: key, name, unit, digits, group, what it means. The table, the CSV file and the
# README use this list.
VALUES = [
    ('similarity', 'Similarity to the letters', '%', 0, 'Similarity',
     'Shared area of the ink and the letters, divided by the area of both together (IoU). The letters are first adjusted to the line widths the pen can draw.'),
    ('centreline', 'Centreline within 1 mm', '%', 0, 'Similarity',
     'F1 score for matching stroke centres within 1 mm in both directions. Less sensitive to ink thickness than area overlap.'),
    ('stroke_similarity', 'Stroke similarity', '%', 0, 'Similarity',
     'The same comparison made for every planned stroke by itself, then averaged.'),
    ('similarity_original', 'Similarity to the original', '%', 0, 'Similarity',
     'Compared with the letters as they were chosen, before adjusting their line widths.'),
    ('execution', 'Paper compared with the plan', '%', 0, 'Similarity',
     'The ink on paper against the predicted ink: how well the robot carried out the plan.'),
    ('planning', 'Plan compared with the letters', '%', 0, 'Similarity',
     'The predicted ink against the letters: the best the robot could have reached with this plan.'),
    ('outline', 'Outline within 0.5 mm', '%', 0, 'Similarity',
     'How much of the outlines of ink and letters lies within 0.5 mm of the other (F1 score).'),
    ('coverage', 'Letters covered with ink', '%', 0, 'Similarity', 'Share of the letters that has ink.'),
    ('spill', 'Ink outside the letters', '%', 0, 'Similarity', 'Share of the ink that is not on the letters.'),
    ('time_draw', 'Drawing time', 's', 0, 'Time', 'From the first approach to the last stroke.'),
    ('time_estimate', 'Time expected by the plan', 's', 0, 'Time', ''),
    ('time_pen_down', 'Pen on the paper', 's', 0, 'Time', 'Measured from the arm position.'),
    ('time_pen_up', 'Pen in the air', 's', 0, 'Time', 'Moving and turning between strokes.'),
    ('time_per_letter', 'Time per letter', 's', 1, 'Time', ''),
    ('time_plan', 'Planning time', 's', 1, 'Time', 'Can be short when the same letters were planned before.'),
    ('project_speed', 'Robot speed setting', '%', 0, 'Time', ''),
    ('strokes', 'Strokes planned', '', 0, 'Strokes', ''),
    ('strokes_drawn', 'Strokes drawn', '', 0, 'Strokes', 'Times the pen went down, from the arm position.'),
    ('strokes_visible', 'Strokes visible on paper', '', 0, 'Strokes', 'Strokes with ink along at least 60% of their line (within 1 mm).'),
    ('strokes_per_letter', 'Strokes per letter', '', 1, 'Strokes', ''),
    ('line_length', 'Length drawn', 'mm', 0, 'Strokes', 'Total length of the planned strokes.'),
    ('pen_speed', 'Pen speed on paper', 'mm/s', 1, 'Strokes', 'Average while the pen is down.'),
    ('turning', 'Pen turning while drawing', '°', 0, 'Strokes', ''),
    ('width_error', 'Line width error', 'mm', 2, 'Lines', 'Average difference from the planned line width.'),
    ('width_bias', 'Lines too wide (+) or thin (−)', 'mm', 2, 'Lines', ''),
    ('contrast_plan', 'Thick / thin, planned', '×', 1, 'Lines', 'Width of the thickest fifth of the lines divided by the thinnest fifth.'),
    ('contrast_paper', 'Thick / thin, on paper', '×', 1, 'Lines', 'The same on the paper. Calligraphy needs a high number.'),
    ('line_error', 'Line position error', 'mm', 2, 'Lines', 'Average distance between the middle of planned lines and of drawn lines, after lining up the whole drawing.'),
    ('ink_ratio', 'Amount of ink', '%', 0, 'Ink', '100% is as much inked area as planned.'),
    ('darkness', 'Ink darkness', '%', 0, 'Ink', '100% would be black on white.'),
    ('fading', 'Darkness, last strokes / first', '%', 0, 'Ink', 'Below 100% the pen was running dry.'),
    ('offset', 'Drawing is off by', 'mm', 1, 'Placement', 'Distance from the planned place on the sheet.'),
    ('rotation', 'Drawing is turned by', '°', 2, 'Placement', ''),
    ('size_error', 'Size error', '%', 1, 'Placement', 'Plus is too large. The camera is only right to about 1%.'),
    ('arm_error', 'Arm path error', 'mm', 2, 'Placement', 'How far the arm was from its planned path (95% of the time within this). It cannot see the pen bending.'),
    ('alignment', 'Photo alignment quality', '', 2, 'Placement', '1 is perfect. Below 0.6 the measurement is doubtful.'),
    ('pen_height', 'Pen height setting', 'mm', 1, 'Placement', ''),
]
PERCENT = {k for k, _, unit, _, _, _ in VALUES if unit == '%' and k not in ('project_speed', 'size_error')}   # stored 0..1


def folder():
    return P.data_path('measurements')


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_json(path, d):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, path)


def show(key, value):
    """A value as text with its unit."""
    _, _, unit, digits, _, _ = next(v for v in VALUES if v[0] == key)
    if value is None:
        return '–'
    if key in PERCENT:
        value = 100.0 * value
    if unit == 's' and value >= 60:
        s = int(round(value))
        return '%d min %02d s' % (s // 60, s % 60)
    sign = '+' if key in ('width_bias', 'size_error', 'pen_height') and value > 0 else ''
    text = '%s%.*f' % (sign, digits, value)
    return text + (unit if unit in ('%', '°', '×') else ' ' + unit if unit else '')


def create(plan, plan_dir, info, when=None):
    """Keep the plan that is about to be drawn -> its record folder."""
    when = when or time.time()
    what = re.sub(r'[^A-Za-z0-9]+', '_', info['what']).strip('_')[:24] or 'drawing'
    path = os.path.join(folder(), time.strftime('%Y%m%d_%H%M%S', time.localtime(when)) + '_' + what)
    os.makedirs(path)
    keep = {k: v for k, v in plan.items() if k != 'pictures'}
    keep['pictures'] = {}
    for k in ('ink', 'letters', 'target'):
        src = plan['pictures'].get(k)
        if src and os.path.isfile(src):
            shutil.copy(src, os.path.join(path, k + '.png'))
            keep['pictures'][k] = k + '.png'
    save_json(os.path.join(path, 'plan.json'), keep)
    save_json(os.path.join(path, 'record.json'), dict(info, started=when, ended=None, ok=None, run=None))
    return path


def find_run(since):
    """The folder of the first drawing that began after `since` -> path or None."""
    best = None
    for d in glob.glob(P.data_path('drawings', '*')):
        if not re.search(r'^\d{8}_\d{6}_(turn|copy)_', os.path.basename(d)):
            continue
        t = time.mktime(time.strptime(os.path.basename(d)[:15], '%Y%m%d_%H%M%S'))
        if t >= since - 1.5 and os.path.isfile(os.path.join(d, 'plan.json')) and (best is None or t < best[0]):
            best = (t, d)
    return best and best[1]


def finish(path, ok, ended=None):
    """The drawing of this record has ended."""
    r = load_json(os.path.join(path, 'record.json'))
    run = find_run(r['started'])
    r.update(ok=bool(ok), ended=ended or time.time(), run=run)
    if run:
        for a, b in (('plan.json', 'run_plan.json'), ('tip_track.npy', 'tip_track.npy'), ('log.json', 'run_log.json')):
            if os.path.isfile(os.path.join(run, a)):
                shutil.copy(os.path.join(run, a), os.path.join(path, b))
    save_json(os.path.join(path, 'record.json'), r)


def records():
    """Every drawing, newest first: [{path, record, reports: [(folder, report)] newest last}]."""
    out = []
    for path in sorted(glob.glob(os.path.join(folder(), '*', '')), reverse=True):
        path = path.rstrip('/')
        r = load_json(os.path.join(path, 'record.json'))
        if r is None:
            continue
        reps = []
        for d in sorted(glob.glob(os.path.join(path, 'photo_*', ''))):
            rep = load_json(os.path.join(d, 'report.json'))
            if rep and rep.get('ok'):
                reps.append((d.rstrip('/'), rep))
        out.append({'path': path, 'record': r, 'reports': reps})
    return out


def can_measure(rec):
    """The drawing is finished, and what is needed to measure it is there."""
    return bool(rec and rec['record'].get('ok') and os.path.isfile(os.path.join(rec['path'], 'run_plan.json')))


def write_csv():
    """data/measurements/results.csv -> its path."""
    path = os.path.join(folder(), 'results.csv')
    os.makedirs(folder(), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8-sig') as f:        # -sig: so that Excel reads the signs right
        w = csv.writer(f)
        w.writerow(['drawn', 'measured', 'what', 'method', 'size_mm', 'letters']
                   + [k + ('_percent' if unit == '%' else '_mm' if unit == 'mm' else '_s' if unit == 's' else '_mm_per_s'
                           if unit == 'mm/s' else '_deg' if unit == '°' else '') for k, _, unit, _, _, _ in VALUES]
                   + ['warnings', 'folder'])
        for rec in reversed(records()):
            r = rec['record']
            for d, rep in rec['reports']:
                vals = []
                for k, *_ in VALUES:
                    v = rep['values'].get(k)
                    vals.append('' if v is None else round(100.0 * v if k in PERCENT else v, 3))
                w.writerow([time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r['started'])), rep.get('time', ''),
                            r['what'], r['method'], r.get('size') or '', r.get('letters') or ''] + vals
                           + [' / '.join(rep.get('warnings', [])), os.path.relpath(d, folder())])
    os.replace(tmp, path)
    return path
