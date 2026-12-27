#!/usr/bin/env python3
"""Final project baseline: draw with the pen perpendicular to the paper and a
fixed nib orientation (plain centre-line tracing).

    ros2 run send_script draw MODE [SOURCE] [options]

SOURCE is an .svg file, `text:some words` (single-stroke lowercase font,
use --size for the width), `layout:NAME` (text laid out on the sheet with
`ros2 run send_script draw_ui`, data/layouts/NAME.json: any font, already
placed; its pen setting is used unless --fixed-nib / --broad is given, and a
--fixed-nib angle is relative to the letters, turning with each text item),
`pengpt[writer=ID,seed=N,temp=T]:some words` (PenGPT handwriting,
send_script/pengpt; written in its stroke order; best with --fixed-nib),
or a built-in pattern: square, circle, star, angles, cross, spiral (patterns
are drawn at their real size in mm).

MODE
  preview SRC  plan only (no robot): writes preview.png / plan.json / commands.txt
  run SRC      draw it (asks once before the pen goes down; --step asks per stroke)
  outline [SRC] hover --dz mm above the paper along the paper rectangle (or the
               drawing's bounding box): checks the calibration without ink
  jog          INTERACTIVE (run it in your own terminal): step the pen down onto
               the paper and record touch points o, x, y (+ more for the plane)
  paper        fit data/paper.json from the recorded touch points
  autocal      automatic calibration: photo -> find the A4 (paper.json); draw ink
               ladders; photo again; read them from the before/after difference;
               fit the surface plane (surface.json). --no-ladders: only the paper;
               --no-paper: keep paper.json; offline: --before --after --ladder-json
  photo        move to PEN_PHOTO_POSE, take a photo with PEN_VISION_JOB, report
               whether the sheet is fully in view and how much of it is blown out
  lift         move straight up PEN_SAFE_DZ from wherever the arm is
  open, close  open / close the gripper (hold the pen holder before opening)
  where        current TCP pose, and where it is relative to the paper
  touch        the pen tip is JUST touching the paper where the arm is now (moved
               there by hand / jog): record that point (no motion) and move the stored
               surface through it. 1-2 touches: the surface keeps its shape and only its
               height moves; 3+ spread-out touches: a new plane through them. --reset
               starts a new set (new sheet / pen moved in the holder)
  turn         layout:NAME whose pen has nibfit_turns (the nib turns within strokes): drawn
               with the robot TCP at the pen tip (ChangeTCP), every stroke split into
               Lines >= TURN_LINE_MM, each fast enough for its nib turn (TURN_MAX_SPEED);
               re-orienting between strokes at PEN_UP_DZ in steps <= 60 deg. --hover MM
               (dry test above the paper), --step (one stroke at a time)
  markertest   the marker test sheet (markertest.py: angle fan, speed ladder, gap combs,
               corners, turning arcs, pressure, pause series, reference strokes,
               registration crosses), drawn like turn; plan.json keeps the card for
               markerfit. Needs a free area u 8..239, v 6..194 mm (a fresh sheet). ~10 min
  copy         photograph what someone drew on the sheet and draw a copy beside it (copydraw.py):
               overview photo -> their drawing (ink block 1, or --block N / --sample-box) ->
               close-up -> ink mask -> copied at the same size (--scale F) right of / under /
               above / left of it (or --center U,V). --copy-style line (default: centre lines,
               pen vertical) or chisel (the turning chisel fitted to the ink). Offline:
               --sample-image IMG --sample-px-per-mm K --center U,V. Preview: RUN/copy_preview.png
  leantest     landing + width of the tilted pen vs its rotation C (markertest.lean_card): 12
               cells, each a '+' drawn with the pen vertical (the local reference) and a thick
               stroke + hairline for C and C + 180; C covers 360 deg in 15 deg steps. Area
               u 4..142, v 8..192. Fit: python3 -m send_script.markerfit --lean RUN PHOTO
  mimic        --text "reply": write in the hand of whoever wrote on the sheet (pengpt/mimic.py):
               photo of the sheet with the wrist camera -> the human writing (largest ink
               cluster) -> PenGPT style fit (InkSight traces the words; PenGPT venv, ~1-3 min)
               -> the reply in that hand, at their letter size, under their lines, tilted
               chisel at PENGPT_NIB_DEG. --written "their words" (helps), --block N (which ink
               block is theirs), --hand NAME (reuse), --hand-name, --sample-image IMG (no
               camera), --sample-rotate, --scale MM (robot x-height), --thin (pen
               vertical: thin even lines), --fit-only

Calibration (once per sheet; the pen orientation must stay at PEN_C):
  1. `draw jog`: lower the tip until it JUST touches near the lower-left corner
     of the drawing area -> `rec o`; lower-right -> `rec x`; upper-left -> `rec y`;
     optionally the other corner / middle -> `rec p1`, `rec p2` (better plane).
  2. `draw paper` -> data/paper.json (prints tilt and flatness).
  3. `draw outline --dz 3`, then `draw run cross`, then real drawings.

Options
  --dry-run          print / plan instead of moving (no ROS); with run: full plan
  --yes              no confirmation prompts
  --step             confirm every stroke
  --size MM          largest side of the drawing (default: fit SVG to the paper,
                     patterns at real size)
  --scale K          mm per SVG unit (e.g. 1 for an SVG drawn in mm)
  --center U,V       drawing centre on the paper (mm; default paper centre)
  --rotate DEG       rotate the drawing on the paper
  --keep-order       draw strokes in file order (default: nearest-neighbour order)
  --max-strokes N    only the first N strokes (tests)
  --speed MM_S       pen-down speed (default PEN_DRAW_SPEED)
  --press MM         depth below the touched surface (default PEN_PRESS_MM)
  --c DEG            fixed nib orientation C (default PEN_C; paper touches must
                     be recorded at the same C)
  --dz MM            (outline) height above the paper
  --verbose          (dry-run) print every Line command

Every preview / run is saved in data/drawings/<time>_<mode>_<name>/.
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

from . import drawing as D
from . import copydraw
from . import task, curves, brush
from . import params as P
from .robot import DryRobot, ImageTimeout, RobotError, TMRobot, angle_err, fmt_pose, line_script, circle_script

POINTS_FILE = 'paper_points.json'
PAPER_FILE = 'paper.json'


def _parse_uv(text):
    v = [float(a) for a in text.split(',')]
    if len(v) != 2:
        raise argparse.ArgumentTypeError('expected U,V')
    return v


def _trim_return(uv, nibs):
    """Skip a sub-mm final retrace already covered by the same nib orientation."""
    if len(uv) >= 3 and np.ptp(nibs[-3:]) < 1e-6:
        prev, tail = np.diff(uv[-3:], axis=0)
        length = np.linalg.norm(prev)
        if length > 0 and np.linalg.norm(tail) < 1.0:
            along = -float(prev @ tail) / length
            if 0 < along <= length and np.linalg.norm(tail + prev * (along / length)) <= 0.2:
                return uv[:-1], nibs[:-1]
    return uv, nibs


def follow_surface(paper, uv, nibs):
    """Sample a long line when a chord would miss a local height change."""
    if len(uv) < 2 or not len(paper.surface_pts):
        return uv, nibs
    path = [uv[0]]
    angles = [nibs[0]]

    def add(a, b, ca, cb):
        if np.linalg.norm(b - a) > 8:
            xy = paper.to_base(np.linspace(a, b, 5))
            z = paper.surface_z(*xy.T)
            if np.max(np.abs(z - np.linspace(z[0], z[-1], 5))) > 0.04:
                mid, cm = (a + b) / 2, (ca + cb) / 2
                add(a, mid, ca, cm)
                add(mid, b, cm, cb)
                return
        path.append(b)
        angles.append(cb)
    for a, b, ca, cb in zip(uv, uv[1:], nibs, nibs[1:]):
        add(a, b, ca, cb)
    return np.asarray(path), np.asarray(angles)


def validate_surface_grid(pts, paper):
    """Reject a one-sided survey before extrapolating across the sheet."""
    uv = np.asarray([paper.to_paper(np.asarray(p[:2])) for p in pts]) / [paper.width, paper.height]
    quadrants = {tuple(p > 0.5) for p in uv if np.all(np.abs(p - 0.5) > 0.1)}
    if len(uv) < 6 or len(quadrants) < 4:
        raise RobotError('Need six readable ladders covering all four quadrants. Previous surface kept.')


class Drawer:
    def __init__(self, robot, opts):
        self.robot = robot
        self.opts = opts
        self.log = getattr(robot, 'log', print)
        self.events = []
        self.run_dir = None
        self.c = P.PEN_C if opts.c is None else opts.c
        self.started = False        # a motion has been commanded (stop on abort)

    # -- helpers ---------------------------------------------------------------
    def note(self, text, **data):
        self.log(text)
        self.events.append(dict(t=time.strftime('%H:%M:%S'), msg=text, **data))

    def ask(self, prompt):
        if self.opts.yes:
            return
        try:
            input(prompt + ' [Enter = continue, Ctrl-C = abort] ')
        except EOFError:
            raise RobotError('confirmation needed but no terminal (%s); use --yes' % prompt)
        self.robot.wait(0.2)              # catch up on feedback missed while waiting

    def paper(self, required=True):
        p = D.Paper.load()
        if p is None:
            if required:
                raise RobotError('no data/%s: calibrate first (`draw jog`, then `draw paper`)' % PAPER_FILE)
            self.note('no data/%s yet: preview on a placeholder %.0f x %.0f mm sheet'
                      % ((PAPER_FILE,) + P.PEN_DEFAULT_PAPER_MM))
            return D.Paper.default()
        c_cal = p.d.get('c_deg', P.PEN_C)
        if not p.fake and angle_err(c_cal, self.c) > P.PEN_C_TOL_DEG:
            raise RobotError('paper was touched at C=%.1f but drawing at C=%.1f: the pen-tip '
                             'offset would shift the drawing; re-record or use --c %.1f'
                             % (c_cal, self.c, c_cal))
        return p

    def make_dir(self, name):
        safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', name)
        self.run_dir = P.data_path('drawings', '%s_%s_%s' % (time.strftime('%Y%m%d_%H%M%S'),
                                                             self.opts.mode, safe))
        os.makedirs(self.run_dir, exist_ok=True)
        return self.run_dir

    def save_log(self):
        if self.run_dir:
            with open(os.path.join(self.run_dir, 'log.json'), 'w') as f:
                json.dump(self.events, f, indent=1)

    def plan_source(self, paper):
        o = self.opts
        if not o.src:
            raise RobotError('%s needs a SOURCE (.svg or one of: %s)' % (o.mode, ', '.join(D.PATTERNS)))
        pen = D.layout_pen(o.src)
        oriented = bool(pen.get('faithful')) and o.fixed_nib is None and not o.broad and not o.simple_art
        if oriented:
            self.note('layout with nib-faithful text: the pen orientation is chosen piece by piece')
        elif pen.get('mode') == 'nib' and o.fixed_nib is None and not o.broad:
            o.fixed_nib = float(pen.get('nib_deg', 130.0))
            o.thin_vertical = o.thin_vertical or bool(pen.get('thin_vertical', False))
            self.note('layout pen: calligraphy nib at %.0f deg to the letters%s'
                      % (o.fixed_nib, ', thin parts with the pen vertical' if o.thin_vertical else ''))
        strokes, info = ([], {}) if o.simple_art else D.prepare(o.src, paper, size=o.size, scale=o.scale, center=o.center,
                                  rotate_deg=o.rotate, keep_order=o.keep_order,
                                  max_strokes=o.max_strokes, simplify=not (o.broad or o.fixed_nib is not None))
        speed = o.speed or P.PEN_DRAW_SPEED
        # autocal measured how well the surface is known; press that much more (spring holder)
        PEN_PRESS, BROAD_PRESS = P.PEN_PRESS_MM + paper.press_extra, P.BROAD_PRESS_MM + paper.press_extra
        press = (BROAD_PRESS if (o.broad or o.fixed_nib is not None) else PEN_PRESS) \
            if o.press is None else o.press
        if o.simple_art:
            thin_px, heavy_px, (wpx, hpx) = D.simple_outlines(o.src)
            k = (o.size or 175.0) / hpx
            ctr = np.array(o.center if o.center else (paper.width / 2, paper.height / 2))
            to_uv = lambda s: (np.c_[s[:, 0] - wpx / 2, hpx / 2 - s[:, 1]] * k) + ctr
            thin_uv = [to_uv(s) for s in thin_px]
            heavy_uv = [to_uv(s) for s in heavy_px]
            allp = np.vstack(thin_uv + heavy_uv)
            if (allp.min(0) < 0).any() or allp[:, 0].max() > paper.width or allp[:, 1].max() > paper.height:
                raise RobotError('picture does not fit the paper; use --size / --center')
            thin_uv = D.order_strokes(thin_uv)
            heavy_uv = D.order_strokes(heavy_uv, start=thin_uv[-1][-1] if thin_uv else (0.0, 0.0))
            dz = self._nib_dz(P.BROAD_TILT, P.BROAD_LEAN)
            nib = o.fixed_nib if o.fixed_nib is not None else 90.0
            plan = (D.build_fixed_nib_plan(thin_uv, paper, 0.0, P.BROAD_LEAN, 0.0, nib, press=PEN_PRESS,
                                           draw_speed=speed)
                    + D.build_fixed_nib_plan(heavy_uv, paper, P.BROAD_TILT, P.BROAD_LEAN, dz, nib,
                                             press=BROAD_PRESS, draw_speed=speed))
            for j, st_ in enumerate(plan):
                st_['i'] = j
            info = {'kind': 'simple-art', 'name': os.path.splitext(os.path.basename(o.src))[0],
                    'scale_mm_per_unit': k, 'n_strokes': len(plan)}
            strokes = [st_['uv'] for st_ in plan]
            self.note('simple art: %d thin outlines (pen vertical) then %d heavy outlines (pen tilted %.0f deg, '
                      'nib along paper %.0f deg)' % (len(thin_uv), len(heavy_uv), P.BROAD_TILT, nib))
        elif oriented:
            dz_t = self._nib_dz(P.BROAD_TILT, P.BROAD_LEAN)
            if dz_t is None:
                raise RobotError('no nib calibration for tilt %.0f, lean %+.0f' % (P.BROAD_TILT, P.BROAD_LEAN))
            plan, n_t, n_v = [], 0, 0
            for g in info['groups']:
                if not g['n']:
                    continue
                a_, b_ = g['start'], g['start'] + g['n']
                t_, nib_ = g['orient']['tilt'], g['orient']['nib']
                if t_ > 0 and abs(t_ - P.BROAD_TILT) > 1e-6:
                    raise RobotError('only tilt 0 or %.0f is calibrated (layout asks %.0f)' % (P.BROAD_TILT, t_))
                tilted = t_ > 0
                plan += D.build_fixed_nib_plan(strokes[a_:b_], paper, t_, P.BROAD_LEAN, dz_t if tilted else 0.0,
                                               nib_, press=(P.BROAD_PRESS_MM if tilted else P.PEN_PRESS_MM)
                                               if o.press is None else o.press, draw_speed=speed)
                n_t += g['n'] if tilted else 0
                n_v += 0 if tilted else g['n']
            for j, st_ in enumerate(plan):
                st_['i'] = j
            n_or = len({(round(g['orient']['tilt'], 1), round(g['orient']['nib'], 1)) for g in info['groups']
                        if g['n']})
            self.note('oriented pen: %d pieces tilted %.0f deg, %d vertical, %d orientations (height correction '
                      '%+.2f mm when tilted)' % (n_t, P.BROAD_TILT, n_v, n_or, dz_t))
        elif o.fixed_nib is not None and o.thin_vertical:
            pts = [(0.0, 0.0)] + [(t, self._nib_dz(t, P.BROAD_LEAN)) for t in (10.0, 20.0)]
            if any(v is None for _, v in pts):
                raise RobotError('need nib calibration at 10 and 20 deg, lean %+.0f' % P.BROAD_LEAN)
            dz_of_tilt = lambda t, pts=pts: float(np.interp(t, [a for a, _ in pts], [b for _, b in pts]))
            plan = []
            for a_, b_, nib_ in self._nib_groups(info, len(strokes)):
                plan += D.build_thin_vertical_plan(strokes[a_:b_], paper, nib_, P.BROAD_TILT, P.BROAD_LEAN,
                                                   dz_of_tilt, BROAD_PRESS, PEN_PRESS, draw_speed=speed)
            for j, st_ in enumerate(plan):
                st_['i'] = j
            self.note('thin-vertical: nib along paper %.0f deg (C=%.1f), tilt 0..%.0f deg by line weight, '
                      'height correction 0..%+.2f mm' % (o.fixed_nib, plan[0]['c'] if plan else 0, P.BROAD_TILT,
                                                         pts[-1][1]))
        elif o.fixed_nib is not None and o.thin_strokes_vertical:
            dz = self._nib_dz(P.BROAD_TILT, P.BROAD_LEAN)
            if dz is None:
                raise RobotError('no nib calibration for tilt %.0f, lean %+.0f' % (P.BROAD_TILT, P.BROAD_LEAN))
            plan, kinds = [], []
            thin_set = D.PATTERN_THIN.get(o.src) if o.keep_order else None
            nib_of = {}
            for a_, b_, nib_ in self._nib_groups(info, len(strokes)):
                nib_of.update({k_: nib_ for k_ in range(a_, b_)})
            for si_, s_ in enumerate(strokes):
                nib_ = nib_of.get(si_, o.fixed_nib)
                thick = (si_ not in thin_set) if thin_set is not None else D.stroke_is_thick(s_, paper, nib_)
                if thick:
                    pl_ = D.build_fixed_nib_plan([s_], paper, P.BROAD_TILT, P.BROAD_LEAN, dz, nib_,
                                                 press=BROAD_PRESS if o.press is None else o.press,
                                                 draw_speed=speed)
                else:
                    pl_ = D.build_fixed_nib_plan([s_], paper, 0.0, P.BROAD_LEAN, 0.0, nib_,
                                                 press=PEN_PRESS, draw_speed=speed)
                plan += pl_
                kinds.append('thick' if thick else 'thin')
            for j, st_ in enumerate(plan):
                st_['i'] = j
            self.note('thin strokes vertical: %s (thick = tilted %.0f deg, thin = pen vertical; nib along paper '
                      '%.0f deg)' % (', '.join(kinds), P.BROAD_TILT, o.fixed_nib))
        elif o.fixed_nib is not None:
            dz = self._nib_dz(P.BROAD_TILT, P.BROAD_LEAN)
            if dz is None:
                raise RobotError('no nib calibration for tilt %.0f, lean %+.0f' % (P.BROAD_TILT, P.BROAD_LEAN))
            press = BROAD_PRESS if o.press is None else o.press
            plan = []
            for a_, b_, nib_ in self._nib_groups(info, len(strokes)):
                plan += D.build_fixed_nib_plan(strokes[a_:b_], paper, P.BROAD_TILT, P.BROAD_LEAN, dz, nib_,
                                               press=press, draw_speed=speed)
            for j, st_ in enumerate(plan):
                st_['i'] = j
            self.note('fixed tilted nib: tilt %.0f, lean %+.0f, nib along paper %.0f deg (C=%.1f), height '
                      'correction %+.2f mm, press %.2f mm' % (P.BROAD_TILT, P.BROAD_LEAN, o.fixed_nib,
                                                             plan[0]['c'] if plan else 0, dz, press))
        elif o.broad:
            dz = self._nib_dz(P.BROAD_TILT, P.BROAD_LEAN)
            if dz is None:
                raise RobotError('no nib calibration for tilt %.0f, lean %+.0f' % (P.BROAD_TILT, P.BROAD_LEAN))
            plan = D.build_broad_plan(strokes, paper, P.BROAD_TILT, P.BROAD_LEAN, dz, press=press,
                                      draw_speed=speed)
            self.note('broad strokes: tilt %.0f deg, lean %+.0f from the nib axis, height correction %+.2f mm, '
                      '%d pieces' % (P.BROAD_TILT, P.BROAD_LEAN, dz, len(plan)))
        else:
            plan = D.build_plan(strokes, paper, c=self.c, press=press, draw_speed=speed)
        D.check_plan(plan, paper)
        summ = D.plan_summary(plan, paper)
        self.make_dir(info['name'])
        title = '%s  %d strokes  down %.0f mm  up %.0f mm  ~%.0f s  C=%.1f  %s' % (
            info['name'], summ['strokes'], summ['pen_down_mm'], summ['pen_up_mm'],
            summ['est_time_s'], self.c, '(PLACEHOLDER PAPER)' if paper.fake else '')
        D.render_preview([st['uv'] for st in plan], paper, os.path.join(self.run_dir, 'preview.png'),
                         title=title)
        opts = {k: v for k, v in vars(o).items() if k not in ('dry_run',)}
        opts.update(speed=speed, press=press, c=self.c)
        with open(os.path.join(self.run_dir, 'plan.json'), 'w') as f:
            json.dump(D.plan_json(plan, paper, info, summ, opts), f)
        with open(os.path.join(self.run_dir, 'commands.txt'), 'w') as f:
            for st in plan:
                f.write('# stroke %d  %.1f mm\n' % (st['i'], st['len_mm']))
                for pose, v, b in st['moves']:
                    f.write(line_script(pose, v, P.PEN_ACCEL_MS, b) + '\n')
        self.note('%s: %s scaled %.4g mm/unit -> %s' % (o.mode, o.src, info['scale_mm_per_unit'], title),
                  summary=summ)
        self.note('saved %s/{preview.png, plan.json, commands.txt}' % self.run_dir)
        return plan, summ

    def _nib_groups(self, info, n):
        """[(start, end, nib direction on the paper)]: one per layout item (the
        nib turns with each item's rotation), else the whole drawing at --fixed-nib."""
        if info.get('groups'):
            g = D.group_nibs(info, self.opts.fixed_nib)
            if len({round(v, 1) for _, _, v in g}) > 1:
                self.note('nib per text item (paper deg): %s' % ', '.join('%.0f' % v for _, _, v in g))
            return g
        return [(0, n, self.opts.fixed_nib)]

    # -- motions -----------------------------------------------------------------
    def safe_z(self, paper, x, y):
        return paper.surface_z(x, y) + P.PEN_SAFE_DZ

    def _grip(self):
        """Close the gripper on the pen holder (once per run) before the pen goes
        near the paper."""
        if P.PEN_CLOSE_GRIPPER and not getattr(self, '_gripped', False):
            self.robot.gripper(True)
            self._gripped = True
            self.note('gripper closed')

    def approach(self, paper, x, y):
        """From anywhere to PEN_SAFE_DZ above (x, y) with the pen vertical."""
        self.started = True
        self._grip()
        cur = self.robot.current_pose()
        hi = max(P.TRAVEL_Z, self.safe_z(paper, x, y))
        if cur[2] < hi - 1.0:
            self.robot.move(cur[:2] + [hi] + cur[3:], True, P.SPEED_SLOW)       # straight up first
        self.robot.move(D.pen_pose(x, y, hi, self.c), False, P.SPEED_TRAVEL)
        self.robot.line(D.pen_pose(x, y, self.safe_z(paper, x, y), self.c), P.PEN_UP_SPEED)

    def leave(self, paper):
        cur = self.robot.current_pose()
        if abs(abs(cur[3]) - 180.0) > 0.5 or abs(cur[4]) > 0.5:      # tilted: straighten up high
            from . import toolmodel as T
            tip = T.tip_from_tcp(cur)
            self.robot.line(D.pen_pose(tip[0], tip[1], max(tip[2], paper.surface_z(tip[0], tip[1])
                                                           + P.BROAD_SAFE_DZ), self.c), P.PEN_UP_SPEED)
            cur = self.robot.current_pose()
        self.robot.line(D.pen_pose(cur[0], cur[1], self.safe_z(paper, cur[0], cur[1]), self.c),
                        P.PEN_UP_SPEED)
        if self.robot.current_pose()[2] < P.TRAVEL_Z - 1.0:
            self.robot.line(D.pen_pose(cur[0], cur[1], P.TRAVEL_Z, self.c), P.PEN_UP_SPEED)

    # -- modes ---------------------------------------------------------------------
    def preview(self):
        self.plan_source(self.paper(required=False))

    def run(self):
        paper = self.paper()
        plan, summ = self.plan_source(paper)
        if not plan:
            raise RobotError('nothing to draw')
        if self.opts.skip:
            self.note('skipping the first %d of %d strokes (already drawn)' % (self.opts.skip, len(plan)))
            plan = plan[self.opts.skip:]
            if not plan:
                raise RobotError('nothing left after --skip')
        first = plan[0]['moves'][0][0]
        self.ask('draw %d strokes (~%.0f s) at C=%.1f, press %.2f mm?'
                 % (summ['strokes'], summ['est_time_s'], self.c,
                    P.PEN_PRESS_MM if self.opts.press is None else self.opts.press))
        if self.opts.broad or self.opts.fixed_nib is not None:
            from . import toolmodel as T
            tip = T.tip_from_tcp(first)
            self.approach(paper, tip[0], tip[1])          # vertical, PEN_SAFE_DZ above the first point
            cur = self.robot.current_pose()
            self.robot.line(cur[:2] + [max(cur[2], first[2])] + cur[3:], P.PEN_UP_SPEED)
            self.robot.line(first, P.PEN_UP_SPEED)        # tilt at safe height
        else:
            self.approach(paper, first[0], first[1])
        prev = self.robot.current_pose()
        t0 = time.monotonic()
        for k, st in enumerate(plan):
            if self.opts.step:
                self.ask('stroke %d/%d (%.1f mm)' % (k + 1, len(plan), st['len_mm']))
            est = D.move_time(st['moves'], prev)
            tag = k % 15 + 1
            self.robot.queue_lines(st['moves'])
            t_sent = self.robot.queue_tag(tag)
            how = self.robot.wait_tag(tag, t_sent, st['moves'][-1][0], min_s=0.7 * est,
                                      timeout_s=3.0 * est + 15.0)
            prev = st['moves'][-1][0]
            self.note('stroke %d/%d done (%.1f mm, est %.1f s, %s)'
                      % (k + 1, len(plan), st['len_mm'], est, how))
        self.leave(paper)
        sp = getattr(getattr(self.robot, 'fb', None), 'project_speed', 100)
        v = self.opts.speed or P.PEN_DRAW_SPEED
        self.note('done: %d strokes in %.0f s (estimated %.0f s at 100%%); project speed %d%%: pen-down speed '
                  '%.1f mm/s%s' % (len(plan), time.monotonic() - t0, summ['est_time_s'], sp, v * sp / 100.0,
                                   '' if sp == 100 else ' (commanded %.0f)' % v),
                  project_speed=sp, pen_speed=v * sp / 100.0)

    def outline(self):
        paper = self.paper()
        dz = self.opts.dz
        if dz < 0.5:
            raise RobotError('--dz must be >= 0.5 mm (outline never touches the paper)')
        if self.opts.src:
            plan, _ = self.plan_source(paper)
            lo, hi = D.bbox([st['uv'] for st in plan])
            uv = [lo, (hi[0], lo[1]), hi, (lo[0], hi[1]), lo]
            what = 'drawing bounding box'
        else:
            uv = list(paper.corners_uv()) + [(0.0, 0.0)]
            what = 'touched paper rectangle'
        xy = paper.to_base(uv)
        self.ask('hover %.1f mm above the %s' % (dz, what))
        self.approach(paper, *xy[0])
        for x, y in xy:
            self.robot.line(D.pen_pose(x, y, paper.surface_z(x, y) + dz, self.c), P.PEN_JOG_SPEED)
            self.note('corner (%.1f, %.1f) at %.1f mm above the paper' % (x, y, dz))
            self.robot.wait(0.5)
        self.leave(paper)

    def photo(self):
        import cv2
        import numpy as np
        from . import vision
        self.started = True
        cur = self.robot.current_pose()
        if cur[2] < P.TRAVEL_Z - 1.0:
            self.robot.move(cur[:2] + [P.TRAVEL_Z] + cur[3:], True, P.SPEED_SLOW)
        pose = self._photo_pose()
        self.robot.move(pose, False, P.SPEED_TRAVEL)   # remembered pose over the sheet
        job = self.opts.job or P.PEN_VISION_JOB
        self.note('vision job %s' % job)
        raw = self.robot.capture(job)
        und = vision.Camera().undistort(raw)
        self.make_dir('paper')
        with open(os.path.join(self.run_dir, 'pose.json'), 'w') as f:
            json.dump({'pose': list(pose), 'reached': list(self.robot.current_pose())}, f)
        cv2.imwrite(os.path.join(self.run_dir, 'raw.png'), raw)
        cv2.imwrite(os.path.join(self.run_dir, 'undistorted.png'), und)
        g = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            raise RobotError('no bright region (paper) found in the photo')
        i = 1 + int(np.argmax(st[1:, 4]))
        x, y, w, h, area = st[i]
        sheet = lab == i
        sat = float((g[sheet] >= 250).mean())
        # sides where the sheet runs into the (black) border of the picture
        valid = vision.Camera.valid_mask(und) > 0
        cut = sheet & ~valid
        ys, xs = np.nonzero(cut)
        H, W = g.shape
        edges = sorted({('left' if px < W * 0.2 else 'right' if px > W * 0.8 else
                         'top' if py < H * 0.2 else 'bottom' if py > H * 0.8 else 'inside')
                        for px, py in zip(xs[::50], ys[::50])})
        self.note('paper blob %dx%d px at (%d, %d), %.0f%% of the image; median grey %d, %.1f%% '
                  'saturated (want < 1%%); touches image edge: %s'
                  % (w, h, x, y, 100.0 * area / g.size, int(np.median(g[sheet])), 100 * sat,
                     ', '.join(edges) or 'none'),
                  saturated=sat, edges=edges)
        self.note('saved %s/{raw,undistorted}.png' % self.run_dir)

    def _photo_pose(self):
        """PEN_PHOTO_POSE, or moved so the camera centres --at X,Y."""
        from . import papercv, vision
        o = self.opts
        pose = list(P.PEN_PHOTO_POSE)
        saved = self._load_photo_at()
        if saved is not None and not o.at:
            pose = saved
            self.note('photo pose (%.1f, %.1f, %.0f) remembered from the last calibration' % tuple(pose[:3]))
        if getattr(o, 'photo_z', None):
            pose = list(pose)
            pose[2] = float(o.photo_z)                     # closer: finer mm per pixel, smaller view
        if o.at:
            c0 = papercv.pixel_to_plane(vision.Camera(), [[1296.0, 972.0]], pose,
                                        P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE)[0]
            pose[0] += o.at[0] - c0[0]
            pose[1] += o.at[1] - c0[1]
            ok, why = task.reachable(pose[0], pose[1])
            if not ok:
                raise RobotError('photo pose (%.0f, %.0f): %s' % (pose[0], pose[1], why))
            self.note('photo pose moved to (%.1f, %.1f, %.0f) to centre (%.0f, %.0f)'
                      % (pose[0], pose[1], pose[2], o.at[0], o.at[1]))
        return pose

    def _take_photo(self, pose):
        """Move (high) to pose, take a photo -> (raw image, pose actually reached)."""
        self.started = True
        cur = self.robot.current_pose()
        if cur[2] < P.TRAVEL_Z - 1.0:
            self.robot.move(cur[:2] + [P.TRAVEL_Z] + cur[3:], True, P.SPEED_SLOW)
        self.robot.move(pose, False, P.SPEED_TRAVEL)
        return self._capture_here()

    def _capture_here(self):
        """Retry only an absent image, never a motion or rejected command."""
        for attempt in range(3):
            try:
                raw = self.robot.capture(self.opts.job or P.PEN_VISION_JOB)
            except ImageTimeout:
                if attempt == 2:
                    raise
                self.robot.check_status()
                self.note('No image received. Retaking photo in place (%d/2).' % (attempt + 1))
            else:
                return raw, self.robot.current_pose()

    @staticmethod
    def _load_photo_at():
        f = P.data_path(P.PHOTO_AT_FILE)
        if not os.path.isfile(f):
            return None
        try:
            with open(f) as fh:
                pose = [float(v) for v in json.load(fh)['pose']]
        except (ValueError, KeyError, TypeError):
            return None
        return pose if len(pose) == 6 and task.reachable(pose[0], pose[1])[0] else None

    def _save_photo_at(self, pose):
        with open(P.data_path(P.PHOTO_AT_FILE), 'w') as fh:
            json.dump({'pose': [float(v) for v in pose], 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                       'note': 'photo pose that saw the whole sheet; autocal starts here'}, fh, indent=1)

    @staticmethod
    def _rough_sheet(und, valid):
        """Largest bright region (Otsu threshold inside the frame) -> (centroid px,
        touches the frame edge) or None. Only for aiming the camera."""
        import cv2
        g = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
        inside = valid > 0
        if inside.sum() < 1000:
            return None
        thr, _ = cv2.threshold(g[inside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = ((g >= thr) & inside).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return None
        i = 1 + int(np.argmax(st[1:, 4]))
        if st[i, 4] < 0.03 * g.size:
            return None
        core = cv2.erode(valid, np.ones((31, 31), np.uint8)) > 0
        cut = bool(((lab == i) & ~core).sum() > 200)
        return cen[i], cut

    def _photo_centred(self, cam):
        """Photo with the whole sheet in view -> (raw, pose commanded, pose reached).
        With --at: one photo there. Otherwise start at the remembered (or default)
        pose and re-take the photo centred on the sheet while it is cut off or
        more than AUTOCAL_RECENTER_MM off centre."""
        from . import papercv
        dh = P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE
        pose_cmd = self._photo_pose()
        for attempt in range(P.AUTOCAL_RECENTER_TRIES + 1):
            raw, pose = self._take_photo(pose_cmd)
            if self.opts.at:
                break
            und = cam.undistort(raw)
            rough = self._rough_sheet(und, cam.frame_mask(raw))
            if rough is None:
                self.note('no sheet-sized bright region in the photo; keeping this pose')
                break
            ctr_px, cut = rough
            h, w = und.shape[:2]
            ctr, mid = papercv.pixel_to_plane(cam, [ctr_px, [w / 2.0, h / 2.0]], pose, dh)
            off = np.asarray(ctr) - np.asarray(mid)
            if not cut and np.hypot(*off) < P.AUTOCAL_RECENTER_MM:
                break
            if attempt == P.AUTOCAL_RECENTER_TRIES:
                self.note('WARNING: sheet still %s after %d re-takes' % ('cut off' if cut else
                          '%.0f mm off centre' % np.hypot(*off), attempt))
                break
            new = list(pose_cmd)
            new[0] += float(off[0])
            new[1] += float(off[1])
            ok, why = task.reachable(new[0], new[1])
            if not ok:
                self.note('WARNING: cannot centre the camera on the sheet (%s); keeping this pose' % why)
                break
            self.note('sheet %s, %.0f mm off centre: photo again from (%.1f, %.1f)'
                      % ('cut off' if cut else 'in view', np.hypot(*off), new[0], new[1]))
            pose_cmd = new
        return raw, pose_cmd, pose

    def _set_old_ink(self, cam, raw, pose):
        """Remember where the sheet already has marks (dark against the local
        paper brightness), so new ladders avoid them: ink on ink is invisible."""
        import cv2
        und = cam.undistort(raw)
        g = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = cv2.medianBlur(cv2.cvtColor(und, cv2.COLOR_BGR2GRAY), 51).astype(np.float32)
        m = ((g < P.AUTOCAL_OLD_INK_RATIO * bg) & (bg > 30)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        self._old_ink = (cam, pose, cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0)

    def _ladder_clear(self, lad):
        """True if the strip where this ladder's ink will land has no old marks."""
        from . import ladcam
        info = getattr(self, '_old_ink', None)
        if info is None:
            return True
        cam, pose, mask = info
        a0 = np.asarray(lad['dashes'][0][0], float)
        b1 = np.asarray(lad['dashes'][-1][1], float)
        L = float(np.hypot(*(b1 - a0)))
        u = (b1 - a0) / L
        nrm = np.array([-u[1], u[0]])
        off = self._load_tip_offset()
        m = P.AUTOCAL_OLD_INK_MARGIN_MM
        pts = [a0 + off + t * u + c * nrm for t in np.arange(-m, L + m + 0.1, 1.0)
               for c in np.arange(-m, m + 0.1, 1.0)]
        px = ladcam.plane_to_pixel(cam, pts, pose, P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE)
        h, w = mask.shape
        for x, y in px.round().astype(int):
            if 0 <= y < h and 0 <= x < w and mask[y, x]:
                return False
        return True

    def _auto_ladders(self, paper, n, step, low, spots=None, max_n=None, taken=()):
        """Ladder plans at AUTOCAL_SPOTS (fractions of the drawing area). A spot the
        arm cannot reach, or a ladder that would leave the area or overlap another,
        slides toward the area centre until it fits."""
        W, H = paper.width, paper.height
        half = (n * (P.LADDER_DASH_MM + P.LADDER_GAP_MM) - P.LADDER_GAP_MM) / 2.0
        plans, used = [], [tuple(t['uv']) + (t.get('half', half),) for t in taken]
        for fx, fy in (spots or P.AUTOCAL_SPOTS):
            if max_n is not None and len(plans) >= max_n:
                break
            u0, v0 = fx * W, fy * H
            last = 'no position'
            for t in np.linspace(0.0, 1.0, P.AUTOCAL_SLIDE_STEPS + 1):
                u = min(max(u0 + t * (W / 2.0 - u0), half), W - half)
                v = v0 + t * (H / 2.0 - v0)
                if any(abs(u - a) < half + h_ + P.AUTOCAL_LADDER_CLEAR_MM and abs(v - b) < P.AUTOCAL_LADDER_CLEAR_MM
                       for a, b, h_ in used):
                    last = 'overlaps another ladder'
                    continue
                try:
                    plan = self._ladder_plan(paper, [(u, v)], n=n, step=step, low=low)
                except RobotError as exc:
                    last = str(exc)
                    continue
                if not self._ladder_clear(plan[0]):
                    last = 'old ink in the way'
                    continue
                if t > 0:
                    self.note('ladder spot (%.0f, %.0f) moved to (%.0f, %.0f) to fit' % (u0, v0, u, v))
                plan[0]['half'] = half
                plans += plan
                used.append((u, v, half))
                break
            else:
                self.note('no ladder near (%.0f, %.0f): %s' % (u0, v0, last))
        return plans

    def _detect_a4(self, und, cam, pose, inside=False, valid=None):
        """Find the sheet: try several brightness thresholds and keep the one whose
        sheet matches A4 best (no repair needed preferred). -> (corners_base, s, thr, notes)."""
        from . import papercv, vision
        dh = P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE
        if valid is None:
            valid = vision.Camera.valid_mask(und)
        thrs = [P.PAPER_CV_THR] + list(range(250, P.PAPER_CV_THR_MIN - 1, -P.PAPER_CV_THR_STEP))
        best = None
        tried = []
        cands = []                       # (thr, corners, score, used, s, notes)
        for thr in dict.fromkeys(thrs):
            try:
                s = papercv.find_sheet(und, valid, thr=thr)
            except RuntimeError:
                continue
            corners = papercv.pixel_to_plane(cam, s['corners_px'], pose, dh)
            if inside:
                score, notes, used = 0.0, [], corners
            else:
                sides = [math.dist(corners[k], corners[(k + 1) % 4]) for k in range(4)]
                long_, short_ = sorted([(sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2], reverse=True)
                err = max(abs(long_ - P.PAPER_SIZE_MM[0]), abs(short_ - P.PAPER_SIZE_MM[1]))
                try:
                    used, notes = papercv.enforce_size(corners, s['support'])
                except RuntimeError:
                    tried.append('%d: %.0f x %.0f mm' % (thr, long_, short_))
                    continue
                if not papercv.rectangular(used):
                    tried.append('%d: skewed edges' % thr)
                    continue
                score = err + (20.0 if notes else 0.0)     # an edge repair is a penalty
                tried.append('%d: %.0f x %.0f mm%s' % (thr, long_, short_, ' (repaired)' if notes else ''))
            cands.append((thr, np.asarray(corners, float), score, used, s, notes))
        # stability: a sheet edge that moves when the threshold changes by one step is
        # following shading, not the paper border (2026-12-04: 115 won by 1 mm with the
        # left edge 15 mm inside the sheet; 100-110 agreed). Penalise the corner shift
        # to the closer of the neighbouring thresholds.
        cands.sort(key=lambda c: -c[0])
        for k, (thr, corners, score, used, s, notes) in enumerate(cands):
            nb = [cands[j][1] for j in (k - 1, k + 1) if 0 <= j < len(cands)]
            shift = min((float(np.max(np.min(np.linalg.norm(corners[:, None] - c2[None], axis=2), axis=1)))
                         for c2 in nb), default=0.0)     # corner order may differ: nearest corner
            score += max(0.0, shift - 2.0)
            if best is None or score < best[0]:
                best = (score, used, s, thr, notes)
        if best is None:
            raise RobotError('no A4-sized sheet found at any threshold (%s)' % ('; '.join(tried) or 'none'))
        _, corners, s, thr, notes = best
        if not inside:
            try:
                corners = papercv.measured_border(und, valid, cam, pose, corners)
            except RuntimeError as exc:
                raise RobotError('Cannot verify the paper edges (%s). Reduce reflections and try again.' % exc)
            notes = ['verified all four edges against the photo']
        self.note('sheet threshold %d chosen (tried %s)' % (thr, '; '.join(tried)))
        return corners, s, thr, notes

    def _paper_from_photo(self, raw, pose, inside=False, write=True):
        """Photo -> sheet -> paper dict (plane from surface.json); annotated image;
        writes paper.json if write. -> (paper dict, sheet mask in undistorted px)."""
        import cv2
        from . import papercv, vision
        cam = vision.Camera()
        und = cam.undistort(raw)
        cv2.imwrite(os.path.join(self.run_dir, 'raw.png'), raw)
        valid = cam.frame_mask(raw)      # not valid_mask: the table can be black (dark exposure)
        corners, s, thr, notes = self._detect_a4(und, cam, pose, inside, valid)
        if inside:
            # the bright rectangle is the (lighter) surface; the A4 lies centred on it
            sides = [math.dist(corners[k], corners[(k + 1) % 4]) for k in range(4)]
            self.note('surface rectangle %.0f x %.0f mm' % ((sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2))
            ctr = corners.mean(axis=0)
            k_long = 0 if sides[0] + sides[2] >= sides[1] + sides[3] else 1
            el = corners[(k_long + 1) % 4] - corners[k_long]
            el = el / np.hypot(*el)
            es = np.array([-el[1], el[0]])
            L, S = P.PAPER_SIZE_MM
            corners = np.array([ctr + sl * L / 2 * el + ss * S / 2 * es
                                for sl, ss in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            self.note('A4 assumed centred on it at (%.1f, %.1f)' % tuple(ctr))
        for n_ in notes:
            self.note('size fix: ' + n_)
        from . import ladcam
        dh = P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE
        ann = und.copy()
        cv2.polylines(ann, [s['corners_px'].round().astype(int).reshape(-1, 1, 2)], True, (0, 0, 255), 4)
        sh = ladcam.plane_to_pixel(cam, corners, pose, dh)
        cv2.polylines(ann, [sh.round().astype(int).reshape(-1, 1, 2)], True, (0, 255, 255), 3)
        hh, ww = valid.shape
        cut = any(not (0 <= int(round(v)) < hh and 0 <= int(round(u)) < ww and valid[int(round(v)), int(round(u))])
                  for u, v in sh)
        tip_off = self._load_tip_offset()
        corners_tcp = corners - tip_off             # TCP positions that put the tip on the sheet corners
        d = papercv.sheet_to_paper(corners_tcp, P.PEN_CV_INSET_MM, P.PEN_SURFACE_Z, self.c, P.PEN_UP_TOWARD_ROBOT)
        if not inside:
            # Camera scale at the board differs from the calibration plane.
            # Keep the observed size for photo measurements, but plan in real mm.
            w, h = sorted(P.PAPER_SIZE_MM, reverse=True)
            d['width'], d['height'] = w - 2 * P.PEN_CV_INSET_MM, h - 2 * P.PEN_CV_INSET_MM
            d['origin_xy'] = (corners_tcp.mean(axis=0) - np.asarray(d['ex']) * d['width']/2
                              - np.asarray(d['ey']) * d['height']/2).tolist()
            d['verified_edges'] = True
        if np.hypot(*tip_off) > 0:
            d['tip_offset_applied'] = tip_off.tolist()
            self.note('tip offset (%.1f, %.1f) mm applied (data/tip_offset.json)' % tuple(tip_off))
        sf = P.data_path('surface.json')
        if os.path.isfile(sf):
            with open(sf) as f:
                sj = json.load(f)
            d['plane'] = sj['plane']
            for k_ in ('surface_pts', 'press_extra', 'corner_fit', 'upright_only'):
                if k_ in sj:
                    d[k_] = sj[k_]
            d['flat_z'] = None
        d['detect_threshold'] = thr
        paper = D.Paper(d)
        area = paper.to_base(paper.corners_uv())
        qa = ladcam.plane_to_pixel(cam, area + tip_off, pose, dh).round().astype(int)
        cv2.polylines(ann, [qa.reshape(-1, 1, 2)], True, (0, 200, 0), 3)
        cv2.circle(ann, tuple(qa[0]), 18, (255, 0, 0), -1)
        cv2.imwrite(os.path.join(self.run_dir, 'sheet.jpg'), cv2.resize(ann, None, fx=0.5, fy=0.5))
        g = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(g)
        cv2.fillPoly(mask, [sh.round().astype(np.int32).reshape(-1, 1, 2)], 1)
        med, sat = ladcam.check_exposure(g, mask)
        w, h = d['sheet_size_mm']
        self.note('sheet %.1f x %.1f mm (A4 297 x 210), corner angles %s deg; paper grey median %.0f, %.0f%% '
                  'saturated%s' % (w, h, ', '.join('%.1f' % a for a in d['sheet_angles_deg']), med, 100 * sat,
                                   '  WARNING: corners outside the image' if cut else ''))
        self.note('drawing area %.0f x %.0f mm, origin (%.1f, %.1f), u axis %.1f deg'
                  % (d['width'], d['height'], *d['origin_xy'], d['yaw_deg']))
        bad = [i for i, xy in enumerate(area) if not task.reachable(*xy)[0]]
        if bad:
            self.note('WARNING: area corners %s outside the allowed workspace' % bad)
        if cut:
            raise RobotError('sheet not fully in view; paper.json not written (see %s/sheet.jpg)' % self.run_dir)
        if write:
            out = P.data_path(PAPER_FILE)
            if os.path.isfile(out):
                os.replace(out, out + '.bak')
            with open(out, 'w') as f:
                json.dump(d, f, indent=1)
            self.note('wrote %s (check %s/sheet.jpg: red raw edges, yellow sheet, green drawing area)'
                      % (out, self.run_dir))
        return d, mask

    @staticmethod
    def _load_tip_offset():
        f_ = P.data_path('tip_offset.json')
        if os.path.isfile(f_):
            with open(f_) as f:
                return np.array(json.load(f)['offset_xy'], float)
        return np.zeros(2)

    def _save_tip_offset(self, off, n):
        if n < 2:
            self.note('tip offset from only %d ladder(s): not saved' % n)
            return
        with open(P.data_path('tip_offset.json'), 'w') as f:
            json.dump({'offset_xy': [float(v) for v in off], 'ladders': n, 'c_deg': self.c,
                       'note': 'pen tip position minus camera-mapped TCP position (base mm), pen vertical',
                       'time': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=1)
        self.note('saved tip offset (%.1f, %.1f) mm to data/tip_offset.json' % tuple(off))

    def _save_flat_height(self, paper, z, point=None):
        # Preserve a measured surface when the pen length changes.
        import tempfile
        plane = [0.0, 0.0, z]
        surface = dict(plane=plane, note='Single ink ladder on flat paper',
                       time=time.strftime('%Y-%m-%d %H:%M:%S'))
        sheet = dict(paper.d, plane=plane, flat_z=z, surface_pts=[], press_extra=0.0,
                     surface_note=surface['note'])
        if point is not None and paper.d.get('surface_pts'):
            shift = z - paper.surface_z(*point)
            plane = list(paper.plane)
            plane[2] += float(shift)
            surface.update(plane=plane, surface_pts=paper.d['surface_pts'], press_extra=paper.press_extra,
                           note='Height refreshed on the existing table map')
            if 'corner_fit' in paper.d:
                surface['corner_fit'] = paper.d['corner_fit']
            sheet = dict(paper.d, plane=plane, flat_z=None, surface_note=surface['note'])
        staged = {}
        try:
            for name, data in [('surface.json', surface), (PAPER_FILE, sheet)]:
                path = P.data_path(name)
                with tempfile.NamedTemporaryFile('w', dir=os.path.dirname(path), delete=False) as f:
                    staged[path] = f.name
                    json.dump(data, f, indent=1, allow_nan=False)
            for path, tmp in staged.items():
                os.replace(tmp, path)
        finally:
            for tmp in staged.values():
                if os.path.exists(tmp):
                    os.unlink(tmp)
        self.note('Pen height saved: Z %.2f mm' % z)

    def autocal(self):
        """Automatic calibration: photo -> find the A4 -> paper.json; draw ink
        ladders; photo again from the same pose; read the ladders from the
        before/after difference; fit the surface plane -> surface.json and
        paper.json. Offline: --before IMG --after IMG --pose X,Y,Z --ladder-json F."""
        import cv2
        from . import ladcam, vision
        o = self.opts
        if getattr(o, 'map_table', False):
            if o.before or o.after or o.no_ladders or o.quick or o.flat_height or o.spots:
                raise RobotError('--map-table requires a live grid on the located sheet')
            o.no_paper = True
            o.ladder_low = P.AUTOCAL_LADDER_LOW
        flat = getattr(o, 'flat_height', False)
        if flat and (o.before or o.after or o.no_ladders or o.quick or o.spots):
            raise RobotError('--flat-height requires a live single ladder')
        self.make_dir('autocal')
        cam = vision.Camera()
        dh = P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE
        offline = bool(o.before or o.after)
        coarse, off_c, after = [], None, None
        if offline:
            if not (o.before and o.after and o.ladder_json):
                raise RobotError('offline autocal needs --before, --after and --ladder-json')
            before, after = cv2.imread(o.before), cv2.imread(o.after)
            if before is None or after is None:
                raise RobotError('cannot read the before/after images')
            pose = list(o.pose) + [-180.0, 0.0, 135.0] if o.pose else list(P.PEN_PHOTO_POSE)
            with open(o.ladder_json) as f:
                lj = json.load(f)
            plan = [{'uv': sp['uv'], 'step': sp.get('step', lj.get('step', P.LADDER_STEP)),
                     'dashes': [(np.array(a), np.array(b), z) for a, b, z in sp['dashes']]} for sp in lj['spots']]
            paper = self.paper()
        else:
            # 1) photo, find the A4
            before, pose_cmd, pose = self._photo_centred(cam)
            if flat or o.no_paper:
                paper = self.paper()
                cv2.imwrite(os.path.join(self.run_dir, 'raw.png'), before)
            else:
                self._paper_from_photo(before, pose, inside=o.inside, write=True)
                self._save_photo_at(pose_cmd)
                paper = self.paper()
            cv2.imwrite(os.path.join(self.run_dir, 'before.png'), before)
            if o.no_ladders:
                return
            self._set_old_ink(cam, before, pose)
            # 2) ladders at default spots (near the corners and the middle), reachable ones only
            n_ = o.ladder_n or P.AUTOCAL_LADDER_N
            step_ = o.ladder_step or P.AUTOCAL_LADDER_STEP
            low_ = P.AUTOCAL_LADDER_LOW if o.ladder_low is None else o.ladder_low
            if not flat and not o.spots and o.ladder_low is None:
                # 2a) one coarse ladder: where is the paper roughly (pen length may have changed)?
                c_low = P.AUTOCAL_COARSE_LOW if o.coarse_low is None else o.coarse_low
                coarse = self._auto_ladders(paper, P.AUTOCAL_COARSE_N, P.AUTOCAL_COARSE_STEP, c_low,
                                            spots=(list(P.AUTOCAL_CORNER_SPOTS) if o.corners else [(0.5, 0.425)] + list(P.AUTOCAL_SPOTS)),
                                            max_n=1)   # between the grid rows (or at a corner)
                if not coarse:
                    raise RobotError('no free, reachable spot for the coarse ladder')
                self.ask('draw a coarse ladder (%d dashes, %.1f mm apart in height)?' % (P.AUTOCAL_COARSE_N,
                                                                                         P.AUTOCAL_COARSE_STEP))
                self._draw_ladders(paper, coarse)
                after_c, _ = self._take_photo(pose_cmd)
                cv2.imwrite(os.path.join(self.run_dir, 'after_coarse.png'), after_c)
                got, off_c, _ = self._read_ladders(cam, before, after_c, pose, coarse, paper, None, '_coarse')
                kind, pt = got[0]
                if kind == 'high':
                    raise RobotError('coarse ladder fully inked: the pen reaches more than %.0f mm lower than '
                                     'calibrated - check the pen holder in the gripper'
                                     % ((P.AUTOCAL_COARSE_N - 1) * P.AUTOCAL_COARSE_STEP - c_low))
                if kind != 'ok':
                    raise RobotError('coarse ladder not read (%s): no ink even %.0f mm into the paper, or the '
                                     'camera cannot see it - check the pen and %s/ladders_coarse.jpg'
                                     % (kind, c_low, self.run_dir))
                dz = pt[2] - paper.surface_z(pt[0], pt[1])
                # centre the fine range on it (half a coarse step is the coarse uncertainty)
                low_ = (n_ - 1) * step_ / 2.0 - dz
                self.note('coarse ladder: paper %+.1f mm from the stored surface; fine ladders centred there' % dz)
                before = after_c
            if o.spots:
                spots = [tuple(float(v) for v in sp.split(',')) for sp in o.spots.split(';')]
                plan = []
                for sp in spots:
                    try:
                        plan += self._ladder_plan(paper, [sp], n=n_, step=step_, low=low_)
                    except RobotError as exc:
                        self.note('skipping ladder at (%.0f, %.0f): %s' % (sp[0], sp[1], exc))
            else:
                plan = self._auto_ladders(paper, n_, step_, low_, taken=coarse, max_n=1 if flat else None,
                                          spots=list(P.AUTOCAL_CORNER_SPOTS) if o.corners else None)
            self.note('%d ladders of %d dashes, %.2f mm apart in height, from %+.1f mm from the stored surface'
                      % (len(plan), n_, step_, -low_))
            if getattr(o, 'map_table', False):
                validate_surface_grid([(*paper.to_base(lad['uv']), 0) for lad in plan], paper)
            if flat and not plan:
                raise RobotError('no free reachable spot for a pen height ladder')
            if not flat and len(plan) < 3:
                raise RobotError('only %d ladders reachable; need 3 to fit a plane' % len(plan))
            with open(os.path.join(self.run_dir, 'ladder.json'), 'w') as f:
                json.dump(self._ladder_json(plan), f, indent=1)
            self.ask('draw %d ladders and photograph them?' % len(plan))
        # 3) rounds: draw, photograph from the same pose, read. A ladder with every
        # dash inked (surface above its range) or none (below) is drawn again
        # beside itself with the range moved; the photo before each round is the
        # previous round's photo, so only the new ink counts.
        def run_rounds(plan_in, before, off, prefix='', taken_before=(), after=None):
            """Draw/photograph/read rounds for plan_in -> (points, offset, found, plans drawn, last photo)."""
            pts, found_all, used, all_plans = [], [], [], []
            pending = plan_in
            low0 = min((l_.get('low', P.AUTOCAL_LADDER_LOW) for l_ in plan_in), default=P.AUTOCAL_LADDER_LOW)
            for rnd in range(1 if offline else 1 + P.AUTOCAL_EXTRA_ROUNDS):
                tag = prefix + ('' if rnd == 0 else '_r%d' % (rnd + 1))
                if not offline:
                    if rnd:
                        with open(os.path.join(self.run_dir, 'ladder%s.json' % tag), 'w') as f:
                            json.dump(self._ladder_json(pending), f, indent=1)
                    self._draw_ladders(paper, pending)
                    after, pose2 = self._take_photo(pose_cmd)
                    cv2.imwrite(os.path.join(self.run_dir, 'after%s.png' % tag), after)
                    if math.dist(pose[:3], pose2[:3]) > 0.5:
                        self.note('WARNING: photo pose differs by %.2f mm' % math.dist(pose[:3], pose2[:3]))
                got, off, found = self._read_ladders(cam, before, after, pose, pending, paper, off, tag)
                found_all += found
                all_plans += pending
                retry = []
                for lad, (kind, pt) in zip(pending, got):
                    if kind == 'ok':
                        pts.append(pt)
                        used.append(lad)
                    elif kind in ('high', 'low'):
                        retry.append((lad, kind))
                if flat or getattr(o, 'map_table', False) or offline or not retry or rnd == P.AUTOCAL_EXTRA_ROUNDS:
                    break
                inked_now = any(k in ('ok', 'high') for k, _ in got)
                pending = []
                for lad, kind in retry:
                    span = (len(lad['dashes']) - 3) * lad['step']     # next range overlaps the old by 2 dashes
                    low_new = lad['low'] + (span if kind == 'low' else -span)
                    if kind == 'low' and lad.get('prev') == 'high':
                        # was fully inked one range lower, now nothing: a misread, not a lower paper
                        low_new = lad['low']
                        self.note('ladder (%.0f, %.0f): no ink right after a fully inked range - misread? same range '
                                  'again' % tuple(lad['uv']))
                    elif kind == 'low':
                        # deeper only when the camera saw ink elsewhere in this round (else it may be blind)
                        if not inked_now or low_new - low0 > P.AUTOCAL_MAX_DEEPER_MM:
                            self.note('ladder (%.0f, %.0f): no ink; not going deeper%s' % (*lad['uv'], '' if inked_now
                                      else ' (no ink seen anywhere: camera or pen problem?)'))
                            continue
                    nxt = self._shifted_ladder(paper, lad, low_new, list(taken_before) + all_plans + pending + coarse)
                    if nxt is not None:
                        nxt['prev'] = kind
                    if nxt is None:
                        self.note('ladder (%.0f, %.0f): no free spot beside it for another try' % tuple(lad['uv']))
                        continue
                    self.note('ladder (%.0f, %.0f): surface %s its range -> again at (%.0f, %.0f), %+.1f mm range shift'
                              % (*lad['uv'], 'above' if kind == 'high' else 'below', *nxt['uv'], lad['low'] - low_new))
                    pending.append(nxt)
                if not pending:
                    break
                before = after
            return pts, off, found_all, all_plans, (after if not offline else before)

        if flat:
            points, *_ = run_rounds(plan, before, None)
            if len(points) != 1 or not math.isfinite(points[0][2]):
                raise RobotError('no clear ink transition within the ladder range; height unchanged')
            self._save_flat_height(paper, float(points[0][2]), points[0][:2] if getattr(o, "keep_map", False) else None)
            return

        survey = {}
        if os.path.isfile(P.data_path('surface.json')):
            with open(P.data_path('surface.json')) as f:
                survey = json.load(f)
        quick = bool(getattr(o, 'quick', False)) and not offline
        if quick and not survey.get('surface_pts'):
            self.note('--quick: no full survey stored yet (surface.json has no surface_pts); doing the full one')
            quick = False
        if quick:
            # 3 ladders spanning the largest triangle; the rest of the grid only if they disagree
            import itertools
            best_q = max(itertools.combinations(range(len(plan)), 3) if len(plan) >= 3 else [tuple(range(len(plan)))],
                         key=lambda c: abs(np.cross(np.subtract(plan[c[1]]['uv'], plan[c[0]]['uv']),
                                                    np.subtract(plan[c[2]]['uv'], plan[c[0]]['uv'])))
                         if len(c) == 3 else 0.0)
            q_plan = [plan[i] for i in best_q]
            rest = [l_ for i, l_ in enumerate(plan) if i not in best_q]
            self.note('quick check: %d ladders against the stored survey (%s)'
                      % (len(q_plan), survey.get('note', '?')))
            pts, off, found, plan_q, before = run_rounds(q_plan, before, off_c, '_q')
            d_ = np.array([z - paper.surface_z(x, y) for x, y, z in pts])
            if len(d_) >= 2:
                m_ = float(d_.mean())
                spread = float(np.max(np.abs(d_ - m_)))
                self.note('quick check: paper %+.2f mm from the stored surface (%s), shape spread %.2f mm '
                          '(tolerance %.2f)' % (m_, ', '.join('%+.2f' % v for v in d_), spread, P.AUTOCAL_QUICK_TOL_MM))
            if len(d_) >= 2 and spread <= P.AUTOCAL_QUICK_TOL_MM:
                self._write_quick(paper, survey, m_, spread, pts, off, found, len(plan_q))
                return
            self.note('quick check did not match the stored survey: drawing the rest of the grid (full survey)')
            pts2, off, found2, plan_r, _ = run_rounds(rest, before, off, '_full', taken_before=plan_q)
            pts, found, plan = pts + pts2, found + found2, plan_q + plan_r
        else:
            pts, off, found, plan, _ = run_rounds(plan, before, off_c, after=after)
        if len(pts) < 3:
            raise RobotError('only %d ladders read cleanly; surface not changed (see %s/ladders.jpg)'
                             % (len(pts), self.run_dir))
        # how well is the surface known BETWEEN the ladders? predict each ladder from the others
        n_loo = P.AUTOCAL_MIN_LOO_PTS          # fewer points: leave-one-out is a 3-point extrapolation
        loo = D.surface_loo(pts) if len(pts) >= n_loo else np.zeros(len(pts))
        if len(pts) >= n_loo + 1:
            k = int(np.argmax(np.abs(loo)))
            if abs(loo[k]) > P.AUTOCAL_OUTLIER_MM and abs(loo[k]) > 3.0 * float(np.median(np.abs(loo))):
                self.note('ladder at (%.0f, %.0f) is %+.2f mm off what the others predict: dropped as a misread'
                          % (pts[k][0], pts[k][1], loo[k]))
                pts = [p_ for i_, p_ in enumerate(pts) if i_ != k]
                loo = D.surface_loo(pts)
        if getattr(o, 'map_table', False):
            validate_surface_grid(pts, paper)
        plane, rp = D.surface_model(pts)
        resid = rp[:, 2].tolist()
        rms = float(np.sqrt(np.mean(np.square(resid))))
        tilt = math.degrees(math.atan(math.hypot(plane[0], plane[1])))
        loo_rms = float(np.sqrt(np.mean(np.square(loo)))) if len(pts) >= n_loo else float('nan')
        self.note('fitted surface z = %.5f x + %.5f y + %.2f, tilt %.2f deg, residuals %s mm (rms %.2f); '
                  'each ladder predicted from the others: %s mm (rms %.2f)'
                  % (*plane, tilt, ', '.join('%+.2f' % r for r in resid), rms,
                     ', '.join('%+.2f' % v for v in loo), loo_rms))
        if rms > P.AUTOCAL_MAX_RMS or tilt > P.PEN_MAX_TILT_DEG:
            raise RobotError('fit too poor (rms %.2f mm, tilt %.2f deg); surface not changed' % (rms, tilt))
        if len(pts) >= n_loo and np.max(np.abs(loo)) > P.AUTOCAL_MAX_LOO_MM:
            raise RobotError('surface not smooth enough to trust (a ladder is %.2f mm off what the others '
                             'predict); flatten the sheet; surface not changed' % np.max(np.abs(loo)))
        need = max(P.PEN_PRESS_MM, P.AUTOCAL_PRESS_K * (loo_rms if len(pts) >= n_loo else rms))
        press_extra = float(min(need - P.PEN_PRESS_MM, P.AUTOCAL_PRESS_EXTRA_MAX))
        self.note('drawings will press %.2f mm (%.2f + %.2f for the surface uncertainty)'
                  % (P.PEN_PRESS_MM + press_extra, P.PEN_PRESS_MM, press_extra))
        if offline and not o.write:
            self.note('offline: surface not written (add --write)')
            return
        sf = P.data_path('surface.json')
        old = {}
        if os.path.isfile(sf):
            with open(sf) as f:
                old = json.load(f)
        with open(sf, 'w') as f:
            json.dump({'plane': plane, 'note': 'autocal %s: %d camera-read ink ladders, rms %.2f mm, leave-one-out '
                       'rms %.2f mm' % (time.strftime('%Y-%m-%d %H:%M'), len(pts), rms, loo_rms),
                       'points': [list(map(float, p_)) for p_ in pts], 'residuals': resid,
                       'surface_pts': rp.tolist(), 'loo': [float(v) for v in loo], 'press_extra': press_extra,
                       'survey_time': time.strftime('%Y-%m-%d %H:%M:%S'),
                       'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                       'previous': {k: old[k] for k in ('plane', 'note') if k in old}}, f, indent=1)
        if getattr(o, 'map_table', False):
            # The survey measures Z. Do not shift the verified sheet in XY.
            off = np.asarray(paper.d.get('tip_offset_applied', [0.0, 0.0]))
        else:
            self._save_tip_offset(off, len(found))
        pj = P.data_path(PAPER_FILE)
        with open(pj) as f:
            dpj = json.load(f)
        dpj['plane'], dpj['flat_z'] = plane, None
        dpj.pop('corner_fit', None)
        dpj['surface_pts'], dpj['press_extra'] = rp.tolist(), press_extra
        prev = np.array(dpj.get('tip_offset_applied', [0.0, 0.0]))
        corr = -(np.asarray(off) - prev)            # the TCP must go the other way for the tip to land right
        if np.hypot(*corr) > 0.3:
            dpj['origin_xy'] = (np.array(dpj['origin_xy']) + corr).tolist()
            if 'sheet_corners_base' in dpj:
                dpj['sheet_corners_base'] = (np.array(dpj['sheet_corners_base']) + corr).tolist()
            dpj['tip_offset_applied'] = np.asarray(off).tolist()
            self.note('paper.json shifted by (%.1f, %.1f) mm for the tip offset' % tuple(corr))
        dpj['surface_note'] = 'autocal ladders, rms %.2f mm' % rms
        with open(pj, 'w') as f:
            json.dump(dpj, f, indent=1)
        self.note('wrote surface.json and paper.json (check %s/ladders.jpg: green = dash read as inked)'
                  % self.run_dir)
        self.note('CALIBRATION OK: %d of %d ladders read, surface tilt %.2f deg, between ladders known to '
                  '%s; press %.2f mm; tip offset (%.1f, %.1f) mm; drawing area %.0f x %.0f mm'
                  % (len(pts), len(plan), tilt,
                     'rms %.2f mm (worst %.2f)' % (loo_rms, np.max(np.abs(loo))) if len(pts) >= n_loo
                     else '? (%d points: plane rms %.2f mm only)' % (len(pts), rms),
                     P.PEN_PRESS_MM + press_extra, off[0], off[1], dpj['width'], dpj['height']))

    def _write_quick(self, paper, survey, shift, spread, pts, off, found, n_drawn):
        """Quick check passed: the stored surface shape holds, only its height moves
        by shift. Update surface.json (plane c), the tip offset and paper.json."""
        plane = list(survey['plane'])
        plane[2] += shift
        sf = P.data_path('surface.json')
        new = dict(survey)
        new.update(plane=plane, time=time.strftime('%Y-%m-%d %H:%M:%S'),
                   note='%s; quick check %s: %+.2f mm, spread %.2f mm' % (
                       survey.get('note', '').split('; quick check')[0], time.strftime('%Y-%m-%d %H:%M'), shift, spread),
                   previous={k: survey[k] for k in ('plane', 'note') if k in survey})
        new['quick_checks'] = (survey.get('quick_checks') or [])[-9:] + [
            {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'shift': shift, 'spread': spread,
             'points': [list(map(float, p_)) for p_ in pts]}]
        with open(sf, 'w') as f:
            json.dump(new, f, indent=1)
        self._save_tip_offset(off, len(found))
        pj = P.data_path(PAPER_FILE)
        with open(pj) as f:
            dpj = json.load(f)
        dpj['plane'], dpj['flat_z'] = plane, None
        dpj['surface_pts'], dpj['press_extra'] = survey.get('surface_pts'), survey.get('press_extra', 0.0)
        prev = np.array(dpj.get('tip_offset_applied', [0.0, 0.0]))
        corr = -(np.asarray(off) - prev)
        if np.hypot(*corr) > 0.3:
            dpj['origin_xy'] = (np.array(dpj['origin_xy']) + corr).tolist()
            if 'sheet_corners_base' in dpj:
                dpj['sheet_corners_base'] = (np.array(dpj['sheet_corners_base']) + corr).tolist()
            dpj['tip_offset_applied'] = np.asarray(off).tolist()
            self.note('paper.json shifted by (%.1f, %.1f) mm for the tip offset' % tuple(corr))
        dpj['surface_note'] = 'quick check: survey shape, height %+.2f mm' % shift
        with open(pj, 'w') as f:
            json.dump(dpj, f, indent=1)
        self.note('CALIBRATION OK (quick): %d ladders agree with the stored survey within %.2f mm; surface moved '
                  '%+.2f mm; press %.2f mm; tip offset (%.1f, %.1f) mm; drawing area %.0f x %.0f mm'
                  % (len(pts), spread, shift, P.PEN_PRESS_MM + float(survey.get('press_extra', 0.0)),
                     off[0], off[1], dpj['width'], dpj['height']))

    def _read_ladders(self, cam, before, after, pose, plan, paper, off=None, tag=''):
        """Read one round of ladders from the before/after photos.
        -> ([(kind, point)], offset, found) with kind 'ok' (point = (x, y, z)),
        'high' (all dashes inked), 'low' (no ink) or 'fail'. The offset of the
        first round with ink is kept (it is also saved as the tip offset); each
        ladder still gets its own across shift (ladcam.ladder_offset)."""
        import cv2
        from . import ladcam
        dh = P.PAPER_ABOVE_TABLE_MM - P.BLOCK_SIZE
        ub, ua = cam.undistort(before), cam.undistort(after)
        diff = ladcam.ink_difference(ub, ua)
        med, sat = ladcam.check_exposure(cv2.cvtColor(ua, cv2.COLOR_BGR2GRAY))
        if sat > 0.5:
            self.note('WARNING: %.0f%% of the image is saturated - ink may not be visible' % (100 * sat))
        pitch = P.LADDER_DASH_MM + P.LADDER_GAP_MM
        est, found = ladcam.estimate_offset(diff, cam, pose, dh, plan, expect=off)
        for f_ in found:
            self.note('ladder (%.0f, %.0f) ink found %.1f mm along, %.1f mm across from where commanded'
                      % (*f_['uv'], f_['along_mm'], f_['across_mm']))
        if off is None:
            if est is None:
                est = np.zeros(2)
                self.note('No ladder blob found. Using saved corner offsets where available.')
            else:
                self.note('pen tip lands %.1f mm off of where the camera mapping puts it: offset (%.1f, %.1f) mm '
                          'in base' % (np.hypot(*est), est[0], est[1]), tip_offset=est.tolist())
            off = est
        def local_offset(lad):
            if tag.startswith('_corners'):
                for hit in found:
                    if list(hit['uv']) == list(lad['uv']):
                        return np.asarray(hit['offset_xy'])
                if 'offset_xy' in lad:
                    return np.asarray(lad['offset_xy'])
            return ladcam.ladder_offset(lad, off, found)
        got, results = [], []
        for lad in plan:
            r = ladcam.read_ladder(diff, cam, pose, dh,
                                   ladcam.shift_dashes(lad['dashes'], local_offset(lad)),
                                   P.LADDER_DASH_MM, pitch)
            results.append(r)
            u, v = lad['uv']
            if not r.get('ok'):
                self.note('ladder (%.0f, %.0f): FAILED - %s' % (u, v, r.get('reason', '?')))
                got.append(('low' if 'no new ink' in r.get('reason', '') else 'fail', None))
                continue
            n = r['n_inked']
            a, b, z = lad['dashes'][n - 1]
            zc = ladcam.contact_height(lad['dashes'], n, lad.get('step', P.LADDER_STEP))
            xy = (np.asarray(a) + np.asarray(b)) / 2
            self.note('ladder (%.0f, %.0f): %d of %d dashes inked -> surface Z %.2f at (%.0f, %.0f), stored plane '
                      '%.2f (%+.2f)%s' % (u, v, n, len(lad['dashes']), zc, xy[0], xy[1], paper.surface_z(*xy),
                                          zc - paper.surface_z(*xy),
                                          '  (ALL inked: surface at least this high)' if r['all_inked'] else ''),
                      ladder=r)
            got.append(('high', None) if r['all_inked'] else ('ok', (xy[0], xy[1], zc)))
        ladcam.annotate(ua, cam, pose, dh,
                        [dict(l_, dashes=ladcam.shift_dashes(l_['dashes'], local_offset(l_)))
                         for l_ in plan], results, os.path.join(self.run_dir, 'ladders%s.jpg' % tag))
        with open(os.path.join(self.run_dir, 'ladders_read%s.json' % tag), 'w') as f:
            json.dump({'pose': list(pose), 'results': results,
                       'points': [p_ for k, p_ in got if k == 'ok']}, f)
        return got, off, found

    def _shifted_ladder(self, paper, lad, low, taken):
        """A copy of ladder lad with a new range (low), moved across (v) next to the
        old one, clear of all ladders in taken. -> plan entry or None."""
        n, step = len(lad['dashes']), lad['step']
        u, v = lad['uv']
        half = (n * (P.LADDER_DASH_MM + P.LADDER_GAP_MM) - P.LADDER_GAP_MM) / 2.0
        dv = P.AUTOCAL_LADDER_CLEAR_MM
        for k in (1, -1, 2, -2, 3, -3):
            vv = v + k * dv
            if not 0.0 <= vv <= paper.height:
                continue
            if any(abs(u - t['uv'][0]) < 2 * half + dv and abs(vv - t['uv'][1]) < dv - 0.1 for t in taken):
                continue
            try:
                nxt = self._ladder_plan(paper, [(u, vv)], n=n, step=step, low=low)[0]
            except RobotError:
                continue
            if self._ladder_clear(nxt):
                return nxt
        return None

    def tip_length(self):
        """Measure PEN_TIP_L with the side webcam and check the A/B Euler
        convention against the flange position. The tip stays >= 15 mm above
        the paper (tilting about the TCP only lifts it)."""
        import cv2
        from . import sidecam
        from . import toolmodel as T
        o = self.opts
        x, y = o.at or (374.0, 321.0)
        th = 10.0
        qz = P.PEN_SURFACE_Z + 15.0
        self.make_dir('tip_length')
        self.ask('tip-length at (%.0f, %.0f): tilts of %.0f deg at 75 and 15 mm above the paper' % (x, y, th))
        self.started = True
        cur = self.robot.current_pose()
        hi = max(cur[2], qz + 60.0)
        if cur[2] < hi - 0.5:
            self.robot.move(cur[:2] + [hi] + cur[3:], True, P.SPEED_SLOW)
        self.robot.move(D.pen_pose(x, y, hi, self.c), False, P.SPEED_TRAVEL)
        self.robot.line(D.pen_pose(x, y, qz + 60.0, self.c), P.PEN_JOG_SPEED)
        self.robot.wait(0.5)
        R0 = T.euler_to_R(P.PEN_A, P.PEN_B, self.c)
        tcp0 = np.array(self.robot.current_pose()[:3])
        f_tool = R0.T @ (np.array(self.robot.current_flange()[:3]) - tcp0)
        self.note('flange offset in the tool frame: (%.1f, %.1f, %.1f) mm' % tuple(f_tool))
        # 1) Euler convention check at a safe height (rotation about the TCP)
        for dr in (0.0, 90.0):
            R = T.tilted_R(th, dr, self.c)
            pose = list(tcp0) + list(T.R_to_euler(R))
            self.robot.move(pose, False, P.SPEED_SLOW)
            self.robot.wait(0.5)
            fl = np.array(self.robot.current_flange()[:3])
            pred = np.array(self.robot.current_pose()[:3]) + R @ f_tool
            err = float(np.linalg.norm(fl - pred))
            self.note('convention check, tilt %.0f deg towards %.0f deg: flange off prediction by %.2f mm'
                      % (th, dr, err))
            if err > 1.5:
                self.robot.move(D.pen_pose(x, y, qz + 60.0, self.c), False, P.SPEED_SLOW)
                raise RobotError('Euler convention mismatch (%.1f mm): tilted drawing would be wrong' % err)
        self.robot.move(D.pen_pose(x, y, qz + 60.0, self.c), False, P.SPEED_SLOW)
        # 2) image scale: translate the vertical pen 15 mm along base X and Y
        self.robot.line(D.pen_pose(x, y, qz, self.c), P.PEN_JOG_SPEED)
        cam = sidecam.SideCam()
        try:
            def nib():
                self.robot.wait(0.5)
                cam.grab()
                n = sidecam.nib_position(cam.last_bgr)
                if n is None:
                    raise RobotError('nib not found in the webcam image')
                return np.array(n)
            n0 = nib()
            cv2.imwrite(os.path.join(self.run_dir, 'vertical.jpg'), cam.last_bgr)
            a = []
            for dx, dy in ((15.0, 0.0), (0.0, 15.0)):
                self.robot.line(D.pen_pose(x + dx, y + dy, qz, self.c), P.PEN_JOG_SPEED)
                a.append((nib()[0] - n0[0]) / 15.0)
                self.robot.line(D.pen_pose(x, y, qz, self.c), P.PEN_JOG_SPEED)
            a = np.array(a)                          # image px per mm of base X, Y
            self.robot.line(D.pen_pose(x, y, qz - 5.0, self.c), P.PEN_JOG_SPEED)
            sv = (nib()[1] - n0[1]) / 5.0            # px per mm vertical (same scale)
            self.robot.line(D.pen_pose(x, y, qz, self.c), P.PEN_JOG_SPEED)
            self.note('image: %.2f px/mm along base X, %.2f along Y (%.2f horizontal total), %.2f vertical'
                      % (a[0], a[1], np.hypot(*a), sv))
            # 3) tilt about the TCP by +-th in the direction the image sees best
            dr = math.degrees(math.atan2(a[1], a[0]))
            xs, us = [], []
            for sgn in (1, -1):
                R = T.tilted_R(sgn * th, dr, self.c)
                self.robot.move(D.pen_pose(x, y, qz, self.c)[:3] + list(T.R_to_euler(R)), False, P.SPEED_SLOW)
                xs.append(nib()[0])
                cv2.imwrite(os.path.join(self.run_dir, 'tilt%+d.jpg' % (sgn * th)), cam.last_bgr)
                us.append((R @ np.array([0.0, 0.0, 1.0]))[:2])
            self.robot.move(D.pen_pose(x, y, qz, self.c), False, P.SPEED_SLOW)
        finally:
            cam.close()
        L = (xs[0] - xs[1]) / float(a @ (us[0] - us[1]))
        self.note('nib moved %.1f px between +-%.0f deg -> PEN_TIP_L = %.1f mm (was %.1f)'
                  % (xs[0] - xs[1], th, L, P.PEN_TIP_L), tip_l=L, a=a.tolist(), sv=sv)
        with open(P.data_path('tool.json'), 'w') as f:
            json.dump({'pen_tip_l': L, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'at': [x, y],
                       'px_per_mm_xy': a.tolist(), 'px_per_mm_z': sv, 'flange_in_tool': f_tool.tolist()}, f,
                      indent=1)
        self.robot.line(D.pen_pose(x, y, qz + 30.0, self.c), P.PEN_JOG_SPEED)

    def nib_cal(self):
        """Per-orientation height correction from the side webcam (no touching):
        hover the model tip NIBCAL_HOVER_MM above the paper, vertical and in each
        tilt, and compare the row of the nib's lowest point. dz > 0 = the real
        lowest point is that much lower than with the pen vertical, so the pen
        must stay dz higher to touch the same."""
        import cv2
        from . import sidecam
        from . import toolmodel as T
        o = self.opts
        x, y = o.at or P.NIBCAL_AT
        tilts = [float(v) for v in (o.tilts or '10,20,30').split(',')]
        dirs = [float(v) for v in (o.dirs or '0,90,180,270').split(',')]
        if max(tilts) > P.PEN_MAX_TILT:
            raise RobotError('tilt above PEN_MAX_TILT')
        R0 = T.euler_to_R(P.PEN_A, P.PEN_B, self.c)
        nib_dir = math.degrees(math.atan2(R0[1, 0], R0[0, 0]))
        pp = D.Paper.load()
        zs = pp.surface_z(x, y) if pp is not None else P.PEN_SURFACE_Z
        h = P.NIBCAL_HOVER_MM
        self.make_dir('nib_cal')
        self.ask('nib-cal at (%.0f, %.0f): %d orientations, hovering %.1f mm above the paper'
                 % (x, y, len(tilts) * len(dirs), h))
        self.started = True
        cur = self.robot.current_pose()
        if cur[2] < P.TRAVEL_Z - 1.0:
            self.robot.move(cur[:2] + [P.TRAVEL_Z] + cur[3:], True, P.SPEED_SLOW)
        self.robot.move(D.pen_pose(x, y, P.TRAVEL_Z, self.c), False, P.SPEED_TRAVEL)
        self.robot.line(D.pen_pose(x, y, zs + 40.0, self.c), P.PEN_UP_SPEED)
        cam = sidecam.SideCam()
        res = []
        try:
            def low(tag):
                self.robot.wait(0.6)
                g = cam.grab()
                m = sidecam.nib_lowest(cam.last_bgr, g)
                cv2.imwrite(os.path.join(self.run_dir, '%s.jpg' % tag), cam.last_bgr)
                if m is None:
                    raise RobotError('nib not found (%s)' % tag)
                return m
            xh, rh = low('vertical_high')
            band = sidecam.band_below(cam.grab(), int(xh), rh)
            self.note('dark band below the nib in the image: %s' % ('none' if band is None else 'rows %d-%d' % band))

            def check(r, tag):
                if band is not None and band[0] - 4 <= r <= band[1] + 4:
                    raise RobotError('%s: nib bottom (row %.1f) is in front of the dark band (rows %d-%d); '
                                     'cover the gap behind the tip with white' % (tag, r, band[0], band[1]))
            self.robot.line(D.pen_pose(x, y, zs + h + 1.0, self.c), P.PEN_JOG_SPEED, pos_tol=P.PROBE_POS_TOL_MM)
            _, r1 = low('vertical_h+1')
            check(r1, 'vertical')
            self.robot.line(D.pen_pose(x, y, zs + h, self.c), P.PEN_JOG_DOWN_SPEED, pos_tol=P.PROBE_POS_TOL_MM)
            _, rv = low('vertical_h')
            check(rv, 'vertical')
            scale = rv - r1
            self.note('vertical: nib bottom row %.2f at %.1f mm, %.2f at %.1f mm -> %.2f px/mm' % (r1, h + 1, rv, h, scale))
            if not 2.5 <= scale <= 8.0:
                raise RobotError('implausible scale %.2f px/mm: not tracking the nib' % scale)
            for t in tilts:
                for dd in dirs:
                    R = T.tilted_R(t, nib_dir + dd, self.c)
                    tag = 't%g_d%g' % (t, dd)
                    self.robot.line(D.pen_pose(x, y, zs + 40.0, self.c), P.PEN_UP_SPEED)
                    self.robot.line(T.tcp_pose([x, y, zs + 40.0], R), P.PEN_UP_SPEED)
                    self.robot.line(T.tcp_pose([x, y, zs + h], R), P.PEN_JOG_DOWN_SPEED, pos_tol=P.PROBE_POS_TOL_MM)
                    _, r = low(tag)
                    check(r, tag)
                    dz = (r - rv) / scale
                    res.append({'tilt': t, 'dir_rel_nib': dd, 'dz': dz, 'row': r})
                    self.note('tilt %2.0f, lean %+4.0f: nib bottom %+.2f mm %s than vertical'
                              % (t, dd, abs(dz), 'LOWER' if dz > 0 else 'higher'))
                    if dz > h - 0.5:
                        raise RobotError('nib bottom within 0.5 mm of the paper at %s; stopping' % tag)
                    self.robot.line(T.tcp_pose([x, y, zs + 40.0], R), P.PEN_UP_SPEED)
            self.robot.line(D.pen_pose(x, y, zs + 40.0, self.c), P.PEN_UP_SPEED)
            self.robot.line(D.pen_pose(x, y, zs + h, self.c), P.PEN_JOG_DOWN_SPEED, pos_tol=P.PROBE_POS_TOL_MM)
            _, rv2 = low('vertical_end')
            self.note('vertical again: drift %.2f px (%.2f mm)' % (rv2 - rv, (rv2 - rv) / scale))
            self.robot.line(D.pen_pose(x, y, zs + 40.0, self.c), P.PEN_UP_SPEED)
        finally:
            cam.close()
            try:                                   # always leave lifted, whatever happened
                self.robot.stop()
                self.robot.wait(0.3)
                cur = self.robot.current_pose()
                if cur[2] < zs + 40.0:
                    self.robot.line(cur[:2] + [cur[2] + 30.0] + cur[3:], P.PEN_JOG_SPEED)
            except Exception as exc:              # noqa: BLE001
                self.note('could not lift: %s' % exc)
        out = P.data_path('nib_cal.json')
        old = []
        if os.path.isfile(out):
            with open(out) as f:
                old = json.load(f).get('entries', [])
        keep = [e for e in old if not any(abs(e['tilt'] - r['tilt']) < 0.01 and abs(e['dir_rel_nib'] - r['dir_rel_nib']) < 0.01
                                          for r in res)]
        with open(out, 'w') as f:
            json.dump({'note': 'dz = how much lower the nib bottom is than with the pen vertical (mm); draw with '
                               'the model tip at PEN_SURFACE_Z + dz - press', 'c_deg': self.c,
                       'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'entries': keep + res}, f, indent=1)
        self.note('wrote %s' % out)

    LADDER_SPOTS = [(40.0, 45.0), (215.0, 45.0), (40.0, 160.0), (215.0, 160.0)]   # paper u, v

    def _ladder_plan(self, paper, spots, n=None, step=None, low=None):
        """Dashes for ink ladders at paper (u, v) spots: [{'uv', 'dashes': [(a, b, z), ...], 'step'}].
        Dash k is drawn at the local surface height - low + k * step."""
        n = n or P.LADDER_N
        step = step or P.LADDER_STEP
        low = P.LADDER_LOW if low is None else low
        dash, gap = P.LADDER_DASH_MM, P.LADDER_GAP_MM
        ex = np.array(paper.d['ex'])
        plan = []
        for (u, v) in spots:
            u0 = u - (n * (dash + gap) - gap) / 2.0
            dashes = []
            for k in range(n):
                a = paper.to_base([u0 + k * (dash + gap), v])
                b = a + dash * ex
                for xy in (a, b):
                    ok, why = task.reachable(*xy)
                    if not ok:
                        raise RobotError('ladder at (%.0f, %.0f): %s' % (u, v, why))
                dashes.append((a, b, paper.surface_z(*a) - low + k * step))
            plan.append({'uv': [float(u), float(v)], 'dashes': dashes, 'step': step, 'low': low})
        return plan

    def _draw_ladders(self, paper, plan):
        up = 2.0
        self.started = True
        self._grip()
        first = plan[0]['dashes'][0][0]
        cur = self.robot.current_pose()
        if cur[2] < P.TRAVEL_Z - 1.0:
            self.robot.move(cur[:2] + [P.TRAVEL_Z] + cur[3:], True, P.SPEED_SLOW)
        self.robot.move(D.pen_pose(first[0], first[1], P.TRAVEL_Z, self.c), False, P.SPEED_TRAVEL)
        for lad in plan:
            ds = lad['dashes']
            # pen-up height: above the ladder's HIGHEST dash (the paper may be anywhere in the range)
            z_up = max(z for _, _, z in ds) + up
            z_hi = z_up + 8.0
            a0 = ds[0][0]
            self.robot.line(D.pen_pose(a0[0], a0[1], z_hi, self.c), P.PEN_UP_SPEED)
            for a, b, z in ds:
                self.robot.line(D.pen_pose(a[0], a[1], z_up, self.c), P.PEN_UP_SPEED)
                self.robot.line(D.pen_pose(a[0], a[1], z, self.c), P.PEN_PLUNGE_SPEED)
                self.robot.line(D.pen_pose(b[0], b[1], z, self.c), P.PEN_DRAW_SPEED)
                self.robot.line(D.pen_pose(b[0], b[1], z_up, self.c), P.PEN_PLUNGE_SPEED)
            e = ds[-1][1]
            self.robot.line(D.pen_pose(e[0], e[1], z_hi, self.c), P.PEN_UP_SPEED)
            self.note('ladder at u,v (%.0f, %.0f) done' % tuple(lad['uv']))
        cur = self.robot.current_pose()
        self.robot.line(cur[:2] + [P.TRAVEL_Z] + cur[3:], P.PEN_UP_SPEED)

    @staticmethod
    def _ladder_json(plan):
        return {'step': plan[0]['step'] if plan else P.LADDER_STEP, 'low': plan[0]['low'] if plan else P.LADDER_LOW,
                'dash_mm': P.LADDER_DASH_MM, 'pitch_mm': P.LADDER_DASH_MM + P.LADDER_GAP_MM,
                'spots': [{'uv': lad['uv'], 'step': lad['step'], 'dashes': [[list(map(float, a)), list(map(float, b)), float(z)]
                                                        for a, b, z in lad['dashes']]} for lad in plan]}

    # cells for the tilt experiment: 2 rows x 8 columns of 35 mm, below the cross
    TILT_CELLS = [(22.5 + 35.0 * k, v) for v in (65.0, 25.0) for k in range(8)]

    def _nib_dz(self, tilt, dd):
        path = P.data_path('nib_cal.json')
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            for e in json.load(f)['entries']:
                if abs(e['tilt'] - tilt) < 0.01 and abs((e['dir_rel_nib'] - dd + 180) % 360 - 180) < 0.01:
                    return e['dz']
        return None

    def lift(self):
        self.started = True
        cur = self.robot.current_pose()
        self.robot.line(cur[:2] + [cur[2] + P.PEN_SAFE_DZ] + cur[3:], P.PEN_PLUNGE_SPEED)
        self.note('lifted to %s' % fmt_pose(self.robot.current_pose()))

    # -- pen tip as the robot TCP ----------------------------------------------------
    def _set_tcp(self, tip, timeout_s=10.0):
        """Robot TCP = pen tip (PEN_TIP_L along the flange Z) or the flange
        (NOTOOL); waits until /feedback_states shows it (it lags ~1 s)."""
        from . import toolmodel as T
        self.robot.script('ChangeTCP(0,0,%.3f,0,0,0)' % P.PEN_TIP_L if tip else 'ChangeTCP("NOTOOL")')
        end = time.monotonic() + timeout_s
        while True:
            self.robot.spin(0.05)
            p, f = np.array(self.robot.current_pose()), np.array(self.robot.current_flange())
            want = f[:3] + (T.euler_to_R(*f[3:]) @ np.array([0.0, 0.0, P.PEN_TIP_L]) if tip else 0.0)
            if (np.linalg.norm(p[:3] - want) < 0.5
                    and max(angle_err(a, b) for a, b in zip(p[3:], f[3:])) < 0.1):
                self.note('robot TCP = %s' % ('pen tip (%.1f mm along the flange Z)' % P.PEN_TIP_L if tip
                                              else 'flange (NOTOOL)'))
                return
            if time.monotonic() > end:
                raise RobotError('TCP change to %s not confirmed after %.0f s (tool %s, flange %s)'
                                 % ('tip' if tip else 'NOTOOL', timeout_s, fmt_pose(p), fmt_pose(f)))

    # -- strokes with a turning nib (layout, pen nibfit_turns) --------------------------
    def tilt_cal(self):
        return self.width_cal(compare_tilts=True)

    def width_cal(self, compare_tilts=False):
        """Measure the tilted chisel at the two principal orientations."""
        import tempfile
        import cv2
        from . import markertest, markerfit, vision
        paper = self.paper()
        size = paper.width, paper.height
        angles = P.TILT_TEST_ANGLES if compare_tilts else (P.BROAD_TILT,)
        name = 'tilt_cal' if compare_tilts else 'width_cal'
        height = 40 * len(angles)
        if size[1] < height:
            raise RobotError('Not enough space for the calibration strokes')
        card = []
        for i, angle in enumerate(angles):
            if self._nib_dz(angle, P.BROAD_LEAN) is None:
                raise RobotError('Missing nib height correction for %.0f degrees' % angle)
            for line in markertest.width_card(size):
                line['pts'][:, 1] += height / 2 - 20 - 40 * i
                line['tilt'] = angle
                card.append(line)
        if isinstance(self.robot, DryRobot):
            return self.turn(card, name, {'card': None})
        self.ask('photograph the sheet and draw %d lines in a clear area, preferring a corner?' % len(card))
        cam = vision.Camera()
        pose = self._photo_pose()

        def capture():
            raw, reached = self._take_photo(pose)
            return markerfit._paper_raster(cam.undistort(raw), reached, paper, size)

        before, valid = capture()
        last_error = None
        for area in markerfit.clear_test_areas(before, valid, height):
            rows, cols = area
            u = (cols.start + cols.stop) / (2 * markerfit.R)
            v = size[1] - (rows.start + rows.stop) / (2 * markerfit.R)
            shift = np.array([u, v]) - np.asarray(size) / 2
            candidate = [dict(line, pts=line['pts'] + shift) for line in card]
            try:
                self.turn(candidate, name, check_only=True)
            except RobotError as exc:
                last_error = exc
                continue
            card = candidate
            self.note('Calibration area centred at u %.1f, v %.1f mm' % (u, v))
            break
        else:
            if last_error:
                raise RobotError('Cannot plan calibration in any clear area: %s' % last_error)
            raise RobotError('Need a clear, visible 48 x %d mm area anywhere on the sheet' % height)
        # Never retry a physical drawing if execution or measurement fails.
        self.turn(card, name, {'card': None})
        after, valid = capture()
        if not valid[area].all():
            raise RobotError('Camera lost sight of the width test')
        ink = np.maximum(after - before, 0)
        if getattr(self, 'run_dir', None):
            np.save(os.path.join(self.run_dir, 'new_ink.npy'), ink.astype(np.float32))
        readings, skipped = [], []
        for i, angle in enumerate(angles):
            # A tilt whose pair cannot be read is skipped, not fatal: the other tilt
            # may still be good (quick-cal does the same).
            try:
                pair = markerfit.measure_widths(ink, card[2*i:2*i+2], size)
            except (ValueError, cv2.error) as exc:
                if not compare_tilts:
                    raise
                self.note('Tilt %.0f deg skipped: %s' % (angle, exc))
                skipped.append(angle)
                continue
            readings.append(dict(pair, tilt=angle))
            self.note('Tilt %.0f deg: thin %.2f mm, broad %.2f mm' %
                      (angle, pair['w_thin'], pair['w_thick']))
        if not readings:
            raise RobotError('No tilt gave a clear thin and broad pair. Check pen height and nib orientation.')
        widths = dict(markerfit.pick_tilt(readings, P.BROAD_TILT))
        # Keep quick-cal's measured wrist contacts. brush.contact falls back to
        # nib_cal.json for a tilt without a row, so keeping them is always safe.
        model = brush.load()
        if model:
            widths['brush'] = model
        path = P.data_path('pen_width.json')
        with tempfile.NamedTemporaryFile('w', dir=os.path.dirname(path), delete=False) as f:
            json.dump(widths, f, allow_nan=False)
        os.replace(f.name, path)
        if compare_tilts:
            self.note('Pen tilt saved: %.0f deg (%.2f mm broad)%s' % (
                widths['tilt'], widths['w_thick'],
                '; %s deg could not be measured' % ', '.join('%.0f' % a for a in skipped) if skipped else ''))
        self.note('Pen widths saved: thin %.2f mm, broad %.2f mm' % (widths['w_thin'], widths['w_thick']))

    def markertest(self):
        """See the module doc (MODE markertest)."""
        from . import markertest as MT
        self.turn(pieces=MT.card(), name='markertest', extra={'card': None})

    def quick_cal(self):
        from .quickcal import run
        run(self, isinstance(self.robot, DryRobot))

    def position_cal(self):
        """Compare broad and thin strokes to local upright crosses at 24 wrist angles."""
        import tempfile
        from . import markerfit, markertest
        paper = self.paper()
        yaw = math.degrees(math.atan2(paper.ex[1], paper.ex[0]))
        for shift in (45, 30, 60, 15, 0):
            card = markertest.lean_card(yaw)
            for pc in card:
                pc['pts'][:, 0] += shift
            points = np.vstack([pc['pts'] for pc in card])
            if (points < 5).any() or (points > [paper.width - 5, paper.height - 5]).any():
                continue
            try:
                self.turn(card, 'position', {'card': None}, check_only=True)
                break
            except RobotError:
                continue
        else:
            raise RobotError('No reachable placement for the position test. Reposition the blank sheet.')
        self.turn(card, 'position', {'card': None})
        if isinstance(self.robot, DryRobot):
            return
        test_dir = self.run_dir
        self.photo()
        result = markerfit.fit_lean(test_dir, self.run_dir, plot=False)
        correction = markerfit.validated_correction(result, P.BROAD_TILT)
        correction.update(time=time.strftime('%Y-%m-%d %H:%M:%S'), source=test_dir)
        path = P.data_path(P.TILT_CORRECTION_FILE)
        with tempfile.NamedTemporaryFile('w', dir=os.path.dirname(path), delete=False) as f:
            json.dump(correction, f, indent=1, allow_nan=False)
        os.replace(f.name, path)
        self.note('Pen position saved. Fit residual %.2f mm' % correction['fit_resid_mm'])

    def leantest(self):
        """See the module doc (MODE leantest)."""
        from . import markertest as MT
        paper = self.paper()
        yaw = math.degrees(math.atan2(paper.ex[1], paper.ex[0]))
        self.turn(pieces=MT.lean_card(yaw), name='leantest', extra={'card': None})

    def turn(self, pieces=None, name=None, extra=None, plan_only=False, check_only=False, sheet=None, brush_model=None):
        """See the module doc (MODE turn). pieces: strokes to draw instead of the layout's
        ({'pts' uv mm, 'nibs' paper deg, optional 'speed' mm/s, 'press' mm, 'pause_s' before
        it with the pen up, 'slow_start'}); extra: more for plan.json ('card': the pieces)."""
        from . import fonts as F
        from . import toolmodel as T
        o = self.opts
        if pieces is None:
            if not (o.src or '').startswith('layout:'):
                raise RobotError('turn needs layout:NAME')
            lay = F.load_layout(o.src[7:])
            pen = lay.get('pen', {})
            if not pen.get('nibfit_turns'):
                raise RobotError('layout %s: pen has no nibfit_turns' % o.src)
            name = 'turn_' + os.path.basename(o.src[7:])
        src = o.src if name is None or name.startswith('turn_') else name
        paper = sheet if sheet is not None else self.paper()
        tilt, lean = P.BROAD_TILT, P.BROAD_LEAN
        upright_only = pieces is None and paper.d.get('upright_only')
        if brush_model is None:
            brush_model = {} if upright_only else brush.load()
        # Each tilted stroke checks its own calibration below. Upright strokes
        # only use the surface map, even if the old nib file is missing.
        dz = None if upright_only else self._nib_dz(tilt, lean)
        press = P.BROAD_PRESS_MM if o.press is None else o.press
        off = o.hover if o.hover is not None else (dz - press if dz is not None else None)
        yaw = math.degrees(math.atan2(paper.ex[1], paper.ex[0]))        # paper u axis in base
        vmax = o.speed or P.TURN_MAX_SPEED

        def pose_at(uv, c, h, tl=None):
            tl = tilt if tl is None else tl
            x, y = paper.to_base(uv)
            ps = T.tcp_pose([x, y, paper.surface_z(x, y) + h], T.tilted_R(tl, c + lean, c))
            sh = D.tilt_shift(ps[5], tl)
            ps = [ps[0] - sh[0], ps[1] - sh[1]] + ps[2:]
            ok, why = task.reachable(ps[0], ps[1])
            if not ok or ps[2] < P.Z_MIN:
                raise RobotError('u,v %.0f, %.0f C %.0f: flange (%.0f, %.0f, %.0f) %s'
                                 % (uv[0], uv[1], c, ps[0], ps[1], ps[2], why or 'below Z_MIN'))
            return ps

        def at_tip(ps):
            R = T.euler_to_R(*ps[3:])
            return list(np.asarray(ps[:3]) + R @ np.array([0.0, 0.0, P.PEN_TIP_L])) + list(ps[3:])

        def travel(uv0, c0, uv1, c1, h, tl=None):
            """In the air h over the paper from (uv0, c0) to (uv1, c1), turning <= 60 deg per Line."""
            m_ = max(1, int(math.ceil(abs(c1 - c0) / 60.0)))
            return [(at_tip(pose_at(uv0 + (uv1 - uv0) * j / m_, c0 + (c1 - c0) * j / m_, h, tl)), P.PEN_UP_SPEED, 0)
                    for j in range(1, m_ + 1)]

        lettering = pieces is None
        if pieces is None:
            pieces = []
            for it in lay.get('items', []):
                if F.is_faithful(it):
                    pieces += [pc for pc in F.item_faithful(it, pen)['pieces'] if len(pc['pts'])]
                elif it.get('style') == 'centerline':                   # the naive way: centre lines, pen vertical
                    pieces += [dict(pc, tilt=0.0) for pc in _hairline_pieces(F.item_strokes(it))]
        if lettering and paper.d.get('upright_only'):
            self.note('Upright lettering using verified corner heights')
            pieces = [dict(piece, tilt=0., c=None) for piece in pieces]
            brush_model = {}
        if not pieces:
            raise RobotError('nothing to draw')
        moves, segs, c_prev, uv_prev, est, n_lines, turned = [], [], P.PEN_C, None, 0.0, 0, 0.0
        arc_via = {}
        breaks, stroke_c = [], []                                      # (index in moves, pause s before it); C per point
        t_prev = 0.0                                                   # approach() leaves the pen vertical
        for i, pc in enumerate(pieces):
            # optional per piece: 'tilt' (0: the pen vertical, C = PEN_C) and 'c' (force this C, no twin choice)
            tl_i = tilt if pc.get('tilt') is None else float(pc['tilt'])
            if tl_i == 0.0:
                press_v = P.PEN_PRESS_MM if pc.get('press') is None else min(float(pc['press']), P.PEN_PRESS_MAX_MM)
                off_i = off if o.hover is not None else -(press_v + paper.press_extra)
            else:
                dz_i = dz if tl_i == tilt else self._nib_dz(tl_i, lean)
                if dz_i is None or not math.isfinite(dz_i):
                    raise RobotError('Missing nib height correction for %.0f degrees' % tl_i)
                press_i = press if pc.get('press') is None else float(pc['press'])
                off_i = o.hover if o.hover is not None else dz_i - press_i
            v_base = float(pc.get('speed') or P.PEN_DRAW_SPEED)
            uv = np.asarray(pc['pts'], float)
            nibs = np.asarray(pc['nibs'] if 'nibs' in pc else [pc['nib']] * len(uv), float)
            ramp = pc.get('height_ramp')
            if ramp is not None:
                if (not tl_i or len(uv) != 2 or not np.allclose(
                        ramp, brush.ramp(dz_i, pc.get('probe_attempt', 0)))):
                    raise RobotError('Invalid brush probe')
                direction = uv[1] - uv[0]
                gradient = direction * ((ramp[1] - ramp[0]) / (direction @ direction))

            def down(pos, c):
                height = off_i
                if tl_i and o.hover is None:
                    if ramp is not None:
                        height = ramp[0] + (pos - uv[0]) @ gradient
                    else:
                        height = brush.contact(brush_model, tl_i, c, dz_i) - press_i
                        if brush_model and height < dz_i - P.PEN_PRESS_MAX_MM - 1e-6:
                            raise RobotError('Brush pressure exceeds calibrated depth limit')
                    if not math.isfinite(height) or height < -P.PEN_PRESS_MAX_MM - P.TILT_TIP_MARGIN_MM:
                        raise RobotError('Tilted tip below allowed height')
                return pose_at(pos, c, height, tl_i)

            # Lines >= TURN_LINE_MM (shorter ones do not blend); corners kept
            keep, acc = [0], 0.0
            for j in range(1, len(uv)):
                acc += float(np.hypot(*(uv[j] - uv[j - 1])))
                corner = False
                if 0 < j < len(uv) - 1:
                    d1, d2 = uv[j] - uv[j - 1], uv[j + 1] - uv[j]
                    corner = abs(math.degrees(math.atan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2))) > 35.0
                if acc >= P.TURN_LINE_MM or corner or j == len(uv) - 1:
                    keep.append(j)
                    acc = 0.0
            uv, nibs = _trim_return(uv[keep], nibs[keep])
            # the felt starts dry: the first TURN_START_MM slowly (a point there if the first Line is longer)
            L0 = float(np.hypot(*(uv[1] - uv[0]))) if len(uv) > 1 else 0.0
            if pc.get('slow_start', True) and L0 > P.TURN_START_MM + 1.0:
                t_ = P.TURN_START_MM / L0
                uv = np.insert(uv, 1, uv[0] + t_ * (uv[1] - uv[0]), axis=0)
                nibs = np.insert(nibs, 1, nibs[0] + t_ * (nibs[1] - nibs[0]))
            uv, nibs = follow_surface(paper, uv, nibs)
            # nib C = paper u axis + nib; the 180 deg twin (pen leans to the other side, same mark) and
            # whole turns: the one closest to where the nib is now, keeping joint 6 within PEN_C +- 200
            base = yaw + nibs
            cands = [base + 180.0 * q for q in range(-4, 5)]
            cands = [cc for cc in cands if np.abs(cc - P.PEN_C).max() <= 200.0]
            if tl_i == 0.0 and pc.get('c') is None:
                cands = [np.full(len(uv), float(P.PEN_C))]
            elif pc.get('c') is not None:
                cands = [cc for cc in cands if abs(cc[0] - float(pc['c'])) < 1.0]
            if not cands:
                raise RobotError('stroke %d: no nib orientation within joint 6 range' % i)
            cs = None
            for cc in sorted(cands, key=lambda cc: abs(cc[0] - c_prev)):            # closest that is reachable
                try:
                    for p_, c_ in zip(uv, cc):
                        down(p_, c_)
                        pose_at(p_, c_, P.PEN_UP_DZ, tl_i)
                    cs = cc
                    break
                except RobotError as exc:
                    why = exc
            if cs is None:
                raise RobotError('stroke %d: %s' % (i, why))
            if pc.get('pause_s') and moves:
                breaks.append((len(moves), float(pc['pause_s'])))      # wait with the pen up, then go on
            if uv_prev is None or tl_i != t_prev:
                # the tilt changes (or the start, from the vertical approach): high, over the start, wound to
                # PEN_C, tilt there, then turn to the stroke's C and go down
                if uv_prev is not None:
                    moves += travel(uv_prev, c_prev, uv_prev, c_prev, P.BROAD_SAFE_DZ, t_prev)
                    moves += travel(uv_prev, c_prev, uv[0], P.PEN_C, P.BROAD_SAFE_DZ, t_prev)
                moves += travel(uv[0], P.PEN_C, uv[0], P.PEN_C, P.BROAD_SAFE_DZ, tl_i)       # tilt, high
                if abs(cs[0] - P.PEN_C) > 1e-6:
                    moves += travel(uv[0], P.PEN_C, uv[0], cs[0], P.BROAD_SAFE_DZ, tl_i)
                moves += travel(uv[0], cs[0], uv[0], cs[0], P.PEN_UP_DZ, tl_i)
            else:
                moves += travel(uv_prev, c_prev, uv[0], cs[0], P.PEN_UP_DZ, tl_i)
            moves.append((at_tip(down(uv[0], cs[0])), P.PEN_PLUNGE_SPEED, 0))
            tips = [at_tip(down(p_, c_)) for p_, c_ in zip(uv, cs)]
            run = 0.0
            lines = []
            for j in range(1, len(uv)):
                L = float(np.hypot(*(uv[j] - uv[j - 1])))
                dC = abs(cs[j] - cs[j - 1])
                # the arm turns ~TURN_DEG_PER_S_PER_MMS deg/s per commanded mm/s: fast enough for the turn
                v = min(max(vmax, v_base), max(v_base, v_base * dC / max(L, 1e-3) / P.TURN_DEG_PER_S_PER_MMS))
                if pc.get('slow_start', True) and run < P.TURN_START_MM - 1e-6:
                    v = min(v, P.TURN_START_SPEED)                 # the stroke's start: let the ink flow
                run += L
                corner = j < len(uv) - 1 and np.hypot(*(uv[j + 1] - uv[j])) > 0 and abs(math.degrees(math.atan2(
                    *(lambda d1, d2: (d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2))(uv[j] - uv[j - 1], uv[j + 1] - uv[j])))) > 35.0
                # Check the actual tip segments after resampling and slow-start insertion.
                blend = 0 if corner else D._blend_at(tips, j)
                lines.append((tips[j], v, blend))
                est += max(L / v, dC / (P.TURN_DEG_PER_S_PER_MMS * v))
                turned += dC
                n_lines += 1
            def allowed(start, samples):
                # At fixed inclination the tip-to-flange vector is constant.
                delta = np.asarray(tips[start][:2]) - paper.to_base(uv[start])
                for xyz in samples:
                    pos = paper.to_paper(xyz[:2] - delta)
                    if not (0 <= pos[0] <= paper.width and 0 <= pos[1] <= paper.height):
                        return False
                    try:
                        nominal = at_tip(down(pos, cs[start]))
                    except RobotError:
                        return False
                    if abs(nominal[2] - xyz[2]) > 0.05:
                        return False
                return True

            # Keep the original sampled lettering path. The controller stopped
            # at the first compressed Circle in the NTUCSIE job.
            if lettering or (extra and 'card' in extra):
                path = np.array([t_[:3] for t_ in tips])
            else:
                original_time = sum(math.dist(tips[j][:3], tips[j+1][:3])/v for j, (_, v, _) in enumerate(lines))
                lines, via, path = curves.compress(tips, lines, allowed)
                if via and len(via) == len(lines):
                    path_length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                    est += max(0, path_length/min(v for _, v, _ in lines) - original_time)
                arc_via.update({len(moves) + k: pt for k, pt in via.items()})
            moves.extend(lines)
            segs.append(path)
            stroke_c.append([float(c_) for c_ in cs])
            moves.append((at_tip(pose_at(uv[-1], cs[-1], P.PEN_UP_DZ, tl_i)), P.PEN_PLUNGE_SPEED, 0))
            c_prev, uv_prev, t_prev = float(cs[-1]), uv[-1], tl_i
        moves += travel(uv_prev, c_prev, uv_prev, c_prev, P.BROAD_SAFE_DZ, t_prev)
        moves += travel(uv_prev, c_prev, uv_prev, P.PEN_C, P.BROAD_SAFE_DZ, t_prev)             # wind back
        allc = np.array([mv[0][5] for mv in moves])
        first_vertical = pose_at(pieces[0]['pts'][0], P.PEN_C, P.BROAD_SAFE_DZ, 0.0)
        if check_only:
            return
        self.make_dir(name)
        self.note('%d native circular arcs' % len(arc_via))
        plan = {'src': src, 'tip_over_paper': off, 'arc_via': arc_via, 'moves': moves, 'strokes': [sg.tolist() for sg in segs],
                'breaks': breaks, 'paper': paper.d, 'stroke_c': stroke_c}
        if brush_model:
            plan['brush'] = brush_model
        tc_path = P.data_path(P.TILT_CORRECTION_FILE)
        if os.path.isfile(tc_path):                                   # the landing correction these moves include
            with open(tc_path) as f:
                saved = json.load(f)
                if abs(saved.get('tilt', tilt) - tilt) < 1e-6:
                    plan['tilt_correction'] = saved
        if extra and 'card' in extra:
            plan['card'] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in pc.items()} for pc in pieces]
        with open(os.path.join(self.run_dir, 'plan.json'), 'w') as f:
            json.dump(plan, f)
        est += sum(b for _, b in breaks)
        if any('height_ramp' in pc for pc in pieces):
            contact_note = 'measuring contact on height ramps'
        elif dz is None:
            contact_note = 'using per-stroke height settings'
        elif brush_model:
            contact_note = 'wrist-dependent contact, press %.2f mm' % press
        else:
            contact_note = 'on the paper (height correction %+.2f, press %.2f)' % (dz, press)
        self.note('%s: %d strokes, %d source segments, nib turns %.0f deg while drawing; pen-down ~%.0f s (+ travel%s); '
                  'tip %s' % (src, len(pieces), n_lines, turned, est,
                              ', %d pauses' % len(breaks) if breaks else '',
                              'HOVERING %.1f mm above the paper' % off if o.hover is not None
                              else contact_note))
        if isinstance(self.robot, DryRobot) or plan_only:
            self.note('dry run: planned only' if not plan_only else 'planned only (--plan-only): nothing drawn')
            return
        self.ask('draw it (robot TCP moved to the pen tip)?')
        self.started = True
        tx, ty = T.tip_from_tcp(first_vertical)[:2]
        self.approach(paper, tx, ty)                       # vertical (C = PEN_C), PEN_SAFE_DZ above the start
        track, err = [], None
        self._set_tcp(True)
        try:
            k = 100.0 / max(1, getattr(self.robot.fb, 'project_speed', 100))
            end = time.monotonic() + k * (3 * est + 6.0 * len(pieces) + 120.0)
            t_start, said = time.monotonic(), 0.0

            def wait(t_until=None, t_sent=None):
                nonlocal said
                while (self.robot._tag_done.get(9, 0.0) <= t_sent) if t_until is None else time.monotonic() < t_until:
                    self.robot.spin(0.02)
                    self.robot.check_status()
                    f_ = self.robot.current_flange()
                    # columns: t, tip x y z, C, then joints 1-6 (deg) to diagnose controller stops
                    jt_ = (list(self.robot.current_joints_deg()) + [math.nan] * 6)[:6]
                    track.append([time.monotonic()] + list(T.tip_from_tcp(f_) - np.array([0, 0, P.PEN_TIP_L])) + [f_[5]] + jt_)
                    if time.monotonic() - t_start > said + 15.0:
                        said += 15.0
                        self.note('... %.0f s' % said)
                    if time.monotonic() > end:
                        raise RobotError('not finished in time (now %s)' % fmt_pose(self.robot.current_pose()))
            cuts = [0] + [b for b, _ in breaks] + [len(moves)]
            for n_, (a_, b_) in enumerate(zip(cuts[:-1], cuts[1:])):
                if n_:                                                     # a pause with the pen up
                    self.note('pause %.0f s (pen up)' % breaks[n_ - 1][1])
                    wait(t_until=time.monotonic() + breaks[n_ - 1][1])
                for i in range(a_, b_, P.PEN_LINES_PER_SCRIPT):
                    commands = []
                    for index in range(i, min(b_, i + P.PEN_LINES_PER_SCRIPT)):
                        p_, v_, bl_ = moves[index]
                        if index in arc_via:
                            commands.append(circle_script(arc_via[index], p_, v_, P.PEN_ACCEL_MS))
                        else:
                            commands.append(line_script(p_, v_, P.PEN_ACCEL_MS, bl_))
                    self.robot.script('\r\n'.join(commands))
                wait(t_sent=self.robot.queue_tag(9))
        except BaseException as exc:
            err = exc
            self.robot.stop()
        finally:
            self._set_tcp(False)  # restore the flange even if the diagnostic disk is full
            try:
                np.save(os.path.join(self.run_dir, 'tip_track.npy'), np.array(track))
            except OSError as exc:
                self.note('Could not save diagnostic tip track: %s' % exc)
        if err is not None:
            raise err
        self.note('done in %.0f s' % (track[-1][0] - track[0][0] if track else 0.0))
        self.leave(paper)
        tr = np.array(track)
        if len(tr):                                        # real tip (flange feedback) vs the planned strokes
            zc = np.mean([sg[:, 2].mean() for sg in segs])
            q = tr[np.abs(tr[:, 3] - zc) < 0.3]
            if len(q):
                a_ = np.vstack([sg[:-1, :2] for sg in segs if len(sg) > 1])
                ab = np.vstack([np.diff(sg[:, :2], axis=0) for sg in segs if len(sg) > 1])
                dev = np.array([np.min(np.hypot(*(a_ + ab * np.clip(((x - a_) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)[:, None] - x).T))
                                for x in q[:, 1:3]])
                self.note('tip vs the planned strokes (%d samples at drawing height): p99 %.2f, max %.2f mm'
                          % (len(q), np.percentile(dev, 99), dev.max()))

    def where(self):
        cur = self.robot.current_pose()
        self.note('tool pose  X Y Z A B C = %s' % fmt_pose(cur))
        p = D.Paper.load()
        if p is not None:
            uv = p.to_paper(cur[:2])
            self.note('paper u,v = %.1f, %.1f mm; %.2f mm above the touched surface'
                      % (uv[0], uv[1], cur[2] - p.surface_z(cur[0], cur[1])))

    def touch(self):
        """Calibrate the surface height from the pen tip touching the paper at the
        current arm pose (no motion). See the module doc (MODE touch)."""
        import shutil
        from . import toolmodel as T
        cur = self.robot.current_pose()
        tip = [float(v) for v in T.tip_from_tcp(cur)]   # vertical-equivalent tip (x, y, z)
        paper = self.paper()
        uv = paper.to_paper(np.array(tip[:2]))
        z0 = float(paper.surface_z(tip[0], tip[1]))
        if abs(tip[2] - z0) > P.TOUCH_MAX_DZ_MM:
            raise RobotError('the pen tip is %.1f mm %s the stored surface (Z %.1f vs %.1f at paper u,v %.0f, %.0f): '
                             'not touching the paper - nothing recorded (limit %.0f mm)'
                             % (abs(tip[2] - z0), 'above' if tip[2] > z0 else 'below', tip[2], z0, uv[0], uv[1],
                                P.TOUCH_MAX_DZ_MM))
        path = P.data_path('touch_points.json')
        with open(P.data_path(PAPER_FILE)) as f:
            dpj = json.load(f)
        tp = {}
        if os.path.isfile(path) and not self.opts.reset:
            with open(path) as f:
                tp = json.load(f)
            if not np.allclose(tp.get('written_plane', [np.nan] * 3), dpj['plane'], atol=1e-9):
                self.note('the surface was calibrated another way since the last touch: new set of touches')
                tp = {}
        pts = tp.get('points', [])
        base_plane = list(tp.get('base_plane') or dpj['plane'])   # the surface before this set's first touch
        pts.append({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'pose': [float(v) for v in cur], 'tip': tip,
                    'uv': [float(v) for v in uv], 'stored_z': z0})
        self.note('touch %d: tip (%.1f, %.1f, %.2f), paper u,v (%.0f, %.0f); the stored surface there is %.2f -> '
                  'paper %+.2f mm from it' % (len(pts), tip[0], tip[1], tip[2], uv[0], uv[1], z0, tip[2] - z0))
        if abs(cur[4]) > 0.5 or abs(abs(cur[3]) - 180.0) > 0.5:
            self.note('pen not vertical (A %.1f, B %.1f): the tip position comes from the pen model (PEN_TIP_L %.1f)'
                      % (cur[3], cur[4], P.PEN_TIP_L))
        xyz = np.array([q['tip'] for q in pts])
        # compare with the surface from before this set (earlier touches already moved the stored one)
        corr = np.array([paper.surface_z(x, y) - (dpj['plane'][0] * x + dpj['plane'][1] * y + dpj['plane'][2])
                         for x, y, _ in xyz])                     # bend of the stored survey
        dz = xyz[:, 2] - (base_plane[0] * xyz[:, 0] + base_plane[1] * xyz[:, 1] + base_plane[2]) - corr
        area = 0.0
        if len(pts) >= 3:
            import itertools
            area = max(abs(np.cross(xyz[b, :2] - xyz[a, :2], xyz[c, :2] - xyz[a, :2])) / 2
                       for a, b, c in itertools.combinations(range(len(pts)), 3))
        if area >= P.TOUCH_MIN_AREA_MM2:
            plane, rp = D.surface_model(xyz.tolist())
            spts = rp.tolist()
            res = rp[:, 2]
            how = ('new plane through %d touches: tilt %.2f deg, residuals %s mm'
                   % (len(pts), math.degrees(math.atan(math.hypot(plane[0], plane[1]))),
                      ', '.join('%+.2f' % r for r in res)))
        else:
            shift = float(dz.mean())
            plane = [base_plane[0], base_plane[1], base_plane[2] + shift]
            spts = dpj.get('surface_pts')
            how = ('stored surface shape kept, height moved %+.2f mm (%s)'
                   % (shift, ', '.join('%+.2f' % v for v in dz))
                   + ('; touches disagree by %.2f mm' % np.ptp(dz) if len(pts) > 1 else '')
                   + ('' if len(pts) < 3 else '; touches too close together for a plane (spread them out)'))
        for fn in (PAPER_FILE, 'surface.json'):
            src = P.data_path(fn)
            if os.path.isfile(src):
                shutil.copy(src, src + '.before_touch')
        dpj.update(plane=plane, flat_z=None, surface_pts=spts,
                   surface_note='touch: %s (%s)' % (how, time.strftime('%Y-%m-%d %H:%M')))
        with open(P.data_path(PAPER_FILE), 'w') as f:
            json.dump(dpj, f, indent=1)
        sf = P.data_path('surface.json')
        old = {}
        if os.path.isfile(sf):
            with open(sf) as f:
                old = json.load(f)
        new = dict(old, plane=plane, surface_pts=spts, time=time.strftime('%Y-%m-%d %H:%M:%S'),
                   note='touch calibration %s: %s' % (time.strftime('%Y-%m-%d %H:%M'), how),
                   touch_points=[q['tip'] for q in pts],
                   previous={k: old[k] for k in ('plane', 'note') if k in old})
        with open(sf, 'w') as f:
            json.dump(new, f, indent=1)
        with open(path, 'w') as f:
            json.dump({'base_plane': base_plane, 'written_plane': plane, 'points': pts}, f, indent=1)
        self.note('TOUCH CALIBRATION: %s; wrote paper.json and surface.json (old ones: *.before_touch); '
                  'drawings press %.2f mm' % (how, P.PEN_PRESS_MM + float(dpj.get('press_extra', 0.0))))

    def fit(self):
        path = P.data_path(POINTS_FILE)
        if not os.path.isfile(path):
            raise RobotError('no data/%s: record touches with `draw jog` first' % POINTS_FILE)
        with open(path) as f:
            pts = json.load(f)['points']
        d = D.fit_paper(pts, self.c, flat_z=P.PEN_SURFACE_Z)
        low = [k for k, v in pts.items() if v[2] < P.PEN_SURFACE_Z - 0.5]
        if low:
            raise RobotError('points %s are more than 0.5 mm below the surface Z %.2f: recorded while '
                             'pressing into the paper? re-record them hovering' % (low, P.PEN_SURFACE_Z))
        lines, warn = D.paper_report(d)
        for s in lines:
            self.note(s)
        for s in warn:
            self.note('WARNING: ' + s)
        out = P.data_path(PAPER_FILE)
        if os.path.isfile(out):
            os.replace(out, out + '.bak')
        with open(out, 'w') as f:
            json.dump(d, f, indent=1)
        self.note('wrote %s%s' % (out, ' (old one kept as .bak)' if os.path.isfile(out + '.bak') else ''))

    # -- interactive jog -------------------------------------------------------------
    JOG_HELP = """commands (base frame, mm):
  x+5  y-2  z-0.5     relative step (max %.0f mm); Enter repeats the last step
  hover [mm]          go straight down/up to mm above the flat surface (default %.0f)
  up [mm]             straight up (default 10)
  rec NAME            record the current pose: o, x, y = sheet corners, hovering over them
  go NAME [dz]        go to dz mm (default 5) above a recorded point
  goto X Y Z          absolute (rises first, then over, then down)
  list | del NAME | where | fit | help | q
Pen orientation is kept at A,B,C = %.0f, %.0f, %.1f. Never goes below %.1f mm above
the flat surface (PEN_SURFACE_Z %.2f).""" % (P.PEN_JOG_MAX_MM, P.PEN_JOG_HOVER_MM, P.PEN_A, P.PEN_B, P.PEN_C,
                                          P.PEN_JOG_HOVER_MIN_MM, P.PEN_SURFACE_Z)

    def _load_points(self):
        path = P.data_path(POINTS_FILE)
        if os.path.isfile(path):
            with open(path) as f:
                return json.load(f).get('points', {})
        return {}

    def _save_points(self, pts):
        with open(P.data_path(POINTS_FILE), 'w') as f:
            json.dump({'note': 'TCP poses with the pen tip touching the paper (draw jog)',
                       'points': pts}, f, indent=1)

    def _jog_to(self, pose, paper):
        cur = self.robot.current_pose()
        step = math.dist(cur[:3], pose[:3])
        if step > P.PEN_JOG_MAX_MM + 1e-6:
            raise RobotError('step %.1f mm > PEN_JOG_MAX_MM %.0f' % (step, P.PEN_JOG_MAX_MM))
        floor = P.PEN_SURFACE_Z + P.PEN_JOG_HOVER_MIN_MM
        if pose[2] < floor - 1e-6:
            raise RobotError('Z %.2f is below %.2f (%.1f mm above the flat surface at %.2f): jog only '
                             'hovers' % (pose[2], floor, P.PEN_JOG_HOVER_MIN_MM, P.PEN_SURFACE_Z))
        if paper is not None and pose[2] < paper.surface_z(pose[0], pose[1]) - P.PEN_PRESS_MAX_MM:
            raise RobotError('that is more than %.1f mm below the paper in data/%s (delete it if the '
                             'sheet moved)' % (P.PEN_PRESS_MAX_MM, PAPER_FILE))
        down = pose[2] < cur[2] - 0.05
        self.started = True
        self.robot.line(pose, P.PEN_JOG_DOWN_SPEED if down else P.PEN_JOG_SPEED)

    def _path_to(self, target, paper):
        """Up, over, down - each leg in jog-sized pieces."""
        cur = self.robot.current_pose()
        hi = max(cur[2], target[2])
        legs = [cur[:2] + [hi], target[:2] + [hi], target[:3]]
        for leg in legs:
            now = self.robot.current_pose()
            d = math.dist(now[:3], leg)
            n = max(1, math.ceil(d / P.PEN_JOG_MAX_MM))
            for k in range(1, n + 1):
                p = [now[i] + (leg[i] - now[i]) * k / n for i in range(3)]
                self._jog_to(D.pen_pose(*p, self.c), paper)

    def jog(self):
        if not sys.stdin.isatty() and not self.opts.dry_run:
            raise RobotError('jog is interactive: run it in your own terminal')
        paper = D.Paper.load()
        pts = self._load_points()
        cur = self.robot.current_pose()
        pen = [P.PEN_A, P.PEN_B, self.c]
        if max(angle_err(a, b) for a, b in zip(cur[3:], pen)) > 0.3:
            self.ask('tool is at A,B,C = %.1f, %.1f, %.1f; rotate to the pen orientation %s '
                     '(rises to Z>=%.0f first)?' % (*cur[3:], fmt_pose(pen), P.TRAVEL_Z))
            self.started = True
            if cur[2] < P.TRAVEL_Z:
                self.robot.move(cur[:2] + [P.TRAVEL_Z] + cur[3:], True, P.SPEED_SLOW)
            self.robot.move(D.pen_pose(cur[0], cur[1], max(cur[2], P.TRAVEL_Z), self.c), False,
                            P.SPEED_SLOW)
        print(self.JOG_HELP)
        print('recorded: %s' % (', '.join(pts) or '-'))
        last = None
        while True:
            try:
                line = input('jog [%s]> ' % fmt_pose(self.robot.current_pose()[:3])).strip()
            except EOFError:
                break
            self.robot.wait(0.2)          # fresh feedback after the prompt
            if not line and last:
                line = last
            if not line:
                continue
            w = line.split()
            try:
                m = re.fullmatch(r'([xyz])\s*([-+]\s*\d*\.?\d+)', line)
                if m:
                    d = float(m.group(2).replace(' ', ''))
                    cur = self.robot.current_pose()
                    p = cur[:3]
                    p['xyz'.index(m.group(1))] += d
                    self._jog_to(D.pen_pose(*p, self.c), paper)
                    last = line
                elif w[0] == 'hover':
                    dz = float(w[1]) if len(w) > 1 else P.PEN_JOG_HOVER_MM
                    cur = self.robot.current_pose()
                    self._path_to([cur[0], cur[1], P.PEN_SURFACE_Z + max(dz, P.PEN_JOG_HOVER_MIN_MM)], paper)
                elif w[0] == 'up':
                    d = float(w[1]) if len(w) > 1 else 10.0
                    cur = self.robot.current_pose()
                    self._jog_to(D.pen_pose(cur[0], cur[1], cur[2] + abs(d), self.c), paper)
                elif w[0] == 'rec' and len(w) == 2:
                    cur = self.robot.current_pose()
                    if angle_err(cur[5], self.c) > P.PEN_C_TOL_DEG:
                        print('  C is %.2f, not %.1f: not recorded' % (cur[5], self.c))
                        continue
                    pts[w[1]] = [round(v, 3) for v in cur]
                    self._save_points(pts)
                    self.note('recorded %s = %s' % (w[1], fmt_pose(cur)))
                elif w[0] == 'go' and len(w) in (2, 3):
                    if w[1] not in pts:
                        print('  no point %r' % w[1])
                        continue
                    dz = float(w[2]) if len(w) == 3 else 5.0
                    t = pts[w[1]]
                    self._path_to([t[0], t[1], t[2] + max(dz, 0.0)], paper)
                elif w[0] == 'goto' and len(w) == 4:
                    self._path_to([float(v) for v in w[1:]], paper)
                elif w[0] == 'list':
                    for k, v in pts.items():
                        print('  %-4s %s' % (k, fmt_pose(v)))
                elif w[0] == 'del' and len(w) == 2:
                    pts.pop(w[1], None)
                    self._save_points(pts)
                elif w[0] == 'where':
                    self.where()
                elif w[0] == 'fit':
                    self.fit()
                    paper = D.Paper.load()
                elif w[0] in ('q', 'quit', 'exit'):
                    break
                else:
                    print(self.JOG_HELP)
            except (RobotError, ValueError) as exc:
                print('  refused: %s' % exc)
        print('recorded points are in data/%s; next: `draw paper`' % POINTS_FILE)


def _hairline_pieces(strokes):
    """Centre-line strokes (paper uv mm) -> turn() pieces drawn as hairlines: the nib held
    across the direction of travel everywhere (the naive baseline, no thick strokes)."""
    out = []
    for st in strokes:
        st = np.asarray(st, float)
        keep = [0]                                   # thin the pixel-dense skeleton to >= 1 mm steps
        for j in range(1, len(st)):
            if np.hypot(*(st[j] - st[keep[-1]])) >= 2.0 or j == len(st) - 1:
                keep.append(j)
        st = st[keep]
        if len(st) < 2 or np.abs(np.diff(st, axis=0)).sum() < 1.0:   # a dot: a short upright dash
            c_ = st.mean(0)
            st = np.array([c_ + (0.0, 0.75), c_ - (0.0, 0.75)])
        seg = np.degrees(np.arctan2(*np.diff(st, axis=0)[:, ::-1].T))
        seg = np.degrees(np.unwrap(np.radians(seg) * 2) / 2)          # the nib axis has no front: mod 180
        head = np.r_[seg[0], (seg[:-1] + seg[1:]) / 2, seg[-1]]
        if len(head) >= 5:                           # the skeleton jitters: smooth the nib over ~4 mm
            pad = np.r_[head[:1], head[:1], head, head[-1:], head[-1:]]
            head = np.convolve(pad, np.ones(5) / 5, mode='valid')
        a0 = 0                                       # split where the nib would turn > 180 deg (joint 6)
        for j in range(1, len(st) + 1):
            if j == len(st) or np.ptp(head[a0:j + 1]) > 180.0:
                if min(j + 1, len(st)) - a0 >= 2:
                    out.append({'pts': st[a0:j + 1 if j < len(st) else j], 'nibs': head[a0:j + 1 if j < len(st) else j] - 90.0})
                a0 = j
    return out

MODES = ('preview', 'run', 'outline', 'jog', 'paper', 'photo', 'tip-length', 'nib-cal', 'quick-cal', 'position-cal', 'tilt-cal', 'width-cal', 'autocal', 'lift',
         'where', 'touch', 'turn', 'markertest', 'leantest', 'mimic', 'copy', 'open', 'close')


def _mimic(dr):
    from .pengpt import mimic
    return mimic.run(dr)


def main(args=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=MODES)
    ap.add_argument('src', nargs='?')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--yes', action='store_true')
    ap.add_argument('--reset', action='store_true', help='touch: start a new set of touch points')
    ap.add_argument('--hover', type=float, help='(turn) draw this high above the paper (dry test), mm')
    ap.add_argument('--step', action='store_true')
    ap.add_argument('--size', type=float)
    ap.add_argument('--scale', type=float)
    ap.add_argument('--center', type=_parse_uv)
    ap.add_argument('--rotate', type=float, default=0.0)
    ap.add_argument('--keep-order', action='store_true')
    ap.add_argument('--max-strokes', type=int)
    ap.add_argument('--speed', type=float)
    ap.add_argument('--press', type=float)
    ap.add_argument('--c', type=float)
    ap.add_argument('--dz', type=float, default=5.0)
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--skip', type=int, default=0, help='(run) skip the first N strokes (resume after a stop)')
    ap.add_argument('--simple-art', action='store_true',
                    help='very simple picture: blurred outlines; heavy ones tilted pen, thin ones vertical')
    ap.add_argument('--thin-strokes-vertical', action='store_true',
                    help='(with --fixed-nib) whole thin strokes with the pen vertical, thick ones tilted')
    ap.add_argument('--thin-vertical', action='store_true',
                    help='(with --fixed-nib) tilt only for thick lines, pen vertical for thin ones')
    ap.add_argument('--fixed-nib', type=float, help='tilted pen, nib fixed along this paper direction (deg)')
    ap.add_argument('--broad', action='store_true', help='tool-aware broad strokes (tilted pen, nib along the stroke)')
    ap.add_argument('--image', help='(--dry-run) a raw photo the dry robot returns as its camera image')
    ap.add_argument('--write', action='store_true', help='(autocal offline) write paper.json from the photos')
    ap.add_argument('--inside', action='store_true',
                    help='(autocal) the bright rectangle is the surface; the A4 lies centred on it')
    ap.add_argument('--pose', type=lambda t: [float(v) for v in t.split(',')],
                    help='(autocal offline) X,Y,Z of the TCP when the photos were taken')
    ap.add_argument('--at', type=_parse_uv, help='(photo) centre the camera on base X,Y; (tip-length) where to measure')
    ap.add_argument('--photo-z', type=float, help='(photo) camera pose Z instead of the remembered one (closer = finer)')
    ap.add_argument('--brush-photo', help='(quick-cal) straight-on brush front with a 10 mm square on the left')
    ap.add_argument('--tilts', help='(nib-cal) tilt angles, deg, comma separated')
    ap.add_argument('--dirs', help='(nib-cal) lean directions relative to the nib axis, deg')
    ap.add_argument('--spots', help='(autocal) paper u,v spots separated by ;')
    ap.add_argument('--before', help='(autocal offline) photo taken before the ladders')
    ap.add_argument('--after', help='(autocal offline) photo taken after the ladders')
    ap.add_argument('--ladder-json', help='(autocal offline) ladder.json of the run')
    ap.add_argument('--ladder-n', type=int, help='(autocal) dashes per ladder (default LADDER_N)')
    ap.add_argument('--ladder-step', type=float, help='(autocal) height step between dashes, mm')
    ap.add_argument('--corners', action='store_true', help='(autocal) ladders only near the corners, none in the middle')
    ap.add_argument('--coarse-low', type=float, help='(autocal) coarse ladder starts this far below the stored surface (default AUTOCAL_COARSE_LOW)')
    ap.add_argument('--ladder-low', type=float, help='(autocal) first dash this far below the stored surface, mm')
    ap.add_argument('--no-paper', action='store_true', help='(autocal) keep paper.json, only measure the surface')
    ap.add_argument('--map-table', action='store_true', help='survey the existing sheet with one grid of fine ladders')
    ap.add_argument('--keep-map', action='store_true', help='refresh height without discarding an existing surface map')
    ap.add_argument('--flat-height', action='store_true',
                    help='(autocal) one fine ladder on the already located sheet, assume constant Z')
    ap.add_argument('--no-ladders', action='store_true', help='(autocal) only find the paper')
    ap.add_argument('--quick', action='store_true',
                    help='(autocal) new sheet on the same board: 3 ladders checked against the stored survey; '
                         'falls back to the full 3x3 survey when they disagree')
    ap.add_argument('--job', help='(photo) TMflow vision job (default PEN_VISION_JOB)')
    ap.add_argument('--seed', type=int, help='(mimic) random seed')
    ap.add_argument('--text', help='(mimic) what the robot writes in the human\'s hand ("|" = new line)')
    ap.add_argument('--written', help='(mimic) the words the human wrote (helps reading them; optional)')
    ap.add_argument('--hand', help='(mimic) use this hand fitted before (data/pengpt/hands/NAME.npy): no photo, no fit')
    ap.add_argument('--hand-name', help='(mimic) save the fitted hand under this name (default hand_<time>)')
    ap.add_argument('--plan-only', action='store_true', help='(copy) photograph and plan, do not draw')
    ap.add_argument('--copy-from', help='(copy) draw the copy planned in this run dir (no new photos)')
    ap.add_argument('--look-only', action='store_true', help='(copy) only photograph the drawing: RUN/ink.png + copy.json')
    ap.add_argument('--copy-style', choices=('line', 'chisel'), help='(copy) line: centre lines, pen vertical '
                    '(default); chisel: the turning chisel fitted to the ink')
    ap.add_argument('--sample-image', help='(mimic) photo/scan of the handwriting instead of the wrist camera')
    ap.add_argument('--sample-px-per-mm', type=float, help='(mimic) scale of --sample-image (for the x-height)')
    ap.add_argument('--sample-rotate', type=float, help='(mimic) direction the human wrote along, sheet deg '
                    '(0 = along paper u, the way the robot writes)')
    ap.add_argument('--sample-box', type=lambda t: [float(v) for v in t.split(',')],
                    help='(mimic) X0,Y0,X1,Y1 mm: the writing\'s box on the sheet canvas instead of finding it')
    ap.add_argument('--block', type=int, help='(mimic) which ink block is the human writing (1 = most ink; '
                    'numbered in canvas_blocks.png)')
    ap.add_argument('--thin', action='store_true', help='(mimic) pen vertical: thin even lines instead of the chisel')
    ap.add_argument('--fit-only', action='store_true', help='(mimic) fit the hand and save a preview; no drawing')
    opts, _ = ap.parse_known_args(sys.argv[1:] if args is None else args)
    if (opts.src or '').startswith('pengpt'):
        opts.keep_order = True                 # handwriting: write in the model's stroke order

    if opts.mode in ('preview', 'paper') \
            or (opts.mode == 'autocal' and (opts.before or opts.after)):
        robot = DryRobot()                     # never needs the robot
    elif opts.dry_run:
        robot = DryRobot(opts.image)
        robot.verbose = opts.verbose
        robot.pose_now = list(P.PHOTO_POSE)
    else:
        robot = TMRobot('pen_draw')
    dr = Drawer(robot, opts)
    code = 0
    try:
        {'preview': dr.preview, 'run': dr.run, 'outline': dr.outline, 'jog': dr.jog,
         'paper': dr.fit, 'photo': dr.photo, 'tip-length': dr.tip_length, 'nib-cal': dr.nib_cal, 'width-cal': dr.width_cal, 'tilt-cal': dr.tilt_cal, 'position-cal': dr.position_cal, 'quick-cal': dr.quick_cal, 'autocal': dr.autocal, 'lift': dr.lift, 'where': dr.where, 'touch': dr.touch, 'turn': dr.turn, 'markertest': dr.markertest, 'leantest': dr.leantest, 'copy': lambda: copydraw.run(dr), 'open': lambda: robot.gripper(False), 'close': lambda: robot.gripper(True),
         'mimic': lambda: _mimic(dr)}[opts.mode]()
    except (RobotError, RuntimeError, ValueError) as exc:
        dr.note('ABORT: %s' % exc)
        if dr.started:
            robot.stop()
            dr.note('arm stopped; if the pen is on the paper: `draw lift`')
        code = 1
    except KeyboardInterrupt:
        if dr.started:
            robot.stop()
        dr.note('interrupted: arm stopped and queue cleared; if the pen is on the paper: `draw lift`')
        code = 130
    finally:
        dr.save_log()
        robot.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
