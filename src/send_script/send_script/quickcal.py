"""One blank A4 sheet. Four height ladders, wrist probes, width lines and two XY cells."""
import json
import math
import os
import tempfile
import time

import numpy as np

from . import brush, drawing as D, markerfit as fit, markertest as mt, params as P
from .robot import ImageTimeout, RobotError


class OptionalMeasurementError(ValueError):
    """A failed read or preflight after the upright map has been validated."""


def layout(dr, paper):
    w, h = paper.width, paper.height
    if w < 245 or h < 165:
        raise RobotError('Quick calibration needs a landscape A4 drawing area.')
    spots = [(26, 19), (w-26, 19), (w-26, h-19), (26, h-19)]
    ladders = dr._ladder_plan(paper, spots, n=7, step=0.5, low=0.8)
    lines = []
    for i, tilt in enumerate(P.TILT_TEST_ANGLES):
        for line in mt.width_card((w, h)):
            line['pts'] += [w/2 - 52, 20 - 40*i]
            lines.append(dict(line, tilt=tilt))
    yaw = math.degrees(math.atan2(paper.ex[1], paper.ex[0]))
    cells = []
    for line in mt.lean_card(yaw):
        k = line['value']
        if k not in (4, 10) or line['section'] == 'prime':
            continue
        # Two perpendicular nib axes with both 180-degree twins.
        line['pts'] += np.array([66 if k == 4 else 126, h/2]) - [mt.LEAN_COLS[k % 3], mt.LEAN_ROWS[k // 3]]
        cells.append(line)
    return ladders, lines, cells


def free_strip(dr, paper, original, higher=False, used=()):
    """Keep both attempts inside the same corner, away from the other tests."""
    u, v = original['uv']
    near = v < paper.height / 2
    for margin in (19, 33, 7, 41, 26, 12, 37):
        if margin > paper.height * 0.225:
            continue
        y = margin if near else paper.height - margin
        if any(abs(y - prev) < P.AUTOCAL_LADDER_CLEAR_MM for prev in used):
            continue
        if higher and abs(y - v) < P.AUTOCAL_LADDER_CLEAR_MM:
            continue
        try:
            # The second range overlaps the first by two dashes. Never go deeper.
            candidate = dr._ladder_plan(paper, [(u, y)], n=7, step=0.5,
                                        low=-1.7 if higher else 0.8)[0]
        except RobotError:
            continue
        if dr._ladder_clear(candidate):
            return candidate
    raise RobotError('No clear reachable strip near corner (%.0f, %.0f). Use a blank sheet.' % (u, v))


def retry_high(dr, cam, paper, pose, ladders, got, after, capture, found=()):
    pending = [i for i, (kind, _) in enumerate(got) if kind in ('high', 'low', 'fail')]
    combined = list(got)
    offsets = {tuple(hit['uv']): hit['offset_xy'] for hit in found}
    used = {i: [ladders[i]['uv'][1]] for i in pending}
    for attempt in range(2):
        if not pending:
            break
        dr._set_old_ink(cam, after, pose)
        strips = []
        for i in pending:
            lad = ladders[i]
            candidate = free_strip(dr, paper, lad, higher=combined[i][0] == 'high', used=used[i])
            used[i].append(candidate['uv'][1])
            # A single dash can be too small for blob matching. Use the same
            # corner's measured offset instead of searching at zero offset.
            if tuple(lad['uv']) in offsets:
                candidate['offset_xy'] = offsets[tuple(lad['uv'])]
            strips.append(candidate)
        dr.note('Rechecking %d uncertain corner(s) on clear strips' % len(strips))
        dr._draw_ladders(paper, strips)
        new = capture()
        tag = '_corners_high' if attempt == 0 else '_corners_retry'
        retry, _, hits = dr._read_ladders(cam, after, new, pose, strips, paper, tag=tag)
        after = new
        for i, strip, result in zip(pending, strips, retry):
            for hit in hits:
                if hit['uv'] == strip['uv']:
                    offsets[tuple(ladders[i]['uv'])] = hit['offset_xy']
            if result[0] == 'high' and combined[i][0] == 'high':
                raise RobotError('Corner (%.0f, %.0f) still inked at +4.7 mm. Check pen height.' %
                                 tuple(ladders[i]['uv']))
            if result[0] in ('ok', 'high'):
                combined[i] = result
        pending = [i for i in pending if combined[i][0] != 'ok']
    if pending:
        raise RobotError('Corner (%.0f, %.0f) unreadable after two retries. Check ink and sheet.' %
                         tuple(ladders[pending[0]]['uv']))
    return combined, after


def four_corners(paper, points):
    """Fit z = a*x + b*y + c + k*u*v in the original board frame."""
    values = np.asarray(points, float)
    if values.shape != (4, 3) or not np.isfinite(values).all():
        raise RobotError('Need a clear height reading at each of the four corners.')
    xy, z = values[:, :2], values[:, 2]
    centre = paper.to_base([paper.width/2, paper.height/2])
    axes = np.array([paper.ex/(paper.width/2), paper.ey/(paper.height/2)])
    u, v = ((xy - centre) @ axes.T).T
    if len(set(zip(np.sign(u), np.sign(v)))) != 4 or min(abs(u).min(), abs(v).min()) < 0.55:
        raise RobotError('The four readings do not cover the sheet.')
    a, b, c, k = np.linalg.solve(np.c_[xy, np.ones(4), u*v], z)
    if math.hypot(a, b) > math.tan(math.radians(P.PEN_MAX_TILT_DEG)) or abs(k) > 1.0:
        raise RobotError('Corner heights disagree too much. Check the board and the pen.')
    return dict(plane=[a,b,c], corner_fit=[*centre, *axes.ravel(), k],
                surface_pts=np.c_[xy, k*u*v].tolist(), press_extra=0.0,
                note='Four corner height measurements', time=time.strftime('%Y-%m-%d %H:%M:%S'))


def fit_xy(run_dir, paper, ink, widths):
    """Register only the two position cells. Use one translation, with no scale or shear."""
    import cv2
    with open(os.path.join(run_dir, 'plan.json')) as f:
        plan = json.load(f)
    if abs(plan.get('tilt_correction', {}).get('tilt', widths['tilt']) - widths['tilt']) > 0.01:
        plan.pop('tilt_correction', None)
    pred = fit._render(plan['card'], (paper.width, paper.height), widths['w_thick'], widths['w_thin'])
    y, x = np.nonzero(pred)
    y0, y1, x0, x1 = y.min()-20, y.max()+21, x.min()-20, x.max()+21
    m = int(10 * fit.R)
    blur = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), fit.R * 0.7)
    target = blur(pred[y0:y1, x0:x1])
    observed = blur(ink[y0-m:y1+m, x0-m:x1+m])
    score = cv2.matchTemplate(observed, target, cv2.TM_CCOEFF_NORMED)
    _, cc, _, (dx, dy) = cv2.minMaxLoc(score)
    warp = np.float32([[1, 0, dx-m], [0, 1, dy-m]])
    aligned = cv2.warpAffine(ink, warp, ink.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    result = fit.fit_offsets(run_dir, plan, paper, aligned, warp, cc)
    return fit.validated_correction(result, widths['tilt'], compact=True)


def save_settings(files):
    """Stage all measurements before replacing any saved calibration."""
    staged = {}
    try:
        for name, data in files.items():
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


def run(dr, dry):
    import cv2
    from . import vision
    photo = getattr(dr.opts, 'brush_photo', None)
    try:
        front = brush.front_profile(photo) if photo else None
    except (ValueError, cv2.error) as exc:
        dr.note('Optional brush photo skipped: %s' % exc)
        front = None
    if front:
        dr.note(brush.describe(front))
    if dry:
        paper = dr.paper()
    else:
        dr.ask('locate a blank sheet and calibrate height, tilt, widths and XY on it?')
        dr.make_dir('corners')
        cam = vision.Camera()
        before, cmd, pose = dr._photo_centred(cam)
        for attempt in range(3):
            try:
                sheet, _ = dr._paper_from_photo(before, pose, write=False)
                break
            except RobotError as exc:
                # This stage only analyses a frame. Capture again without moving.
                if attempt == 2:
                    raise
                dr.note('Sheet not verified (%s). Retaking photo in place.' % exc)
                before, pose = dr._capture_here()
        paper = D.Paper(sheet)
        dr._set_old_ink(cam, before, pose)
    ladders, lines, cells = layout(dr, paper)
    model = {}
    def draw(card, name, check=False):
        # Check the exact combined path as well as each individual tilt.
        try:
            dr.turn(card, name, {'card': None}, check_only=True, sheet=paper, brush_model=model)
        except (RobotError, ValueError) as exc:
            raise OptionalMeasurementError('Cannot plan %s: %s' % (name, exc)) from exc
        if not check:
            dr.turn(card, name, {'card': None}, sheet=paper, brush_model=model)
    def xy_card(angle):
        return [dict(row, tilt=angle if row['tilt'] is None else 0.) for row in cells]
    def preflight():
        planned = []
        for angle in P.TILT_TEST_ANGLES:
            try:
                rows = brush.probes(paper, dr._nib_dz, angles=[angle])
                draw(rows, 'brush', True)
                draw([r for r in lines if r['tilt'] == angle], 'widths', True)
                draw(xy_card(angle), 'xy', True)
            except (RobotError, ValueError) as exc:
                # check_only returns before any robot command is issued.
                dr.note('Skipping %.0f deg during planning: %s' % (angle, exc))
                continue
            planned.extend(rows)
        return planned

    if dry:
        ramps = preflight()
        dr.note('One sheet planned: 4 x 7 dashes, %d wrist probes, up to %d width lines, %d position strokes'
                % (len(ramps), len(ramps)//2, len(cells) if ramps else 0))
        return
    ladders = [free_strip(dr, paper, lad) for lad in ladders]
    def capture(optional=False):
        try:
            raw, reached = dr._take_photo(cmd)
        except ImageTimeout as exc:
            if not optional:
                raise
            dr.robot.check_status()
            raise OptionalMeasurementError('Camera timed out after corner calibration.') from exc
        if math.dist(pose[:3], reached[:3]) > 0.5:
            raise RobotError('Photo position changed during calibration.')
        return raw
    def raster(raw):
        try:
            return fit._paper_raster(cam.undistort(raw), pose, paper, (paper.width, paper.height))
        except (ValueError, cv2.error) as exc:
            raise OptionalMeasurementError('Could not analyse ink: %s' % exc) from exc

    dr.note('1/4 Measuring four corners')
    dr._draw_ladders(paper, ladders)
    after = capture()
    got, _, found = dr._read_ladders(cam, before, after, pose, ladders, paper, tag='_corners')
    got, after = retry_high(dr, cam, paper, pose, ladders, got, after, capture, found)
    surface = four_corners(paper, [pt for kind, pt in got if kind == 'ok'])
    sheet.update(plane=surface['plane'], flat_z=None, surface_pts=surface['surface_pts'],
                 corner_fit=surface['corner_fit'], press_extra=0.0, surface_note=surface['note'])
    paper = D.Paper(sheet)

    def remember_pose():
        try:
            dr._save_photo_at(cmd)
        except OSError as exc:
            dr.note('Could not cache camera pose: %s' % exc)

    def upright(reason):
        # Only publish the validated four-corner map. No guessed brush settings.
        surface['upright_only'] = sheet['upright_only'] = True
        save_settings({'surface.json': surface, 'paper.json': sheet})
        remember_pose()
        dr.note('One-sheet calibration saved: upright lettering only. ' + reason)

    def changes(before, after):
        ink = np.maximum(after - before, 0)
        cv2.imwrite(os.path.join(dr.run_dir, 'new_ink.png'), np.uint8(255 * (1 - ink)))
        return ink

    def measure_tilt():
        nonlocal model
        ramps = preflight()
        if not ramps:
            raise OptionalMeasurementError('No reachable calibrated tilt.')
        dr.note('2/4 Measuring brush contact at four wrist angles per tilt')
        base, valid0 = raster(after)
        def probe_pass(card, attempt):
            nonlocal ink
            if attempt:
                dr.note('Blank probes: retry %d/%d, lowering %d by %.2f mm' %
                        (attempt, brush.MAX_RETRIES, len(card), brush.STEP))
            draw(card, 'brush_retry%d' % attempt if attempt else 'brush')
            ink, valid = raster(capture(optional=True))
            if valid0 is not None:
                valid = valid & valid0
            return changes(base, ink), valid

        ink = base
        marks, valid = probe_pass(ramps, 0)
        model = brush.fit_contacts(marks, valid, paper, ramps, dr.note, retry=probe_pass)
        if front:
            model['front'] = front
        if not model['contacts']:
            raise OptionalMeasurementError('Tilt contact incomplete after probing.')
        angles = [t for t in P.TILT_TEST_ANGLES if str(t) in model['contacts']]
        dr.note('3/4 Measuring thin and broad lines with wrist height compensation')
        card = [line for line in lines if line['tilt'] in angles]
        draw(card, 'widths')
        after_widths, _ = raster(capture(optional=True))
        new = changes(ink, after_widths)
        readings = []
        for i, angle in enumerate(angles):
            try:
                pair = fit.measure_widths(new, card[2*i:2*i+2], (paper.width, paper.height))
            except (ValueError, cv2.error) as exc:
                dr.note('Skipping %.0f deg: %s' % (angle, exc))
                continue
            readings.append(dict(pair, tilt=angle))
        if not readings:
            raise OptionalMeasurementError('No complete thin/broad pair.')
        widths = dict(fit.pick_tilt(readings, P.BROAD_TILT))
        widths['brush'] = model
        dr.note('4/4 Measuring XY at four wrist angles')
        draw(xy_card(widths['tilt']), 'xy')
        xy_ink = changes(after_widths, raster(capture(optional=True))[0])
        try:
            correction = fit_xy(dr.run_dir, paper, xy_ink, widths)
        except (ValueError, cv2.error) as exc:
            raise OptionalMeasurementError(str(exc)) from exc
        return widths, correction, len(readings)

    try:
        widths, correction, n_verified = measure_tilt()
    except OptionalMeasurementError as exc:
        return upright(str(exc))
    sheet.pop('upright_only', None)
    save_settings({'surface.json':surface, 'pen_width.json':widths, P.TILT_CORRECTION_FILE:correction,
                   'paper.json':sheet})
    remember_pose()
    dz = model['contacts'][str(widths['tilt'])]['dz_mm']
    summary = ', wrist height range %.2f mm' % (max(dz) - min(dz))
    if n_verified == 1:
        summary += ' (only one tilt verified)'
    if front:
        summary += ', ' + brush.describe(front)
    dr.note('One-sheet calibration saved: %.0f deg, thin %.2f mm, broad %.2f mm, XY residual %.2f mm' %
            (widths['tilt'], widths['w_thin'], widths['w_thick'], correction['fit_resid_mm']) + summary)
