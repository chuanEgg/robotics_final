"""Read ink ladders with the overhead (eye-in-hand) camera; fit the surface.

A ladder is a row of short dashes drawn with the pen vertical, each one
LADDER_STEP higher than the one before; the last dash that left ink gives the
height at which the pen just touches there. Here the dashes are found in a
photo taken AFTER drawing them, compared with one taken BEFORE from the same
pose: their difference (before - after) is the new ink only, so old drawings
and paper texture do not count.

The camera mapping (papercv.pixel_to_plane) can be a few mm off in absolute
position, so the dashes are not located one by one from it. Instead the ink
profile is read along a band around the expected ladder line, and the dashes
are counted from the first inked one (the deepest dash, which always inks
unless the surface is far lower than expected); only the scale of the mapping
matters for that, and the scale is good.
"""
import numpy as np

from . import params as P


def plane_to_pixel(cam, xy, photo_pose, plane_dh):
    """Inverse of papercv.pixel_to_plane: base XY on the plane -> undistorted pixels."""
    xy = np.atleast_2d(np.asarray(xy, float))
    nad = np.array(P.CAM_NADIR_XY, float)
    D = P.CAM_HEIGHT_ABOVE_TOP
    dxy = np.array(photo_pose[:2], float) - np.array(P.PHOTO_POSE[:2], float)
    dz = photo_pose[2] - P.PHOTO_POSE[2]
    k = (D + dz - plane_dh) / D
    b = nad + (xy - nad - dxy) / k
    return np.array([cam.base_to_pixel(x, y) for x, y in b], float)


def ink_difference(before_bgr, after_bgr, blur=3):
    """before - after in grey (float32, >0 where ink was added)."""
    import cv2
    g0 = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if blur:
        g0 = cv2.GaussianBlur(g0, (blur, blur), 0)
        g1 = cv2.GaussianBlur(g1, (blur, blur), 0)
    return g0 - g1


def read_ladder(diff, cam, pose, plane_dh, dashes, dash_mm, pitch_mm, band_mm=None, step_mm=0.25):
    """One ladder. dashes: [(a_xy, b_xy, z), ...] in drawing order (deepest
    first). -> dict with the inked dash count and the profile, or a reason.

    Profile: for every position along the ladder line (from 4 mm before the
    first dash to 4 mm after the last), the strongest darkening across a band
    of +-band_mm around the line."""
    import cv2
    band_mm = P.LADCAM_BAND_MM if band_mm is None else band_mm
    a0 = np.asarray(dashes[0][0], float)
    b1 = np.asarray(dashes[-1][1], float)
    u = (b1 - a0) / np.hypot(*(b1 - a0))
    nrm = np.array([-u[1], u[0]])
    total = float(np.hypot(*(b1 - a0)))
    s = np.arange(-4.0, total + 4.0 + 1e-9, step_mm)
    t = np.arange(-band_mm, band_mm + 1e-9, step_mm)
    S, Tt = np.meshgrid(s, t, indexing='ij')
    pts = a0 + S[..., None] * u + Tt[..., None] * nrm
    px = plane_to_pixel(cam, pts.reshape(-1, 2), pose, plane_dh).reshape(len(s), len(t), 2)
    sample = cv2.remap(diff, px[..., 0].astype(np.float32), px[..., 1].astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    prof = sample.max(axis=1)                          # strongest darkening across the band
    # background from the outer 1 mm on both sides of the band (plain paper), not
    # from the profile itself: a mostly inked ladder would raise its own median
    k_edge = max(1, int(round(1.0 / step_mm)))
    edge = np.concatenate([sample[:, :k_edge].ravel(), sample[:, -k_edge:].ravel()])
    base = float(np.median(edge))
    noise = float(np.median(np.abs(edge - base))) * 1.4826 + 1e-6
    # the profile is a max over the band: its background sits above the edge median
    base_max = float(np.percentile(sample[:, :k_edge].max(axis=1), 90))
    base = max(base, base_max)
    thr = max(base + P.LADCAM_K_SIGMA * noise, base + P.LADCAM_MIN_CONTRAST)
    dark = prof > thr
    res = {'s_mm': s.tolist(), 'profile': prof.tolist(), 'threshold': thr, 'base': base, 'noise': noise,
           'pixels_start': px[np.argmin(np.abs(s)), len(t) // 2].tolist()}
    if not dark.any():
        res.update(ok=False, reason='no new ink found along this ladder (surface lower than the deepest dash, '
                                    'ink not visible in the photo, or ladder not in view)')
        return res
    # alignment: the first inked position is the start of dash 1
    first = float(s[np.argmax(dark)])
    shift = first
    n = len(dashes)
    cover = []
    for k in range(n):
        lo, hi = shift + k * pitch_mm, shift + k * pitch_mm + dash_mm
        sel = (s >= lo) & (s <= hi)
        cover.append(float(dark[sel].mean()) if sel.any() else 0.0)
    inked = [c >= P.LADCAM_MIN_COVER for c in cover]
    # count from the start: the run of inked dashes (a single blank inside the run is tolerated)
    last = -1
    misses = 0
    for k, ink in enumerate(inked):
        if ink:
            last = k
            misses = 0
        else:
            misses += 1
            if misses > 1:
                break
    res.update(ok=last >= 0, shift_mm=shift, cover=cover, inked=inked, n_inked=last + 1,
               all_inked=last == n - 1)
    if last < 0:
        res['reason'] = 'first dash not inked'
    if abs(shift) > P.LADCAM_MAX_SHIFT_MM:
        res.update(ok=False, reason='ink starts %.1f mm from where dash 1 should be: probably not this ladder '
                                    '(camera mapping off, or other new ink nearby)' % shift)
    return res


def contact_height(dashes, n_inked, step):
    """Surface height (TCP Z that just touches) from the number of inked dashes:
    half a step above the last inked one. None if no dash inked."""
    if n_inked <= 0:
        return None
    z_last = dashes[n_inked - 1][2]
    return z_last + step / 2.0


def fit_plane(points):
    """points: [(x, y, z), ...] -> (plane [a, b, c], residuals)."""
    R = np.asarray(points, float)
    A = np.c_[R[:, :2], np.ones(len(R))]
    pl, *_ = np.linalg.lstsq(A, R[:, 2], rcond=None)
    return [float(v) for v in pl], (R[:, 2] - A @ pl).tolist()


def annotate(after_bgr, cam, pose, plane_dh, ladders, results, path):
    """Debug image: expected ladder lines, the read start and the inked dashes."""
    import cv2
    img = after_bgr.copy()
    for lad, res in zip(ladders, results):
        ds = lad['dashes']
        for k, (a, b, _) in enumerate(ds):
            pa, pb = plane_to_pixel(cam, [a, b], pose, plane_dh)
            ink = res.get('inked') and k < len(res['inked']) and res['inked'][k]
            col = (0, 200, 0) if ink else (0, 0, 255)
            cv2.line(img, tuple(int(v) for v in pa + [0, 25]), tuple(int(v) for v in pb + [0, 25]), col, 4)
        p0 = plane_to_pixel(cam, [ds[0][0]], pose, plane_dh)[0]
        label = ('%d/%d' % (res.get('n_inked', 0), len(ds))) if res.get('ok') else 'FAIL'
        cv2.putText(img, label, (int(p0[0]), int(p0[1]) - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 0, 0), 4)
    cv2.imwrite(path, cv2.resize(img, None, fx=0.5, fy=0.5))


def check_exposure(gray, sheet_mask=None):
    """Median grey and saturated fraction of the sheet (or the image)."""
    g = gray[sheet_mask > 0] if sheet_mask is not None and sheet_mask.any() else gray.ravel()
    return float(np.median(g)), float((g >= 250).mean())



def estimate_offset(diff, cam, pose, plane_dh, ladders, thr=20.0, max_mm=None, expect=None):
    """Global shift (base mm) between where the ladders were commanded and where
    their ink appears: the pen tip is not where the camera mapping puts the TCP.
    New-ink blobs are matched to the ladders: across-ladder shift from the blob's
    distance to the ladder line, along-ladder shift from the blob's deep end vs
    dash 1. -> (offset_xy, per-ladder list) or (None, list)."""
    import cv2
    from . import papercv
    max_mm = P.LADCAM_MAX_OFFSET_MM if max_mm is None else max_mm
    # expect: offset already known (earlier round) -> only look close to it, so a
    # neighbouring ladder's ink is not taken for this one
    expect = None if expect is None else np.asarray(expect, float)
    if expect is not None:
        max_mm = P.LADCAM_EXPECT_TOL_MM
    m = (diff > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    blobs = []
    for i in range(1, n):
        if st[i, 4] < 150:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = papercv.pixel_to_plane(cam, np.c_[xs[::7], ys[::7]].astype(float), pose, plane_dh)
        blobs.append(pts)
    found = []
    for lad in ladders:
        a0 = np.asarray(lad['dashes'][0][0], float)
        b1 = np.asarray(lad['dashes'][-1][1], float)
        u = (b1 - a0) / np.hypot(*(b1 - a0))
        nrm = np.array([-u[1], u[0]])
        L = float(np.hypot(*(b1 - a0)))
        e_al, e_ac = (0.0, 0.0) if expect is None else (float(expect @ u), float(expect @ nrm))
        a0 = a0 + (0.0 if expect is None else expect)
        best = None
        for pts in blobs:
            along = (pts - a0) @ u
            across = (pts - a0) @ nrm
            if np.ptp(along) < 3.0 * max(np.ptp(across), 1.0):    # must be elongated along the ladder
                continue
            c_across = float(np.median(across))
            start = float(along.min())                            # deep end = dash 1 start
            if abs(c_across) > max_mm or not (-max_mm <= start <= L):
                continue
            score = abs(c_across) + 0.2 * abs(start)
            if best is None or score < best[0]:
                best = (score, start, c_across, len(pts))
        if best:
            _, start, c_across, npts = best
            start, c_across = start + e_al, c_across + e_ac
            found.append({'uv': lad['uv'], 'along_mm': start, 'across_mm': c_across,
                          'offset_xy': (start * u + c_across * nrm).tolist()})
    if not found:
        return None, found
    off = np.median(np.array([f['offset_xy'] for f in found]), axis=0)
    return off, found


def ladder_offset(lad, off, found):
    """Shift for one ladder: the global offset along the ladder (where the ink
    starts carries the height reading, so it must not be fitted per ladder), but
    this ladder's own measured offset across it. The camera mapping error varies
    over the sheet (2026-12-04: 12.7-18.3 mm across), and one global value put
    the read band beside the ink."""
    off = np.asarray(off, float)
    a0 = np.asarray(lad['dashes'][0][0], float)
    b1 = np.asarray(lad['dashes'][-1][1], float)
    u = (b1 - a0) / np.hypot(*(b1 - a0))
    nrm = np.array([-u[1], u[0]])
    for f in found:
        if list(f['uv']) == list(lad['uv']):
            return off + (f['across_mm'] - float(off @ nrm)) * nrm
    return off


def shift_dashes(dashes, off):
    off = np.asarray(off, float)
    return [(np.asarray(a, float) + off, np.asarray(b, float) + off, z) for a, b, z in dashes]
