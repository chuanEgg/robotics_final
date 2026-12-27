"""Convert a text image into calibrated chisel-tip trajectories."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .fit import (PASSED, absorb_accents, binarize, corner_stamps, extract, finish_terminals, fit_pen_turns, follows_axis, join_fitted_strokes, optimize, prune_strokes, true_hairlines,
                 reach_mask, refine_writing_geometry, residual_candidates, restore_connections, shape_values)
from .sweep import MODEL, make_stroke, polygon_at, read_gray, render, write_png


JOIN_TURN_DEG = 20.0    # turns: strokes are joined only where the nib turns less than this at the joint
                        # (a hairline joined to a thick stroke would take its angle)


def guided_strokes(guides, tip, reference_angle):
    strokes = []
    for guide in guides:
        points = np.array(guide, dtype=float).reshape(2, 2)
        dx, dy = points[1] - points[0]
        if dx == 0 and dy == 0:
            raise ValueError("Straight guide endpoints must differ")
        direction = math.degrees(math.atan2(dy, dx))
        # Run along the long edge so the nib's depth determines line thickness.
        if tip["depth_ratio"] > 1:
            direction -= 90
        yaw = reference_angle + (direction - reference_angle + 90) % 180 - 90
        points -= polygon_at((0, 0), yaw, np.asarray(tip["offset_local_px"]))
        strokes.append(make_stroke("straight", points, yaw))
    return strokes


def trajectory_for(mask, tip, angle, angle_range, width_range, tolerance, overdraw,
                   repair_passes=1, straight_guides=(), writing=False, turns=True,
                   split_corners=None, split_cost=0.3, reach=False, corners=None):
    """turns=False: every stroke keeps one nib angle while the pen is down (a robot
    re-orients only with the pen lifted); each stroke still picks its own angle
    within angle_range. split_corners (deg): paths may be cut at corners at least
    this sharp (fit.optimize), split_cost per extra stroke in nib width^2.
    reach: ink beyond one nib pass where the letter is wider than the nib is not
    worth covering (fit.reach_mask) - no extra strokes to fill wide parts.
    corners (deg): outline corners sharper than this that the strokes leave out get a
    corner stroke (fit.corner_stamps: the nib's edge along one side, pulled along
    the other)."""
    height, width = mask.shape
    best_score = -math.inf
    width_offsets = [0] if width_range == 0 else [0, -width_range, width_range, -width_range / 2, width_range / 2]
    for offset in width_offsets:
        calibration = dict(tip, width_ratio=tip["width_ratio"] + offset)
        guides = guided_strokes(straight_guides, calibration, angle)
        trajectory = {
            "version": 1, "sweep_model": MODEL,
            "canvas": {"width": width, "height": height, "unit": "px",
                       "origin": "top_left_pixel_center", "axes": "x_right_y_down"},
            "tip": calibration, "strokes": guides,
        }
        guide_ink = render(trajectory)[0] if guides else None
        care = reach_mask(mask, calibration["width_ratio"] * min(mask.shape)) if reach else None
        candidates = list(extract(mask, calibration, tolerance, writing=writing))
        strokes = optimize(mask, candidates, calibration, angle, angle_range, overdraw,
                           initial_ink=guide_ink, split_corners=split_corners, split_cost=split_cost, care=care)
        trajectory["strokes"] = guides + strokes
        ink, _ = render(trajectory)
        score = shape_values(mask, overdraw, care)[ink].sum()
        if score > best_score:
            best_score = score
            best = trajectory, ink, guides, guide_ink, care
    trajectory, ink, guides, guide_ink, care = best
    if writing:
        finish_terminals(mask, trajectory["strokes"][len(guides):], trajectory["tip"], ink, overdraw, care)
        refine_writing_geometry(mask, trajectory["strokes"], trajectory["tip"], overdraw, len(guides), care)
        ink, _ = render(trajectory)
        bridges = restore_connections(mask, ink, trajectory["tip"], angle, angle_range, tolerance)
        if bridges:
            nib_width = trajectory["tip"]["width_ratio"] * min(mask.shape)
            automatic = trajectory["strokes"][len(guides):]
            trajectory["strokes"] = guides + [s for s in automatic if not any(
                follows_axis(s, bridge, trajectory["tip"], nib_width) for bridge in bridges)]
            trajectory["strokes"].extend(bridges)
        if turns:
            fit_pen_turns(mask, trajectory["strokes"], trajectory["tip"], angle, angle_range, overdraw, len(guides),
                          care)
        ink, _ = render(trajectory)
        trajectory["strokes"] = guides + join_fitted_strokes(
            mask, trajectory["strokes"][len(guides):], trajectory["tip"], ink, overdraw,
            max_turn=JOIN_TURN_DEG if turns else 0.0)
        trajectory["strokes"] = guides + absorb_accents(mask, trajectory["strokes"][len(guides):],
                                                        trajectory["tip"], overdraw, angle, angle_range,
                                                        hold_yaw=not turns)
        if corners:                                     # on the final strokes, so it only fills what they leave
            ink, _ = render(trajectory)
            trajectory["strokes"].extend(corner_stamps(mask, ink, trajectory["tip"], overdraw, corners, care=care))
        if corners or care is not None:                 # strokes another one already covers (what is worth it)
            nib_width = trajectory["tip"]["width_ratio"] * min(mask.shape)
            trajectory["strokes"] = guides + prune_strokes(mask, trajectory["strokes"][len(guides):], trajectory["tip"],
                                                           overdraw, initial_ink=guide_ink, care=care,
                                                           min_gain=0.06 * nib_width ** 2,
                                                           short_px=nib_width, max_shared=PASSED)
        if corners or turns and angle_range > 0:       # strokes have their own angles: hairlines edge-on
            true_hairlines(trajectory["strokes"][len(guides):], trajectory["tip"], mask, angle, angle_range)
        ink, _ = render(trajectory)
        # Finish each line left to right. A blank raster row separates lines.
        line_ids = np.cumsum(~mask.any(axis=1))
        def writing_order(stroke):
            points = stroke["waypoints"]
            center_y = round(np.mean([p["y"] for p in points]))
            return line_ids[np.clip(center_y, 0, height - 1)], min(p["x"] for p in points)
        trajectory["strokes"].sort(key=writing_order)
        return trajectory, ink
    for _ in range(repair_passes):
        residual = residual_candidates(mask & ~ink, trajectory["tip"], tolerance)
        patches = optimize(mask, residual, trajectory["tip"], angle, angle_range,
                           max(1.5, overdraw), initial_ink=ink, min_gain=3)
        if not patches:
            break
        trajectory["strokes"].extend(patches)
        ink, _ = render(trajectory)
    if repair_passes:
        automatic = trajectory["strokes"][len(guides):]
        trajectory["strokes"] = guides + prune_strokes(mask, automatic, trajectory["tip"],
                                                       overdraw, initial_ink=guide_ink)
        ink, _ = render(trajectory)
    return trajectory, ink


def diagnose(target, ink):
    missing, extra = target & ~ink, ink & ~target
    overlap = int(np.count_nonzero(target & ink))
    union = int(np.count_nonzero(target | ink))
    metrics = {"iou": overlap / union if union else 1.0, "intersection_px": overlap,
               "union_px": union, "uncovered_px": int(missing.sum()),
               "overdraw_px": int(extra.sum()), "target_px": int(target.sum()),
               "rendered_px": int(ink.sum())}
    return metrics, missing, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("trajectory")
    parser.add_argument("--mode", choices=("writing", "fidelity"), default="writing",
                        help="Plan continuous writing strokes or fit image detail with repair passes")
    parser.add_argument("--diagnostics", type=Path, metavar="DIR")
    parser.add_argument("--polarity", choices=("auto", "dark", "light"), default="auto")
    parser.add_argument("--threshold", type=int, choices=range(256), metavar="0..255")
    parser.add_argument("--shape", choices=("chisel", "rectangle"), default="chisel")
    parser.add_argument("--width-ratio", type=float, default=12 / 170,
                        help="Nib width divided by the shorter canvas side")
    parser.add_argument("--depth-ratio", type=float, default=1 / 3,
                        help="Nib depth divided by nib width")
    parser.add_argument("--bevel", type=float, default=0.45)
    parser.add_argument("--offset", type=float, nargs=2, default=(0, 0), metavar=("X", "Y"))
    parser.add_argument("--angle", type=float, default=42)
    parser.add_argument("--angle-range", type=float, default=0)
    parser.add_argument("--width-ratio-range", type=float, default=0,
                        help="Optional global calibration search around the supplied width ratio")
    parser.add_argument("--tolerance", type=float, default=1.6)
    parser.add_argument("--overdraw-weight", type=float, default=1.0)
    parser.add_argument("--repair-passes", type=int, choices=range(4), default=1,
                        help="Additional fixed-nib passes seeded by uncovered ink")
    parser.add_argument("--straight-guide", type=float, nargs=4, action="append", default=[],
                        metavar=("X0", "Y0", "X1", "Y1"),
                        help="Preserve a continuous thin stroke between two image-space points")
    parser.add_argument("--no-turns", action="store_true",
                        help="Keep one nib angle per pen-down (robot: re-orient only with the pen up)")
    args = parser.parse_args()
    if (not all(math.isfinite(v) for v in (args.width_ratio, args.depth_ratio, args.bevel, *args.offset,
            args.angle, args.angle_range, args.width_ratio_range, args.tolerance, args.overdraw_weight))
            or not 0 <= args.width_ratio_range < args.width_ratio or args.depth_ratio <= 0
            or not 0 <= args.bevel < 1 or not 0 <= args.angle_range <= 180
            or args.tolerance <= 0 or args.overdraw_weight <= 0):
        parser.error("Invalid fit or tip parameters")
    try:
        mask = binarize(read_gray(args.image), args.polarity, args.threshold)
        height, width = mask.shape
        for x0, y0, x1, y1 in args.straight_guide:
            if not (0 <= x0 < width and 0 <= x1 < width and 0 <= y0 < height and 0 <= y1 < height):
                parser.error("Straight guide endpoints must be inside the image")
        tip = {"shape": args.shape, "width_ratio": args.width_ratio, "depth_ratio": args.depth_ratio,
               "bevel": args.bevel, "offset_local_px": list(args.offset),
               "reference_angle_deg": args.angle}
        trajectory, ink = trajectory_for(mask, tip, args.angle, args.angle_range,
                                         args.width_ratio_range, args.tolerance,
                                         args.overdraw_weight, args.repair_passes,
                                         args.straight_guide, writing=args.mode == "writing",
                                         turns=not args.no_turns)
        output = Path(args.trajectory)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(trajectory, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        metrics, missing, extra = diagnose(mask, ink)
        metrics["strokes"] = len(trajectory["strokes"])
        report = json.dumps(metrics, indent=2)
        if args.diagnostics:
            for name, binary in (("target", mask), ("uncovered", missing), ("overdraw", extra)):
                write_png(args.diagnostics / f"{name}.png", (~binary).astype("uint8") * 255)
            overlay = np.full((*mask.shape, 3), 255, np.uint8)
            overlay[mask & ink] = (35, 35, 35)
            overlay[missing] = (220, 105, 30)
            overlay[extra] = (45, 55, 220)
            write_png(args.diagnostics / "overlay.png", overlay)
            (args.diagnostics / "metrics.json").write_text(report + "\n", encoding="utf-8")
        print(report)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
