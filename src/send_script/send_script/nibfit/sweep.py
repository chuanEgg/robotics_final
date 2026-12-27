"""Shared geometry and rasterizer for image-space pen trajectories."""
import math
from pathlib import Path

import cv2
import numpy as np

MODEL = "polygon_sweep_v1"
SHIFT = 8


def read_gray(path):
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION) if data.size else None
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def write_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode PNG: {path}")
    path.write_bytes(data.tobytes())


def tip_polygon(tip, canvas_shape):
    w = tip["width_ratio"] * min(canvas_shape) / 2
    h = w * tip["depth_ratio"]
    vertices = np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
    if tip["shape"] == "chisel":
        vertices[[0, 2], 0] += np.array([1, -1]) * w * tip["bevel"]
    return vertices + tip["offset_local_px"]


def polygon_at(point, angle, polygon):
    a = math.radians(angle)
    rotation = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    return polygon @ rotation + point


def draw_stroke(mask, stroke, polygon, value=1, origin=(0, 0)):
    previous = None
    for waypoint in stroke["waypoints"]:
        if waypoint["pen"] == "up":
            previous = None
            continue
        point = np.array([waypoint["x"], waypoint["y"]]) - origin
        current = polygon_at(point, waypoint["angle_deg"], polygon)
        if previous is None:
            vertices = current
        else:
            old_point, old_angle, old_polygon = previous
            delta = (waypoint["angle_deg"] - old_angle + 180) % 360 - 180
            # At fixed yaw the hull is the exact continuous polygon sweep.
            # During turns approximate it by hulls at <= 2 degree intervals.
            steps = max(1, math.ceil(abs(delta) / 2))
            left = old_polygon
            for step in range(1, steps):
                t = step / steps
                right = polygon_at(old_point + t * (point - old_point), old_angle + t * delta, polygon)
                fill(mask, np.vstack((left, right)), value)
                left = right
            vertices = np.vstack((left, current))
        fill(mask, vertices, value)
        previous = point, waypoint["angle_deg"], current


def fill(mask, vertices, value):
    fixed = np.rint(vertices * (1 << SHIFT)).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(fixed), value, shift=SHIFT)


def make_stroke(kind, points, angle):
    down = [
        {"x": round(float(x), 5), "y": round(float(y), 5),
         "angle_deg": round(float(angle), 5), "pen": "down"}
        for x, y in points
    ]
    return {"type": kind, "waypoints": [
        dict(down[0], pen="up"), *down, dict(down[-1], pen="up")
    ]}


def render(trajectory, colors=False):
    canvas = trajectory["canvas"]
    shape = (canvas["height"], canvas["width"])
    polygon = tip_polygon(trajectory["tip"], shape)
    ink = np.zeros(shape, np.uint8)
    colored = np.full((*shape, 3), 255, np.uint8) if colors else None
    palette = [(174, 74, 32), (42, 119, 213), (119, 53, 156), (49, 132, 53)]
    for i, stroke in enumerate(trajectory["strokes"]):
        draw_stroke(ink, stroke, polygon)
        if colors:
            draw_stroke(colored, stroke, polygon, palette[i % len(palette)])
    return ink.astype(bool), colored
