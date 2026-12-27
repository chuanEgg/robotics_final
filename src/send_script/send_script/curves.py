"""Circular interpolation for constant-orientation portions of a pen-down stroke."""
import math

import numpy as np


def arc_samples(points):
    """Circle through start, middle and end. Reject corners, reversals and poor fits."""
    p = np.asarray(points, float)
    if len(p) < 4 or np.ptp(p[:, 3:], axis=0).max() > 1e-5:
        return None
    q = p[:, :3] - p[0, :3]
    a, b = q[len(q)//2], q[-1]
    chord = np.linalg.norm(b)
    if chord < 4 or chord > 80:
        return None
    x = b / chord
    y = a - (a @ x) * x
    sag = np.linalg.norm(y)
    if sag < 0.35:
        return None
    y /= sag
    centre = b / 2 + y * ((a @ a - a @ b) / (2 * sag))
    radius = np.linalg.norm(centre)
    if not 2.5 <= radius <= 160:
        return None
    rel = q - centre
    theta = np.unwrap(np.arctan2(rel @ y, rel @ x))
    sweep = theta[-1] - theta[0]
    if not math.radians(12) <= abs(sweep) <= math.radians(150):
        return None
    steps = np.diff(theta)
    if np.any(steps * sweep <= 0) or np.max(abs(steps)) > math.radians(34):
        return None
    def at(t):
        return centre + radius * (np.outer(np.cos(t), x) + np.outer(np.sin(t), y))
    if np.max(np.linalg.norm(at(theta) - q, axis=1)) > 0.15:
        return None
    # Keep the interpolated path close to each original chord as well.
    if radius * (1 - np.cos(np.max(abs(steps))/2)) > 0.32:
        return None
    n = max(12, math.ceil(abs(sweep) * radius / 0.5))
    return at(np.linspace(theta[0], theta[-1], n+1)) + p[0, :3]


def full_circle(tips, lines, allowed):
    """Three endpoint arcs for a closed circle, including the slow start."""
    if len(tips) < 10 or not np.allclose(tips[0], tips[-1], atol=0.01, rtol=0):
        return None
    p = np.asarray(tips, float)
    if np.ptp(p[:, 2:], axis=0).max() > 1e-5:
        return None
    xy = p[:, :2] - p[0, :2]
    centre = np.linalg.lstsq(2 * xy, np.sum(xy**2, axis=1), rcond=None)[0]
    radius = np.linalg.norm(centre)
    if not 2.5 <= radius <= 160:
        return None
    delta = xy - centre
    if np.max(abs(np.linalg.norm(delta, axis=1) - radius)) > 0.03:
        return None
    angles = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    span = angles[-1] - angles[0]
    if abs(abs(span) - 2*math.pi) > 0.005 or np.any(np.diff(angles)*span <= 0):
        return None
    if np.max(abs(np.diff(angles))) > math.radians(36):
        return None
    n = max(12, math.ceil(abs(span)*radius / 3 / 0.5))
    angles = np.linspace(angles[0], angles[-1], 3*n+1)
    path = np.tile(p[0, :3], (len(angles), 1))
    path[:, :2] += centre + radius*np.c_[np.cos(angles), np.sin(angles)]
    if not allowed(0, path):
        return None
    def pose(a):
        return [*(p[0, :2] + centre + radius*np.array([math.cos(a), math.sin(a)])), *p[0, 2:]]
    knots = np.linspace(angles[0], angles[-1], 7)
    speed = min(v for _, v, _ in lines)
    moves = [(pose(knots[2*i+2]), speed, 0) for i in range(3)]
    via = {i: pose(knots[2*i+1]) for i in range(3)}
    return moves, via, path


def compress(tips, lines, allowed):
    """Return executable moves, arc pass poses indexed by move, and the sampled path."""
    circle = full_circle(tips, lines, allowed)
    if circle is not None:
        return circle
    moves, via, path = [], {}, [tips[0][:3]]
    i = 0
    while i < len(lines):
        end = i + 1
        while (end < min(i + 32, len(lines)) and lines[end][1] == lines[i][1]
               and np.allclose(tips[end+1][3:], tips[i][3:], atol=1e-5, rtol=0)):
            end += 1
        for j in range(end, i+2, -1):
            samples = arc_samples(tips[i:j+1])
            if samples is None or not allowed(i, samples):
                continue
            if moves:
                moves[-1] = (*moves[-1][:2], 0)
            via[len(moves)] = tips[i+(j-i+1)//2]
            moves.append((tips[j], lines[i][1], 0))
            path.extend(samples[1:].tolist())
            i = j
            break
        else:
            moves.append(lines[i])
            i += 1
            path.append(tips[i][:3])
    return moves, via, np.asarray(path)
