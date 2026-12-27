"""Pen tool model: tilt the pen about its TIP instead of the robot TCP.

TM poses: (X, Y, Z, A, B, C) with R = Rz(C) Ry(B) Rx(A) (fixed axes, deg) -
confirmed for C in HW3; A/B are checked on the robot by `draw tip-length`
against the flange position before anything tilted goes near the paper.

Coordinates used by the drawing code ("vertical-equivalent"): q = (x, y, z)
is the TCP position that puts the tip at the wanted point while the pen is
vertical (A=-180, B=0). The tip sits PEN_TIP_L mm along the tool +Z axis from
the TCP (tool Z points down along the pen when vertical); any small sideways
offset of the tip from that axis is ignored (it cancels for vertical drawing
and only matters as offset*(1-cos tilt) when tilted).
"""
import math

import numpy as np

from . import params as P


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_to_R(A, B, C):
    return _rz(math.radians(C)) @ _ry(math.radians(B)) @ _rx(math.radians(A))


def R_to_euler(R):
    B = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    A = math.atan2(R[2, 1], R[2, 2])
    C = math.atan2(R[1, 0], R[0, 0])
    return math.degrees(A), math.degrees(B), math.degrees(C)


def axis_rot(k, deg):
    k = np.asarray(k, float)
    k = k / np.linalg.norm(k)
    a = math.radians(deg)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def tilted_R(tilt_deg, dir_deg, c=None):
    """Pen orientation tilted by tilt_deg; the pen's upper end (towards the
    TCP) leans towards base direction dir_deg (deg, in the XY plane). The nib
    keeps C (PEN_C) as its rotation about the pen before tilting."""
    R0 = euler_to_R(P.PEN_A, P.PEN_B, P.PEN_C if c is None else c)
    d = np.array([math.cos(math.radians(dir_deg)), math.sin(math.radians(dir_deg)), 0.0])
    k = np.array([-d[1], d[0], 0.0])            # up x d: rotates 'up' towards d
    return axis_rot(k, tilt_deg) @ R0


def tcp_pose(q, R, L=None):
    """TCP pose that puts the tip where a vertical pen at TCP q would put it,
    with orientation R."""
    L = P.PEN_TIP_L if L is None else L
    q = np.asarray(q, float)
    tip = q - np.array([0.0, 0.0, L])
    tcp = tip - R @ np.array([0.0, 0.0, L])
    A, B, C = R_to_euler(R)
    return [float(tcp[0]), float(tcp[1]), float(tcp[2]), A, B, C]


def tip_from_tcp(pose, L=None):
    """Tip position (vertical-equivalent q) for a TCP pose."""
    L = P.PEN_TIP_L if L is None else L
    R = euler_to_R(*pose[3:6])
    tip = np.asarray(pose[:3], float) + R @ np.array([0.0, 0.0, L])
    return tip + np.array([0.0, 0.0, L])
