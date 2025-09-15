# common.py
import numpy as np
import json
import math
from collections import deque

def wrap_angle(angle):
    return (angle + math.pi) % (2*math.pi) - math.pi

def serialize(topic, msg):
    return (topic + " " + json.dumps(msg)).encode()

def deserialize(data_bytes):
    raw = data_bytes.decode()
    topic, j = raw.split(" ", 1)
    return topic, json.loads(j)

# simple bezier chain helpers (cubic)
def bezier_point(t, p0, p1, p2, p3):
    u = 1-t
    return (u**3)*p0 + 3*(u**2)*t*p1 + 3*u*(t**2)*p2 + (t**3)*p3

def bezier_chain(points, n_per_seg=50):
    # points: list of control point lists, each seg is 4 points
    pts = []
    for seg in points:
        p0,p1,p2,p3 = [np.array(p) for p in seg]
        for i in range(n_per_seg):
            t=i/(n_per_seg-1)
            pts.append(bezier_point(t,p0,p1,p2,p3))
    return np.array(pts)

# compute closest point and tangent angle on polyline path
def closest_point_on_path(pos, path_points):
    # path_points: Nx2 array
    diffs = path_points - pos
    dists = np.linalg.norm(diffs, axis=1)
    idx = np.argmin(dists)
    pt = path_points[idx]
    # tangent: approximate using neighbor
    if idx < len(path_points)-1:
        next_pt = path_points[idx+1]
    else:
        next_pt = path_points[idx-1]
    tangent = np.arctan2(next_pt[1] - pt[1], next_pt[0] - pt[0])
    return pt, tangent, dists[idx], idx

# KPI helpers
def compute_kpis(times, lateral_errors, arrived, end_time, settle_thresh=0.05, settle_window=1.0):
    lateral = np.array(lateral_errors)
    overshoot = float(np.max(np.abs(lateral)))
    # settling time: last time after which |e| < thresh for settle_window seconds
    settled_time = None
    if len(times) == 0:
        return {"overshoot": overshoot, "settling_time": None, "steady_state_error": None, "arrived": arrived}
    dt = np.mean(np.diff(times)) if len(times)>1 else 0.02
    window_samples = max(1, int(settle_window/dt))
    for i in range(len(times)-window_samples):
        window = lateral[i:i+window_samples]
        if np.all(np.abs(window) < settle_thresh):
            settled_time = times[i]
            break
    steady_state_error = float(np.mean(np.abs(lateral[-int(0.1*len(lateral)):]))) if len(lateral)>0 else None
    return {"overshoot": overshoot, "settling_time": settled_time, "steady_state_error": steady_state_error, "arrived": arrived}
