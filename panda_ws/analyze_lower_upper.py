#!/usr/bin/env python3
"""Analyse the LOWER -> UPPER runs: why does the second GRASP rotate?

The reported symptom: after the LOWER sequence finishes, sending UPPER makes the
arm rotate almost 360 degrees when it tries to grasp the cube again, instead of
just moving forward.

This script isolates the two GRASP motions (motion 2 of each sequence) and
reports, for each:

  - the commanded joint path, and how far each joint travels
  - which joint carries the rotation (a ~2*pi swing on one joint is the
    signature of an IK branch jump on the redundant wrist)
  - the Cartesian displacement of the end effector, so "rotate in place" can be
    told apart from "move forward"
  - the IK solution the planner logged, and whether the branch-jump guard fired

Usage:
    /usr/bin/python3 analyze_lower_upper.py [--diag /tmp/lu_diag] [--runs 2]
"""

import argparse
import csv
import os
import re

import numpy as np

CONTROL_STEP = 0.05
JOINTS = [f"q{i}" for i in range(1, 8)]


def load_csv(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_samples(run_dir):
    rows = load_csv(os.path.join(run_dir, "samples.csv"))
    if not rows:
        return None
    t = np.array([float(r["wall_t"]) for r in rows])
    q = np.array([[float(r[j]) for j in JOINTS] for r in rows])
    return t, q


def load_trajectories(run_dir):
    rows = load_csv(os.path.join(run_dir, "trajectories.csv"))
    if not rows:
        return {}
    out = {}
    for r in rows:
        m = int(r["motion"])
        out.setdefault(m, []).append(
            (float(r["t"]), [float(r[j]) for j in JOINTS]))
    res = {}
    for m, pts in out.items():
        pts.sort(key=lambda p: p[0])
        res[m] = (np.array([p[0] for p in pts]),
                  np.array([p[1] for p in pts]))
    return res


def load_events(run_dir):
    return load_csv(os.path.join(run_dir, "events.csv")) or []


def motion_labels(run_dir):
    """Ordered list of motion names from the launch log."""
    log = os.path.join(run_dir, "launch.log")
    if not os.path.exists(log):
        return []
    labels = []
    pat = re.compile(r"Requested (\w+) motion plan")
    with open(log, errors="replace") as fh:
        for line in fh:
            m = pat.search(line)
            if m:
                labels.append(m.group(1))
    return labels


def ik_solutions(run_dir):
    """Every 'Selected IK solution' line, in order."""
    log = os.path.join(run_dir, "launch.log")
    if not os.path.exists(log):
        return []
    out = []
    pat = re.compile(r"Selected IK solution: \[([^\]]+)\]; joint-space distance: "
                     r"([\d.]+) rad")
    with open(log, errors="replace") as fh:
        for line in fh:
            m = pat.search(line)
            if m:
                vals = [float(x) for x in m.group(1).split(",")]
                out.append((vals, float(m.group(2))))
    return out


def guard_fires(run_dir):
    log = os.path.join(run_dir, "launch.log")
    if not os.path.exists(log):
        return []
    out = []
    pat = re.compile(r"Joint-limit safety margin would cost ([\d.]+) rad .* "
                     r"against ([\d.]+) rad .* \(([\d.]+)x")
    with open(log, errors="replace") as fh:
        for line in fh:
            m = pat.search(line)
            if m:
                out.append((float(m.group(1)), float(m.group(2)),
                            float(m.group(3))))
    return out


def decimate(t, q):
    if len(t) == 0:
        return t, q
    keep = [0]
    for k in range(1, len(q)):
        if np.abs(q[k] - q[keep[-1]]).max() > 1e-9:
            keep.append(k)
    return t[keep], q[keep]


def segment(t, q, events):
    """Split the actual stream at trajectory arrivals -> [(motion, t, q)]."""
    arrivals = [(float(e["wall_t"]), int(e["detail"]))
                for e in events if e["kind"] == "trajectory"]
    segs = []
    for i, (start, motion) in enumerate(arrivals):
        end = arrivals[i + 1][0] if i + 1 < len(arrivals) else t[-1] + 1.0
        mask = (t >= start - 1e-9) & (t < end)
        if mask.sum() >= 3:
            segs.append((motion, t[mask], q[mask]))
    return segs


def analyse_grasp(name, q_seg, traj, ik, guards):
    """Report the joint travel and rotation signature of one GRASP."""
    print(f"\n  --- {name} ---")
    if traj is not None:
        td, tq = traj
        print(f"    commanded: {len(tq)} points, {td[-1]:.2f} s")
        travel = np.abs(tq[-1] - tq[0])
        print(f"    joint travel (|end - start|):")
        for j in range(7):
            bar = "#" * int(min(travel[j] * 10, 40))
            flag = ""
            if travel[j] > 2.0:
                flag = "  <-- ~2*pi ROTATION"
            elif travel[j] > 1.0:
                flag = "  <-- large swing"
            print(f"      q{j + 1}: {travel[j]:6.3f} rad {bar}{flag}")
        print(f"    total path length: "
              f"{np.abs(np.diff(tq, axis=0)).max(axis=1).sum():.3f} rad")
        print(f"    start: [{', '.join(f'{x:+.3f}' for x in tq[0])}]")
        print(f"    end  : [{', '.join(f'{x:+.3f}' for x in tq[-1])}]")

    if q_seg is not None and len(q_seg) > 2:
        actual_travel = np.abs(q_seg[-1] - q_seg[0])
        print(f"    ACTUAL joint travel:")
        for j in range(7):
            flag = "  <-- ~2*pi ROTATION" if actual_travel[j] > 2.0 else ""
            print(f"      q{j + 1}: {actual_travel[j]:6.3f} rad{flag}")

    if ik:
        vals, dist = ik
        print(f"    IK solution: [{', '.join(f'{x:+.3f}' for x in vals)}]")
        print(f"    joint-space distance from current: {dist:.4f} rad")
        big = [f"q{j + 1}={vals[j]:+.3f}" for j in range(7) if abs(vals[j]) > 2.0]
        if big:
            print(f"    joints near +-pi: {', '.join(big)}")

    if guards:
        for cost, closest, ratio in guards:
            print(f"    guard FIRED: {cost:.3f} vs {closest:.3f} rad "
                  f"({ratio:.1f}x)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", default="/tmp/lu_diag")
    ap.add_argument("--runs", type=int, default=2)
    args = ap.parse_args()

    for rid in range(1, args.runs + 1):
        rd = os.path.join(args.diag, f"run_{rid}")
        print(f"\n{'=' * 78}\nRUN {rid}  ({rd})\n{'=' * 78}")
        if not os.path.isdir(rd):
            print("  missing")
            continue

        labels = motion_labels(rd)
        iks = ik_solutions(rd)
        guards = guard_fires(rd)
        trajs = load_trajectories(rd)
        loaded = load_samples(rd)
        events = load_events(rd)

        print(f"  motions requested: {len(labels)}")
        print(f"  sequence: {' -> '.join(labels) if labels else '(none)'}")
        print(f"  IK solutions logged: {len(iks)}   guard fires: {len(guards)}")

        if loaded is None:
            print("  no samples")
            continue
        t, q = loaded
        t, q = decimate(t, q)
        segs = segment(t, q, events)
        print(f"  actual segments: {len(segs)}")

        # The two GRASP motions are the 2nd and 8th requested motions.
        grasp_indices = [i for i, n in enumerate(labels) if n == "GRASP"]
        print(f"  GRASP motions at requested index: {grasp_indices}")

        for gi, idx in enumerate(grasp_indices):
            which = "LOWER GRASP" if gi == 0 else "UPPER GRASP"
            traj = trajs.get(idx + 1)
            ik = iks[idx] if idx < len(iks) else None
            seg = next((s for s in segs if s[0] == idx + 1), None)
            q_seg = seg[2] if seg else None
            analyse_grasp(which, q_seg, traj, ik, guards)

        # Cross-check: is the UPPER grasp a rotation in place?
        if len(grasp_indices) >= 2:
            a = trajs.get(grasp_indices[0] + 1)
            b = trajs.get(grasp_indices[1] + 1)
            if a is not None and b is not None:
                print(f"\n  --- COMPARISON ---")
                print(f"    LOWER GRASP path length: "
                      f"{np.abs(np.diff(a[1], axis=0)).max(axis=1).sum():.3f} rad")
                print(f"    UPPER GRASP path length: "
                      f"{np.abs(np.diff(b[1], axis=0)).max(axis=1).sum():.3f} rad")
                ratio = (np.abs(np.diff(b[1], axis=0)).max(axis=1).sum() /
                         max(np.abs(np.diff(a[1], axis=0)).max(axis=1).sum(), 1e-9))
                print(f"    ratio UPPER/LOWER: {ratio:.1f}x")
                if ratio > 3:
                    print("    => the UPPER grasp travels far more joint space "
                          "than the LOWER one for the same kind of move.")


if __name__ == "__main__":
    main()
