#!/usr/bin/env python3
"""Analyse the 5 jerk-diagnostic runs: smoothness, consistency, failures.

Reads /tmp/jerk_diag/run_N and produces:

  1. Per-run, per-motion smoothness metrics from samples.csv:
       - peak velocity / acceleration / JERK (finite differences on the
         decimated actual joint stream, in simulation time)
       - direction reversals per joint (a reversal = a velocity sign change
         while moving; the signature of a jerk)
       - tracking error vs the commanded trajectory
  2. Cube outcome per run: knocked off / displaced / placed.
  3. Cross-run consistency: commanded trajectories compared pairwise
     (same motion, different runs) - endpoint, path length, and
     point-by-point deviation. Inconsistent commanded paths = the
     planner is the source of the run-to-run differences.
  4. Failure classification per run.

Motion labels come from the launch log (Requested <NAME> motion plan),
which is authoritative; the observer's best-effort numbering is only a
cross-check.

Usage:
    /usr/bin/python3 analyze_jerk.py [--diag /tmp/jerk_diag] [--runs 5]
"""

import argparse
import csv
import math
import os
import re
import sys

import numpy as np

MOTIONS = ["SETUP", "GRASP", "PRE_PLACE", "PLACE", "RETREAT", "IDLE"]
CONTROL_STEP = 0.05          # s of simulation time per control step
KNOCKOFF_Y = 0.10            # cube centre below this = fell out of the cabinet
CUBE_HOME = np.array([-0.20, 0.00, 0.85])   # reset pose (approx, centre)


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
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
    q = np.array([[float(r[f"q{i}"]) for i in range(1, 8)] for r in rows])
    return t, q


def load_cube(run_dir):
    rows = load_csv(os.path.join(run_dir, "cube.csv"))
    if not rows:
        return None
    t = np.array([float(r["wall_t"]) for r in rows])
    p = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
    return t, p


def load_trajectories(run_dir):
    """Return {motion_index: (t, Q)} for the commanded trajectories."""
    rows = load_csv(os.path.join(run_dir, "trajectories.csv"))
    if not rows:
        return {}
    out = {}
    for r in rows:
        m = int(r["motion"])
        out.setdefault(m, []).append(
            (float(r["t"]),
             [float(r[f"q{i}"]) for i in range(1, 8)]))
    result = {}
    for m, pts in out.items():
        pts.sort(key=lambda p: p[0])
        result[m] = (np.array([p[0] for p in pts]),
                     np.array([p[1] for p in pts]))
    return result


def load_events(run_dir):
    return load_csv(os.path.join(run_dir, "events.csv")) or []


def motion_labels_from_log(run_dir):
    """Map motion index -> NAME from the launch log (authoritative)."""
    labels = {}
    log = os.path.join(run_dir, "launch.log")
    if not os.path.exists(log):
        return labels
    pat = re.compile(r"Requested (\w+) motion plan")
    idx = 0
    with open(log, errors="replace") as fh:
        for line in fh:
            m = pat.search(line)
            if m:
                labels[idx] = m.group(1)
                idx += 1
    return labels


def completions_from_log(run_dir):
    log = os.path.join(run_dir, "launch.log")
    if not os.path.exists(log):
        return 0
    n = 0
    with open(log, errors="replace") as fh:
        for line in fh:
            if "motion completed" in line:
                n += 1
    return n


def failures_from_log(run_dir):
    log = os.path.join(run_dir, "launch.log")
    if not os.path.exists(log):
        return []
    fails = []
    pats = [
        ("plan_failed", r"Plan response for (\w+): success=False"),
        ("no_ik", r"No valid IK solution"),
        ("planning_timeout", r"failed to initialize|No collision-free OMPL path"),
        ("deadlock", r"already in progress"),
    ]
    with open(log, errors="replace") as fh:
        for line in fh:
            for name, p in pats:
                if re.search(p, line):
                    fails.append(name)
    return fails


# ----------------------------------------------------------------------
# Segmentation: split the actual joint stream into motions
# ----------------------------------------------------------------------
def decimate(t, q):
    """Keep only samples where qpos actually changed.

    The observer samples at 20 Hz but the controller only updates every
    100 ms wall (~0.05 s sim) under Xvfb, so every other sample repeats
    the previous qpos. Naive finite differences then give interleaved
    zeros and inflated peaks. (Same trick as phase0_observer.)
    """
    if len(t) == 0:
        return t, q
    keep = [0]
    for k in range(1, len(q)):
        if np.abs(q[k] - q[keep[-1]]).max() > 1e-9:
            keep.append(k)
    return t[keep], q[keep]


def segment_by_events(t, q, events):
    """Split the actual stream at trajectory arrivals.

    Returns a list of (motion_index, t_seg, q_seg). Motion i covers the
    samples from the arrival of trajectory i to the arrival of trajectory
    i+1 (or the end).
    """
    arrivals = [(float(e["wall_t"]), int(e["detail"]))
                for e in events if e["kind"] == "trajectory"]
    if not arrivals:
        return []
    segs = []
    for i, (start, motion) in enumerate(arrivals):
        end = arrivals[i + 1][0] if i + 1 < len(arrivals) else t[-1] + 1.0
        mask = (t >= start - 1e-9) & (t < end)
        if mask.sum() >= 3:
            segs.append((motion, t[mask], q[mask]))
    return segs


# ----------------------------------------------------------------------
# Smoothness metrics
# ----------------------------------------------------------------------
def derivatives(t, q):
    """Finite-difference velocity/acceleration/jerk in SIM time.

    t is wall clock; the sim runs at ~0.5x realtime, so wall intervals are
    ~2x the sim intervals. Converting to sim time via the decimated step
    count: each kept sample is one control step = 0.05 s sim.
    """
    n = len(t)
    if n < 4:
        return None, None, None
    ts = np.arange(n) * CONTROL_STEP          # sim time, uniform
    v = np.diff(q, axis=0) / np.diff(ts)[:, None]
    a = np.diff(v, axis=0) / np.diff(ts[1:])[:, None]
    j = np.diff(a, axis=0) / np.diff(ts[2:])[:, None]
    return v, a, j


def reversals(v):
    """Count velocity sign changes per joint while moving.

    A reversal while the joint is genuinely moving is the visible signature
    of a jerk: the arm stops and goes the other way.
    """
    counts = np.zeros(7)
    for col in range(7):
        s = v[:, col]
        moving = np.abs(s) > 0.02             # ignore dithering around zero
        for k in range(1, len(s)):
            if moving[k] and moving[k - 1] and s[k] * s[k - 1] < 0:
                counts[col] += 1
    return counts


def tracking_error(q_seg, traj_t, traj_q):
    """Max and mean |actual - commanded| over the segment.

    The commanded trajectory is indexed by sim time from its own start;
    the actual segment is indexed by control step. Align them by assuming
    the segment starts when the trajectory arrives (which is how the
    segments were cut).
    """
    if traj_q is None or len(q_seg) == 0:
        return None
    n = min(len(q_seg), len(traj_q))
    if n == 0:
        return None
    err = np.abs(q_seg[:n] - traj_q[:n])
    return float(err.max()), float(err.mean())


def path_length(q):
    """Total joint-space path length (max single-joint metric, as the planner uses)."""
    if len(q) < 2:
        return 0.0
    return float(np.abs(np.diff(q, axis=0)).max(axis=1).sum())


# ----------------------------------------------------------------------
# Per-run analysis
# ----------------------------------------------------------------------
def analyse_run(run_dir, run_id):
    print(f"\n{'=' * 78}\nRUN {run_id}  ({run_dir})\n{'=' * 78}")

    labels = motion_labels_from_log(run_dir)
    n_completed = completions_from_log(run_dir)
    failures = failures_from_log(run_dir)

    loaded = load_samples(run_dir)
    if loaded is None:
        print("  no samples.csv - run produced no data")
        return None
    t, q = loaded
    events = load_events(run_dir)
    cube = load_cube(run_dir)
    trajs = load_trajectories(run_dir)

    print(f"  samples: {len(t)}   commanded trajectories: {len(trajs)}   "
          f"motions completed: {n_completed}")
    print(f"  motion labels from log: "
          f"{[labels.get(i, '?') for i in range(max(len(trajs), n_completed))]}")
    if failures:
        from collections import Counter
        print(f"  FAILURES: {dict(Counter(failures))}")
    else:
        print("  no planner failures in the log")

    # ---- cube outcome -------------------------------------------------
    outcome = "unknown"
    cube_detail = ""
    if len(trajs) == 0:
        # No trajectory was ever commanded: the run never started. Reporting
        # the cube as "knocked off" here would be wrong - it is sitting at its
        # reset pose because nothing touched it.
        outcome = "NEVER_STARTED"
        cube_detail = "no trajectory was ever commanded (trigger lost?)"
    elif cube is not None and len(cube[0]) > 0:
        _, cp = cube
        final = cp[-1]
        max_d = float(np.linalg.norm(cp - CUBE_HOME, axis=1).max())
        if final[1] < KNOCKOFF_Y and final[2] < 0.86:
            outcome = "KNOCKED_OFF"
            cube_detail = (f"final cube ({final[0]:+.3f}, {final[1]:+.3f}, "
                           f"{final[2]:+.3f}) - outside the cabinet")
        elif n_completed >= 6:
            outcome = "PLACED"
            cube_detail = f"final cube ({final[0]:+.3f}, {final[1]:+.3f}, {final[2]:+.3f})"
        else:
            outcome = "STALLED"
            cube_detail = (f"final cube ({final[0]:+.3f}, {final[1]:+.3f}, "
                           f"{final[2]:+.3f}), max displacement {max_d * 1000:.0f} mm")
    print(f"  cube outcome: {outcome}   {cube_detail}")

    # ---- per-motion smoothness ----------------------------------------
    print(f"\n  {'motion':<12}{'pts':>5}{'plan':>6}{'exec':>6}{'creep':>7}"
          f"{'peakV':>7}{'peakA':>7}{'rev':>5}{'lagEnd':>8}")
    per_motion = {}
    for motion, t_seg, q_seg in segment_by_events(t, q, events):
        name = labels.get(motion - 1, f"#{motion}")
        td, tq = trajs.get(motion, (None, None))
        pts = len(tq) if tq is not None else 0
        exec_dur = (len(q_seg) - 1) * CONTROL_STEP
        plan_dur = float(td[-1]) if td is not None and len(td) else 0.0
        creep = max(0.0, exec_dur - plan_dur)

        v, a, jk = derivatives(t_seg, q_seg)
        if v is None:
            continue
        rev = int(reversals(v).sum())
        te = tracking_error(q_seg, td, tq)
        te_s = f"{te[0]:.3f}" if te else "-"
        per_motion[name] = {
            "pts": pts, "dur": exec_dur, "plan_dur": plan_dur, "creep": creep,
            "peak_v": float(np.abs(v).max()),
            "peak_a": float(np.abs(a).max()) if a is not None else float("nan"),
            "peak_j": float(np.abs(jk).max()) if jk is not None else float("nan"),
            "reversals": rev, "track_err": te[0] if te else None,
            "path_len": path_length(q_seg),
        }
        print(f"  {name:<12}{pts:>5}{plan_dur:>6.1f}{exec_dur:>6.1f}{creep:>7.1f}"
              f"{np.abs(v).max():>7.3f}"
              f"{(np.abs(a).max() if a is not None else 0):>7.2f}"
              f"{rev:>5}{te_s:>8}")

    return {"labels": labels, "completed": n_completed, "failures": failures,
            "outcome": outcome, "per_motion": per_motion, "trajs": trajs}


# ----------------------------------------------------------------------
# Cross-run consistency of the COMMANDED trajectories
# ----------------------------------------------------------------------
def compare_commanded(all_runs):
    print(f"\n{'=' * 78}\nCOMMANDED-TRAJECTORY CONSISTENCY (planner determinism)\n{'=' * 78}")
    motions = {}
    for rid, res in all_runs.items():
        if res is None:
            continue
        for m_idx, (td, tq) in res["trajs"].items():
            name = res["labels"].get(m_idx - 1, f"#{m_idx}")
            motions.setdefault(name, {})[rid] = (td, tq)

    for name in MOTIONS:
        runs = motions.get(name, {})
        if len(runs) < 2:
            print(f"\n  {name}: only {len(runs)} run(s) - no comparison")
            continue
        ids = sorted(runs)
        print(f"\n  {name} across runs {ids}:")
        ends = [runs[i][1][-1] for i in ids]
        lens = [path_length(runs[i][1]) for i in ids]
        durs = [runs[i][0][-1] for i in ids]
        print(f"    endpoints : " + " | ".join(
            f"r{i}: [{', '.join(f'{x:+.3f}' for x in e)}]" for i, e in zip(ids, ends)))
        print(f"    path len  : " + " | ".join(
            f"r{i}: {l:.3f} rad" for i, l in zip(ids, lens)))
        print(f"    duration  : " + " | ".join(
            f"r{i}: {d:.2f} s" for i, d in zip(ids, durs)))
        # Pairwise point-by-point deviation (resampled to a common length).
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                qa, qb = runs[ids[a]][1], runs[ids[b]][1]
                n = min(len(qa), len(qb))
                if n < 2:
                    continue
                dev = np.abs(qa[:n] - qb[:n]).max()
                end_dev = np.abs(qa[-1] - qb[-1]).max()
                tag = "  <-- DIFFERENT PATH" if dev > 0.05 else ""
                print(f"    r{ids[a]} vs r{ids[b]}: max pointwise dev {dev:.3f} rad, "
                      f"endpoint dev {end_dev:.3f} rad{tag}")


# ----------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------
def summary(all_runs):
    print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
    print(f"  {'run':<6}{'outcome':<12}{'motions':>8}{'failures':>10}")
    for rid, res in all_runs.items():
        if res is None:
            print(f"  {rid:<6}{'NO DATA':<12}")
            continue
        print(f"  {rid:<6}{res['outcome']:<12}{res['completed']:>8}"
              f"{len(res['failures']):>10}")

    print("\n  Creep per motion (executed - planned; >2 s means the arm could")
    print("  not follow the reference and finished under P-control):")
    for rid, res in all_runs.items():
        if res is None or not res["per_motion"]:
            continue
        parts = []
        for name in MOTIONS:
            m = res["per_motion"].get(name)
            if m:
                parts.append(f"{name}={m['creep']:.1f}s")
        print(f"    run {rid}: " + "  ".join(parts))

    print("\n  Jerk suspects (peak jerk > 20 rad/s^3 or reversals > 3):")
    found = False
    for rid, res in all_runs.items():
        if res is None:
            continue
        for name, m in res["per_motion"].items():
            if (m["peak_j"] > 20 and m["peak_j"] == m["peak_j"]) or m["reversals"] > 3:
                print(f"    run {rid} {name}: peak jerk {m['peak_j']:.1f} rad/s^3, "
                      f"{m['reversals']} reversals, peak acc {m['peak_a']:.2f} rad/s^2")
                found = True
    if not found:
        print("    none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", default="/tmp/jerk_diag")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    all_runs = {}
    for rid in range(1, args.runs + 1):
        rd = os.path.join(args.diag, f"run_{rid}")
        if not os.path.isdir(rd):
            print(f"run_{rid}: missing, skipped")
            all_runs[rid] = None
            continue
        all_runs[rid] = analyse_run(rd, rid)

    valid = {k: v for k, v in all_runs.items() if v}
    if len(valid) >= 2:
        compare_commanded(valid)
    summary(all_runs)


if __name__ == "__main__":
    main()
