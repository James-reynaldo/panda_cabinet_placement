#!/usr/bin/env python3
"""Repeat the panda_cabinet_placement pipeline N times and measure it.

Each run gets a fresh launch (there is no reset service), a single
/drawer_target trigger, and a hard timeout. Hanging processes are killed by
process group. Nothing in the project is modified.

Per run it records:
  * target compartment (lower / upper, alternating so both are used equally)
  * success (see SUCCESS CRITERION below)
  * OMPL RRT-Connect planning time in ms, taken from OMPL's own log line
    "RRTConnect: Solution found in X seconds"
  * total wall-clock duration of the run
  * the phase that failed, if any

SUCCESS CRITERION (approved by the project owner):
  A run succeeds only if ALL of the following hold:
    1. the state machine reached IDLE (all six motions completed), and
    2. the final cube pose from the simulator lies inside the target
       compartment, and
    3. the run did not hit its timeout.
  Compartment bounds are the measured world AABBs of the cabinet geoms:
      interior footprint   |x| < 0.16,  0.16 < y < 0.44
      lower compartment    0.82 < z < 0.963
      upper compartment    0.957 < z < 1.14
  The lower z bound is ~30 mm below the compartment floor because the cube
  sinks into it under MuJoCo soft contacts (measured resting centre: 0.8799
  lower, 1.0169 upper).

Usage:
    python3 eval/run_eval.py                 # 20 runs
    python3 eval/run_eval.py --runs 4        # 4 runs
    python3 eval/run_eval.py --runs 20 --timeout 300 --out eval/results
"""

import argparse
import csv
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
WS = os.path.join(PROJECT, "panda_ws")
ENV_WRAPPER = os.path.join(HERE, "_ros_env.sh")
OBSERVER = os.path.join(HERE, "observer.py")
PYTHON = "/usr/bin/python3"

LAUNCH_PKG = "panda_collision_checker"
LAUNCH_FILE = "all_nodes.launch.py"

# --- success criterion (measured geometry, see module docstring) ----------
CUBE_X_ABS_MAX = 0.16
CUBE_Y_MIN = 0.16
CUBE_Y_MAX = 0.44
COMPARTMENT_Z = {
    "lower": (0.82, 0.963),
    "upper": (0.957, 1.14),
}

# --- log patterns ---------------------------------------------------------
RE_OMPL_SOLVE = re.compile(r"Solution found in ([0-9.]+) seconds")
RE_PLAN_REQUEST = re.compile(
    r"Requested (\w+) motion plan: frame_id=")
RE_PLAN_RESPONSE = re.compile(
    r"Plan response for (\w+): success=(True|False), message=(.*?), "
    r"trajectory_points=(\d+)")
RE_PLAN_FAILED = re.compile(r"(\w+) motion plan failed; resetting to idle state")
RE_SERVICE_RECV = re.compile(r"Received /plan_motion request: position")
RE_SERVICE_DONE = re.compile(r"Published joint trajectory on 'joint_trajectory'")
RE_TARGET_ACK = re.compile(r"Drawer target set to (LOWER|UPPER) drawer")
RE_READY_TASK = "Task Planner Node initialized"
RE_READY_SIM = "Cube ID:"
RE_IDLE_DONE = "Idle motion completed."

# Log phase names -> the five phases the report asks for.
PHASE_ALIASES = {
    "SETUP": "SETUP",
    "GRASP": "GRASP",
    "PRE_PLACE_IN_LOWER_DRAWER": "PRE_PLACE",
    "PRE_PLACE": "PRE_PLACE",
    "PLACE_IN_LOWER_DRAWER": "PLACE",
    "PLACE": "PLACE",
    "RETREAT": "RETREAT",
    "IDLE": "IDLE",
}
PHASE_ORDER = ["SETUP", "GRASP", "PRE_PLACE", "PLACE", "RETREAT", "IDLE"]


# --------------------------------------------------------------------------
# process helpers
# --------------------------------------------------------------------------
def kill_group(proc, name, grace=3.0):
    """Terminate a process and its whole process group, then SIGKILL."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    deadline = time.time() + grace
    while time.time() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.1)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def sweep_stale():
    """Kill anything left over from a previous run.

    Only the four pipeline executables and the observer are matched, so an
    unrelated ros2 process on the machine is not touched.
    """
    patterns = [
        "ros2 launch panda_collision_checker",
        "panda_collision_checker/mujoco_node",
        "panda_collision_checker/task_planner_node",
        "panda_collision_checker/collision_checker_node",
        "panda_planner/motion_planner",
        "eval/observer.py",
    ]
    for pat in patterns:
        subprocess.run(["pkill", "-f", pat],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2.0)


def ensure_xvfb():
    """MuJoCo needs a GL context even headless. Start Xvfb on :77 if absent."""
    if subprocess.run(["pgrep", "-x", "Xvfb"],
                      stdout=subprocess.DEVNULL).returncode == 0:
        return True
    subprocess.Popen(
        ["setsid", "nohup", "Xvfb", ":77", "-screen", "0", "1280x1024x24",
         "+extension", "GLX", "+render", "-noreset"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL, start_new_session=True)
    time.sleep(4.0)
    return subprocess.run(["pgrep", "-x", "Xvfb"],
                          stdout=subprocess.DEVNULL).returncode == 0


def read_log(path):
    try:
        with open(path, "r", errors="replace") as fh:
            return fh.read()
    except FileNotFoundError:
        return ""


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------
def run_once(run_no, target, out_dir, timeout, ready_timeout=90.0):
    """Execute one pipeline run. Returns a dict of measurements."""
    os.makedirs(out_dir, exist_ok=True)
    launch_log = os.path.join(out_dir, "launch.log")
    observer_log = os.path.join(out_dir, "observer.log")

    result = {
        "run": run_no,
        "target": target,
        "success": False,
        "planning_ms_median": "",
        "planning_ms_max": "",
        "planning_ms_all": "",
        "planning_ms_by_phase": "",
        "n_plans": 0,
        "run_duration_s": "",
        "failure_phase": "",
        "failure_reason": "",
        "cube_final_x": "",
        "cube_final_y": "",
        "cube_final_z": "",
        "completions": 0,
    }

    sweep_stale()

    t_start = time.time()
    launch_proc = None
    obs_proc = None
    try:
        # ---- launch the pipeline -------------------------------------
        with open(launch_log, "w") as log_fh:
            launch_proc = subprocess.Popen(
                ["bash", ENV_WRAPPER, "ros2", "launch", LAUNCH_PKG, LAUNCH_FILE],
                stdout=log_fh, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)

        # ---- wait until both the planner and the simulator are up -----
        ready = False
        deadline = time.time() + ready_timeout
        while time.time() < deadline:
            if launch_proc.poll() is not None:
                break
            text = read_log(launch_log)
            if RE_READY_TASK in text and RE_READY_SIM in text:
                ready = True
                break
            time.sleep(2.0)

        if not ready:
            result["failure_phase"] = "SETUP"
            result["failure_reason"] = "pipeline did not come up (launch failed)"
            result["run_duration_s"] = round(time.time() - t_start, 1)
            return result

        # ---- start the observer --------------------------------------
        with open(observer_log, "w") as obs_fh:
            obs_proc = subprocess.Popen(
                [PYTHON, OBSERVER, "--out", out_dir,
                 "--timeout", str(timeout)],
                stdout=obs_fh, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
        time.sleep(3.0)

        # ---- publish the drawer target until it is acknowledged -------
        # `ros2 topic pub --once` is fire-and-forget: it waits for its own
        # subscription to match, not the task planner's. If the planner has
        # not created its subscription yet the message is dropped and the run
        # sits at "No drawer target defined yet" forever.
        acked = False
        ack_deadline = time.time() + 45.0
        while time.time() < ack_deadline:
            subprocess.run(
                ["bash", ENV_WRAPPER, "ros2", "topic", "pub", "--once",
                 "/drawer_target", "std_msgs/msg/String",
                 "{data: '%s'}" % target],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=30)
            time.sleep(2.0)
            if RE_TARGET_ACK.search(read_log(launch_log)):
                acked = True
                break

        if not acked:
            result["failure_phase"] = "SETUP"
            result["failure_reason"] = "drawer target never acknowledged"
            result["run_duration_s"] = round(time.time() - t_start, 1)
            return result

        # ---- wait for the sequence to finish or time out --------------
        # The observer exits by itself after 6 completions + grace, or on its
        # own timeout. Poll the marker files it writes.
        done_marker = os.path.join(out_dir, "DONE")
        timeout_marker = os.path.join(out_dir, "TIMEOUT")
        wait_deadline = time.time() + timeout + 30.0
        while time.time() < wait_deadline:
            if os.path.exists(done_marker) or os.path.exists(timeout_marker):
                break
            if obs_proc.poll() is not None:
                break
            time.sleep(2.0)

        result["run_duration_s"] = round(time.time() - t_start, 1)

        # ---- stop the observer, then the pipeline --------------------
        kill_group(obs_proc, "observer")
        obs_proc = None
        kill_group(launch_proc, "launch")
        launch_proc = None
        sweep_stale()

        # ---- analyse -------------------------------------------------
        text = read_log(launch_log)
        analyse(result, text, out_dir, target)
        return result

    finally:
        kill_group(obs_proc, "observer")
        kill_group(launch_proc, "launch")
        sweep_stale()


def analyse(result, text, out_dir, target):
    """Fill in planning times, completions, cube pose and failure phase."""
    # ---- OMPL RRT-Connect solve times --------------------------------
    solve_s = [float(x) for x in RE_OMPL_SOLVE.findall(text)]
    if solve_s:
        ms = [v * 1000.0 for v in solve_s]
        result["n_plans"] = len(ms)
        result["planning_ms_median"] = round(statistics.median(ms), 1)
        result["planning_ms_max"] = round(max(ms), 1)
        result["planning_ms_all"] = ";".join(f"{v:.1f}" for v in ms)

    # ---- per-phase solve times ---------------------------------------
    # The planner logs one solve line per motion, in the order the motions
    # were requested, so the i-th solve belongs to the i-th requested phase.
    requested = [PHASE_ALIASES.get(m, m) for m in RE_PLAN_REQUEST.findall(text)]
    if solve_s and len(requested) == len(solve_s):
        result["planning_ms_by_phase"] = ";".join(
            f"{p}:{v * 1000.0:.1f}" for p, v in zip(requested, solve_s))
    else:
        result["planning_ms_by_phase"] = ""

    # ---- completions -------------------------------------------------
    # The task planner logs one "<Phase> motion completed." per finished
    # motion, so this counts how far the six-motion sequence got.
    result["completions"] = len(re.findall(r"motion completed\.", text))
    reached_idle = RE_IDLE_DONE in text

    # ---- failure phase ----------------------------------------------
    # The last phase the planner was asked for, and the first one that failed.
    failed = [PHASE_ALIASES.get(m, m) for m in RE_PLAN_FAILED.findall(text)]
    failed_resp = [PHASE_ALIASES.get(m, m)
                   for m, ok, _msg, _n in RE_PLAN_RESPONSE.findall(text)
                   if ok == "False"]

    if failed or failed_resp:
        result["failure_phase"] = (failed or failed_resp)[0]
        # Capture the planner's own message for the first failure.
        for m, ok, msg, _n in RE_PLAN_RESPONSE.findall(text):
            if ok == "False":
                result["failure_reason"] = msg.strip()[:160]
                break
    elif not reached_idle:
        # Never failed outright but never finished either: report the phase it
        # was last working on.
        result["failure_phase"] = requested[-1] if requested else "SETUP"
        result["failure_reason"] = "sequence did not reach IDLE (timeout)"

    # ---- final cube pose --------------------------------------------
    cube_path = os.path.join(out_dir, "cube.csv")
    final = None
    try:
        with open(cube_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            last = rows[-1]
            final = (float(last["x"]), float(last["y"]), float(last["z"]))
    except (FileNotFoundError, KeyError, ValueError):
        pass

    if final is None:
        result["failure_reason"] = (result["failure_reason"] or
                                    "no cube pose recorded")
        return

    result["cube_final_x"] = round(final[0], 4)
    result["cube_final_y"] = round(final[1], 4)
    result["cube_final_z"] = round(final[2], 4)

    # ---- success criterion ------------------------------------------
    z_lo, z_hi = COMPARTMENT_Z[target]
    in_compartment = (
        abs(final[0]) < CUBE_X_ABS_MAX
        and CUBE_Y_MIN < final[1] < CUBE_Y_MAX
        and z_lo < final[2] < z_hi
    )
    result["success"] = bool(reached_idle and in_compartment)

    if not result["success"] and not result["failure_reason"]:
        if not in_compartment:
            # The sequence ran to completion but the cube did not end up in the
            # target compartment. PLACE is the phase that decides where the
            # cube is released, so that is the phase to report.
            result["failure_phase"] = "PLACE"
            result["failure_reason"] = (
                f"cube ended outside the {target} compartment "
                f"({final[0]:+.3f}, {final[1]:+.3f}, {final[2]:+.3f})")
        else:
            result["failure_phase"] = "IDLE"
            result["failure_reason"] = "sequence did not reach IDLE"


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------
def summarise(results, csv_path):
    n = len(results)
    ok = [r for r in results if r["success"]]
    print()
    print("=" * 72)
    if n:
        print(f"RUNS: {n}    SUCCESSES: {len(ok)}    "
              f"RATE: {100.0 * len(ok) / n:.1f}%")
    else:
        print("no runs")
    print("=" * 72)

    print("\nper compartment:")
    for target in ("lower", "upper"):
        sub = [r for r in results if r["target"] == target]
        if not sub:
            continue
        good = sum(1 for r in sub if r["success"])
        print(f"  {target:<6} {good}/{len(sub)}  "
              f"({100.0 * good / len(sub):.1f}%)")

    # Planning time: pooled over every individual RRT-Connect solve in every
    # run that produced at least one. A run with no solve line contributes
    # nothing - it is not counted as 0 ms.
    all_ms = []
    for r in results:
        if r["planning_ms_all"]:
            all_ms.extend(float(v) for v in r["planning_ms_all"].split(";"))
    print("\nRRT-Connect planning time (individual solves):")
    if all_ms:
        print(f"  solves measured : {len(all_ms)}")
        print(f"  median          : {statistics.median(all_ms):.1f} ms")
        print(f"  mean            : {statistics.mean(all_ms):.1f} ms")
        print(f"  max             : {max(all_ms):.1f} ms")
        print(f"  min             : {min(all_ms):.1f} ms")
        if len(all_ms) > 1:
            print(f"  stdev           : {statistics.stdev(all_ms):.1f} ms")
    else:
        print("  NOT MEASURABLE - no OMPL solve line in any run")

    # Per-run medians, which is what a single run would report.
    # Values may arrive as strings when the CSV is re-read, so coerce.
    per_run = [float(r["planning_ms_median"]) for r in results
               if r["planning_ms_median"] not in ("", None)]
    if per_run:
        print(f"\n  per-run median of medians: "
              f"{statistics.median(per_run):.1f} ms")
        maxima = [float(r["planning_ms_max"]) for r in results
                  if r["planning_ms_max"] not in ("", None)]
        if maxima:
            print(f"  per-run max of maxima    : {max(maxima):.1f} ms")

    # Per-phase breakdown. The planner logs one solve per motion, so the
    # i-th solve belongs to the i-th requested phase.
    by_phase = {p: [] for p in PHASE_ORDER}
    for r in results:
        for entry in (r.get("planning_ms_by_phase") or "").split(";"):
            if ":" not in entry:
                continue
            phase, val = entry.split(":", 1)
            if phase in by_phase:
                by_phase[phase].append(float(val))
    if any(by_phase.values()):
        print("\n  per phase (individual solves):")
        print(f"    {'phase':<11}{'n':>4}{'median':>10}{'mean':>10}{'max':>10}")
        for phase in PHASE_ORDER:
            vals = by_phase[phase]
            if not vals:
                continue
            print(f"    {phase:<11}{len(vals):>4}"
                  f"{statistics.median(vals):>10.1f}"
                  f"{statistics.mean(vals):>10.1f}"
                  f"{max(vals):>10.1f}")

    durations = [float(r["run_duration_s"]) for r in results
                 if r["run_duration_s"] not in ("", None)]
    if durations:
        print(f"\nrun duration: median {statistics.median(durations):.0f} s, "
              f"max {max(durations):.0f} s")

    print("\nfailure phases:")
    fails = [r for r in results if not r["success"]]
    if not fails:
        print("  none")
    else:
        counts = {}
        for r in fails:
            key = r["failure_phase"] or "UNKNOWN"
            counts[key] = counts.get(key, 0) + 1
        for phase, c in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  {phase:<10} {c}")
        print("\n  reasons:")
        for r in fails:
            print(f"    run {r['run']:>2} ({r['target']}): "
                  f"{r['failure_phase'] or '?'} - {r['failure_reason']}")

    print(f"\nCSV: {csv_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20,
                    help="number of runs (default 20)")
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="per-run timeout in seconds (default 300)")
    ap.add_argument("--out", default=os.path.join(HERE, "results"),
                    help="output directory (default eval/results)")
    args = ap.parse_args()

    if not os.path.exists(os.path.join(WS, "install", "setup.bash")):
        sys.exit(f"workspace not built: {WS}/install/setup.bash missing")

    if not ensure_xvfb():
        sys.exit("could not start Xvfb on :77")

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "eval_results.csv")

    # Record what was measured, so the numbers can be reproduced.
    head = subprocess.run(["git", "-C", PROJECT, "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", PROJECT, "status", "--short"],
                           capture_output=True, text=True).stdout.strip()
    with open(os.path.join(args.out, "provenance.txt"), "w") as fh:
        fh.write(f"git HEAD: {head}\n")
        fh.write(f"working tree dirty: {'yes' if dirty else 'no'}\n")
        if dirty:
            fh.write(dirty + "\n")
        fh.write(f"runs: {args.runs}\n")
        fh.write(f"timeout per run: {args.timeout} s\n")
        fh.write(f"started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.write("seed: none - the project exposes no seed parameter and "
                 "OMPL seeds its RNG from the clock\n")

    fields = ["run", "target", "success", "planning_ms_median",
              "planning_ms_max", "planning_ms_all", "planning_ms_by_phase",
              "n_plans", "run_duration_s", "failure_phase", "failure_reason",
              "cube_final_x", "cube_final_y", "cube_final_z", "completions"]

    results = []
    print(f"running {args.runs} trials, timeout {args.timeout:.0f} s each")
    print(f"output: {args.out}\n")

    for i in range(args.runs):
        # Alternate so both compartments are used equally often.
        target = "lower" if i % 2 == 0 else "upper"
        run_no = i + 1
        run_dir = os.path.join(args.out, f"run_{run_no:02d}")
        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir)

        print(f"[{time.strftime('%H:%M:%S')}] run {run_no}/{args.runs} "
              f"({target}) ...", end=" ", flush=True)
        r = run_once(run_no, target, run_dir, args.timeout)
        results.append(r)
        print(f"{'OK' if r['success'] else 'FAIL'}  "
              f"{r['run_duration_s']}s  "
              f"plan_med={r['planning_ms_median'] or '-'}ms  "
              f"{'' if r['success'] else r['failure_phase'] + ': ' + r['failure_reason']}")

        # Write the CSV after every run so a crash does not lose the data.
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(results)

    summarise(results, csv_path)


if __name__ == "__main__":
    main()
