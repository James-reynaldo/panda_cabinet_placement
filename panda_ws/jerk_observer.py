#!/usr/bin/env python3
"""Jerk diagnostic observer - records ONE pipeline run, read-only.

Subscribes to everything needed to analyse motion smoothness and run-to-run
consistency:

  panda_joint_states  actual arm configuration (one message per control step,
                      i.e. per 0.05 s of simulation time)
  cube_pose           cube position (free body, read straight from the sim)
  joint_trajectory    the COMMANDED trajectory for each motion
  /motion_completed   motion boundaries
  /gripper_command    gripper open/close events
  /drawer_target      the run trigger

It never publishes anything. It writes four CSVs into --out:

  samples.csv       wall_t, q1..q7                     (actual, per control step)
  cube.csv          wall_t, x, y, z
  trajectories.csv wall_t, motion, point, t, q1..q7    (commanded)
  events.csv        wall_t, kind, detail, value

It exits by itself once the 6th motion completes (full sequence) plus a short
grace period, or after --timeout seconds, and touches DONE or TIMEOUT so the
orchestrator knows the run is finished.

Usage:
    /usr/bin/python3 jerk_observer.py --out /tmp/jerk_diag/run_1 --timeout 240
"""

import argparse
import csv
import os
import time

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from trajectory_msgs.msg import JointTrajectory


class JerkObserver(Node):
    def __init__(self, out_dir, timeout, grace=5.0, stop_after=6):
        super().__init__("jerk_observer")
        self.out_dir = out_dir
        self.timeout = timeout
        self.grace = grace
        self.stop_after = stop_after
        self.t0 = time.time()
        self.done_at = None
        self.exited_reason = None

        self.samples = []   # wall_t + 7 joint positions
        self.cube = []      # wall_t + xyz
        self.trajs = []     # wall_t, motion, point idx, t + 7 positions
        self.events = []    # wall_t, kind, detail, value
        self.completed = 0
        self.traj_count = 0

        os.makedirs(out_dir, exist_ok=True)

        # Depth 50: never drop a message because the observer is busy.
        self.create_subscription(JointState, "panda_joint_states", self._js, 50)
        self.create_subscription(PoseStamped, "cube_pose", self._cube, 50)
        self.create_subscription(JointTrajectory, "joint_trajectory", self._traj, 50)
        self.create_subscription(Bool, "/motion_completed", self._completed, 50)
        self.create_subscription(Bool, "/gripper_command", self._gripper, 50)
        self.create_subscription(String, "/drawer_target", self._target, 50)

        self.create_timer(5.0, self._tick)
        self.get_logger().info(
            f"jerk_observer recording to {out_dir} (timeout {timeout:.0f} s)")

    # ------------------------------------------------------------------
    # Callbacks: append only, keep them cheap so nothing gets dropped.
    # ------------------------------------------------------------------
    def _js(self, msg):
        if len(msg.position) >= 7:
            self.samples.append(
                [time.time()] + [float(x) for x in msg.position[:7]])

    def _cube(self, msg):
        p = msg.pose.position
        self.cube.append([time.time(), p.x, p.y, p.z])

    def _traj(self, msg):
        self.traj_count += 1
        wall = time.time()
        # Best-effort motion index: completions so far + 1. The analyzer
        # re-labels from the launch log, this is only a cross-check.
        motion = self.completed + 1
        self.events.append(
            [wall, "trajectory", str(motion), str(len(msg.points))])
        for i, pt in enumerate(msg.points):
            if len(pt.positions) < 7:
                continue
            t = pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9
            self.trajs.append(
                [wall, motion, i, t]
                + [float(x) for x in pt.positions[:7]])

    def _completed(self, msg):
        if msg.data:
            self.completed += 1
            self.events.append(
                [time.time(), "motion_completed", str(self.completed), "0"])
            if self.completed >= self.stop_after and self.done_at is None:
                self.done_at = time.time()
                self.get_logger().info(
                    "%d motions completed; recording %d samples, "
                    "stopping in %.0f s"
                    % (self.completed, len(self.samples), self.grace))

    def _gripper(self, msg):
        self.events.append(
            [time.time(), "gripper", "CLOSE" if msg.data else "OPEN", "0"])

    def _target(self, msg):
        self.events.append([time.time(), "drawer_target", msg.data, "0"])

    # ------------------------------------------------------------------
    # Periodic flush + exit conditions
    # ------------------------------------------------------------------
    def _tick(self):
        self.flush()
        now = time.time()
        if self.done_at is not None and now - self.done_at >= self.grace:
            self._finish("DONE")
        elif now - self.t0 >= self.timeout:
            self._finish("TIMEOUT")

    def _finish(self, tag):
        if self.exited_reason is not None:
            return
        self.exited_reason = tag
        self.flush()
        with open(os.path.join(self.out_dir, tag), "w") as fh:
            fh.write(f"{time.time() - self.t0:.1f}\n")
        self.get_logger().info(
            f"observer finished ({tag}) after {time.time() - self.t0:.1f} s: "
            f"{len(self.samples)} samples, {self.traj_count} trajectories, "
            f"{self.completed} completions")

    def keep_running(self):
        return self.exited_reason is None

    def flush(self):
        def dump(path, header, rows):
            with open(path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(header)
                w.writerows(rows)

        base = self.out_dir
        dump(os.path.join(base, "samples.csv"),
             ["wall_t", "q1", "q2", "q3", "q4", "q5", "q6", "q7"],
             self.samples)
        dump(os.path.join(base, "cube.csv"),
             ["wall_t", "x", "y", "z"], self.cube)
        dump(os.path.join(base, "trajectories.csv"),
             ["wall_t", "motion", "point", "t",
              "q1", "q2", "q3", "q4", "q5", "q6", "q7"],
             self.trajs)
        dump(os.path.join(base, "events.csv"),
             ["wall_t", "kind", "detail", "value"], self.events)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--stop-after", type=int, default=6,
                    help="stop after this many /motion_completed messages "
                         "(6 = one sequence, 12 = two sequences)")
    args = ap.parse_args()

    rclpy.init()
    node = JerkObserver(args.out, args.timeout, stop_after=args.stop_after)
    try:
        while node.keep_running() and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # never lose the data on an unexpected error
        print(f"observer error: {exc}")
    finally:
        node._finish("DONE" if node.done_at is not None else "TIMEOUT")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
