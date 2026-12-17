#!/usr/bin/env python3
"""Minimal read-only observer for one evaluation run.

Subscribes to the simulator's cube pose and to the motion-completion signal and
writes them to CSV. It publishes nothing, so it cannot influence the pipeline.

It exits on its own after `--stop-after` completions plus a grace period, or
after `--timeout` seconds. On SIGTERM it flushes and exits cleanly, so the
orchestrator can stop it as soon as a run has been decided.

Outputs (in --out):
    cube.csv    wall_t, x, y, z          cube centre, straight from the sim
    events.csv  wall_t, kind, detail     completions, gripper, drawer target
    DONE | TIMEOUT                       marker file, contains elapsed seconds

Usage:
    python3 eval/observer.py --out /tmp/eval/run_1 --timeout 300
"""

import argparse
import csv
import os
import signal
import time

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, String


class EvalObserver(Node):
    def __init__(self, out_dir, timeout, stop_after=6, grace=3.0):
        super().__init__("eval_observer")
        self.out_dir = out_dir
        self.timeout = timeout
        self.stop_after = stop_after
        self.grace = grace

        self.t0 = time.time()
        self.done_at = None
        self.exited_reason = None
        self._stop_requested = False

        self.cube = []      # wall_t, x, y, z
        self.events = []    # wall_t, kind, detail
        self.completed = 0

        os.makedirs(out_dir, exist_ok=True)

        # Depth 50 so a busy observer never drops a message.
        self.create_subscription(PoseStamped, "cube_pose", self._cube, 50)
        self.create_subscription(Bool, "/motion_completed", self._completed, 50)
        self.create_subscription(Bool, "/gripper_command", self._gripper, 50)
        self.create_subscription(String, "/drawer_target", self._target, 50)

        self.create_timer(5.0, self._tick)
        self.get_logger().info(
            f"eval_observer recording to {out_dir} (timeout {timeout:.0f} s)")

    # -- callbacks: append only, keep them cheap -------------------------
    def _cube(self, msg):
        p = msg.pose.position
        self.cube.append([time.time(), p.x, p.y, p.z])

    def _completed(self, msg):
        if msg.data:
            self.completed += 1
            self.events.append([time.time(), "motion_completed", str(self.completed)])
            if self.completed >= self.stop_after and self.done_at is None:
                self.done_at = time.time()

    def _gripper(self, msg):
        self.events.append(
            [time.time(), "gripper", "CLOSE" if msg.data else "OPEN"])

    def _target(self, msg):
        self.events.append([time.time(), "drawer_target", msg.data])

    # -- periodic flush + exit conditions --------------------------------
    def _tick(self):
        self.flush()
        now = time.time()
        if self._stop_requested:
            self._finish("DONE" if self.done_at is not None else "TIMEOUT")
        elif self.done_at is not None and now - self.done_at >= self.grace:
            self._finish("DONE")
        elif now - self.t0 >= self.timeout:
            self._finish("TIMEOUT")

    def request_stop(self):
        self._stop_requested = True

    def _finish(self, tag):
        if self.exited_reason is not None:
            return
        self.exited_reason = tag
        self.flush()
        with open(os.path.join(self.out_dir, tag), "w") as fh:
            fh.write(f"{time.time() - self.t0:.1f}\n")
        self.get_logger().info(
            f"eval_observer finished ({tag}) after {time.time() - self.t0:.1f} s: "
            f"{len(self.cube)} cube samples, {self.completed} completions")

    def keep_running(self):
        return self.exited_reason is None

    def flush(self):
        def dump(path, header, rows):
            tmp = path + ".tmp"
            with open(tmp, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(header)
                w.writerows(rows)
            os.replace(tmp, path)

        dump(os.path.join(self.out_dir, "cube.csv"),
             ["wall_t", "x", "y", "z"], self.cube)
        dump(os.path.join(self.out_dir, "events.csv"),
             ["wall_t", "kind", "detail"], self.events)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--stop-after", type=int, default=6,
                    help="stop after this many /motion_completed messages "
                         "(6 = one full SETUP..IDLE sequence)")
    args = ap.parse_args()

    rclpy.init()
    node = EvalObserver(args.out, args.timeout, stop_after=args.stop_after)

    def _on_sigterm(signum, frame):
        node.request_stop()

    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)

    try:
        while node.keep_running() and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    except Exception as exc:  # never lose the data on an unexpected error
        print(f"observer error: {exc}")
    finally:
        node._finish("DONE" if node.done_at is not None else "TIMEOUT")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
