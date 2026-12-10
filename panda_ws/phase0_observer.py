#!/usr/bin/env python3
"""Phase 0 diagnostic observer for the PLACE -> IDLE exit.

Read-only: subscribes to the running pipeline and records the geometry that
decides whether the retreat sweeps the fingers through the cube.

It does NOT publish anything and does NOT modify the pipeline.

Important: the cube is a FREE body in the MuJoCo scene, so forward kinematics
cannot move it. Its pose is therefore taken from the `cube_pose` topic, which
mujoco_node publishes straight from the simulator. The eef and fingers come
from forward kinematics on the joint states.

/motion_completed is counted so the phases can be labelled:
    1=SETUP  2=GRASP  3=PRE_PLACE  4=PLACE  5=IDLE

Usage (with the pipeline already running):
    /usr/bin/python3 phase0_observer.py

Outputs a table to stdout and a CSV next to this script.
"""

import csv
import os
import sys

import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

# Body names in the MuJoCo scene (verified).
EEF_BODY = "gripper0_eef"
FINGER_BODIES = ("gripper0_leftfinger", "gripper0_rightfinger")

# Cabinet geometry in world coordinates (assets/cabinet.xml, origin z=0.82).
CABINET_FRONT_Y = 0.150      # front opening plane
SHELF_1_BOTTOM_Z = 0.963
COMPARTMENT_FLOOR_Z = 0.850

# /motion_completed ordering for the lower-drawer sequence.
PHASE_NAMES = {1: "SETUP", 2: "GRASP", 3: "PRE_PLACE", 4: "PLACE", 5: "IDLE"}


class Phase0Observer(Node):
    def __init__(self):
        super().__init__("phase0_observer")

        self.env = None
        self._init_env()

        self.cube_pos = None
        self.joint_positions = None
        self.samples = []
        self.completed_count = 0
        self._sample_count = 0

        self.create_subscription(PoseStamped, "cube_pose", self._cube_cb, 10)
        self.create_subscription(
            JointState, "panda_joint_states", self._joint_cb, 10
        )
        self.create_subscription(Bool, "/motion_completed", self._completed_cb, 10)

        # Sample at 20 Hz, matching the simulator control loop.
        self.create_timer(0.05, self._sample)

        self.get_logger().info(
            "Phase 0 observer ready. Recording the whole sequence; "
            "the report focuses on PLACE -> IDLE."
        )

    # ------------------------------------------------------------------
    # MuJoCo scene, used only for forward kinematics
    # ------------------------------------------------------------------
    def _init_env(self):
        try:
            import robosuite  # noqa: F401
            import robosuite.environments.base as rbase
            import robosuite.utils.binding_utils as bu

            class _Vopt:
                def __init__(self):
                    self.geomgroup = np.zeros(6, dtype=np.uint8)
                    self.sitegroup = np.zeros(6, dtype=np.uint8)
                    self.flags = np.zeros(32, dtype=np.uint8)

            class _DummyCtx:
                def __init__(self, sim=None, *a, **k):
                    self.vopt = _Vopt()
                    self.scn = None
                    self.cam = None
                    self.con = None
                    if sim is not None:
                        sim._render_context_offscreen = self

                def free(self):
                    pass

                def update_offscreen(self, *a, **k):
                    pass

                def render(self, *a, **k):
                    return None

                def read_pixels(self, *a, **k):
                    return np.zeros((1, 1, 3), dtype=np.uint8)

                def set_camera(self, *a, **k):
                    pass

            rbase.MjRenderContextOffscreen = _DummyCtx
            bu.MjRenderContextOffscreen = _DummyCtx

            from panda_collision_checker.Panda_scene import PandaScene

            self.env = PandaScene(robots=["Panda"], render=False)
            self.env.reset()
            self.get_logger().info("MuJoCo scene loaded for forward kinematics.")
        except Exception as exc:  # pragma: no cover - diagnostic tool
            self.get_logger().error(
                f"Could not load the MuJoCo scene ({exc}). "
                "Falling back to cube_pose only; eef/finger data will be missing."
            )
            self.env = None

    # ------------------------------------------------------------------
    # Subscriptions
    # ------------------------------------------------------------------
    def _cube_cb(self, msg):
        self.cube_pos = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]
        )

    def _joint_cb(self, msg):
        if len(msg.position) >= 7:
            self.joint_positions = np.asarray(msg.position[:7], dtype=np.float64)

    def _completed_cb(self, msg):
        if not msg.data:
            return
        self.completed_count += 1
        name = PHASE_NAMES.get(self.completed_count, f"#{self.completed_count}")
        self.get_logger().info(
            f"/motion_completed #{self.completed_count} ({name}) "
            f"at sample {self._sample_count}"
        )

    # ------------------------------------------------------------------
    # Forward kinematics
    # ------------------------------------------------------------------
    def _fk(self, q):
        """Return eef and finger positions for joint configuration q.

        The cube is deliberately NOT read here: it is a free body, so writing
        the arm joints and calling forward() leaves it at its reset pose.
        """
        if self.env is None:
            return None
        model = self.env.sim.model
        data = self.env.sim.data
        data.qpos[self.env.robots[0]._ref_joint_pos_indexes] = q
        self.env.sim.forward()

        out = {"eef": np.array(data.body_xpos[model.body_name2id(EEF_BODY)])}
        for name in FINGER_BODIES:
            out[name] = np.array(data.body_xpos[model.body_name2id(name)])
        return out

    def _finger_gap(self, fk):
        if fk is None:
            return float("nan")
        return float(
            np.linalg.norm(fk[FINGER_BODIES[0]] - fk[FINGER_BODIES[1]])
        )

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    def _sample(self):
        if self.joint_positions is None or self.cube_pos is None:
            return

        fk = self._fk(self.joint_positions)
        if fk is None:
            return

        eef = fk["eef"]
        cube = self.cube_pos
        gap = self._finger_gap(fk)

        # Distance from each finger to the cube centre.
        finger_dists = [
            float(np.linalg.norm(fk[name] - cube)) for name in FINGER_BODIES
        ]

        self.samples.append(
            {
                "t": self._sample_count * 0.05,
                "phase": self.completed_count,
                "eef_x": eef[0],
                "eef_y": eef[1],
                "eef_z": eef[2],
                "cube_x": cube[0],
                "cube_y": cube[1],
                "cube_z": cube[2],
                "finger_gap": gap,
                "finger1_to_cube": finger_dists[0],
                "finger2_to_cube": finger_dists[1],
                "cube_minus_eef_y": cube[1] - eef[1],
                "cube_minus_eef_z": cube[2] - eef[2],
                "q1": self.joint_positions[0],
                "q2": self.joint_positions[1],
                "q3": self.joint_positions[2],
                "q4": self.joint_positions[3],
                "q5": self.joint_positions[4],
                "q6": self.joint_positions[5],
                "q7": self.joint_positions[6],
            }
        )
        self._sample_count += 1

        if self._sample_count % 40 == 0:
            self.get_logger().info(
                f"t={self._sample_count * 0.05:5.2f}s phase={self.completed_count}  "
                f"eef=({eef[0]:+.3f},{eef[1]:+.3f},{eef[2]:+.3f})  "
                f"cube=({cube[0]:+.3f},{cube[1]:+.3f},{cube[2]:+.3f})  "
                f"gap={gap:.4f}  "
                f"cube-eef_y={cube[1] - eef[1]:+.4f}"
            )

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    def report(self):
        if not self.samples:
            print("\nNo samples recorded. Did the sequence run?")
            return

        # PLACE -> IDLE window: samples taken after the 4th completion and
        # before the 5th.
        seg = [s for s in self.samples if s["phase"] == 4]
        if len(seg) < 2:
            print("\nNot enough samples in the PLACE -> IDLE segment; "
                  "reporting the whole run instead.")
            seg = self.samples

        first = seg[0]
        last = seg[-1]

        print("\n" + "=" * 78)
        print("PHASE 0 REPORT - PLACE -> IDLE exit geometry")
        print("=" * 78)
        print(f"total samples: {len(self.samples)}   "
              f"PLACE->IDLE segment: {len(seg)} samples "
              f"({len(seg) * 0.05:.1f} s)")

        print("\n--- 0. TRACKING SANITY (did anything actually move?) ---")
        q2s = [s["q2"] for s in self.samples]
        eef_ys = [s["eef_y"] for s in self.samples]
        cube_ys = [s["cube_y"] for s in self.samples]
        print(f"  q2 range over whole run  : {min(q2s):+.4f} .. {max(q2s):+.4f}")
        print(f"  eef y range over whole run: {min(eef_ys):+.4f} .. {max(eef_ys):+.4f}")
        print(f"  cube y range over whole run: {min(cube_ys):+.4f} .. {max(cube_ys):+.4f}")
        if max(cube_ys) - min(cube_ys) < 1e-6:
            print("  !! WARNING: the cube never moved at all. Either it was never")
            print("     grasped, or cube_pose is not being published.")

        print("\n--- 1. SIGN OF cube_y - eef_y (decides the retreat direction) ---")
        print(f"  at exit start : {first['cube_minus_eef_y']:+.4f} m")
        print(f"  at exit end   : {last['cube_minus_eef_y']:+.4f} m")
        if first["cube_minus_eef_y"] < 0:
            print("  => cube is at LOWER y than the eef.")
            print("     Retreating along -Y sweeps the fingers THROUGH the cube.")
            print("     Safe retreat direction: +Y (out of the cabinet).")
        else:
            print("  => cube is at HIGHER y than the eef.")
            print("     Retreating along +Y sweeps the fingers THROUGH the cube.")
            print("     Safe retreat direction: -Y.")

        print("\n--- 2. CUBE DISPLACEMENT DURING THE EXIT ---")
        d = np.array(
            [last["cube_x"] - first["cube_x"],
             last["cube_y"] - first["cube_y"],
             last["cube_z"] - first["cube_z"]]
        )
        print(f"  cube start : ({first['cube_x']:+.4f}, {first['cube_y']:+.4f}, {first['cube_z']:+.4f})")
        print(f"  cube end   : ({last['cube_x']:+.4f}, {last['cube_y']:+.4f}, {last['cube_z']:+.4f})")
        print(f"  displacement: ({d[0]:+.4f}, {d[1]:+.4f}, {d[2]:+.4f})  |d|={np.linalg.norm(d):.4f} m")
        if np.linalg.norm(d) > 0.005:
            print("  => the cube MOVED during the exit (it is being pushed).")
        else:
            print("  => the cube stayed put during the exit.")

        print("\n--- 3. EEF PATH DURING THE EXIT ---")
        print(f"  eef start : ({first['eef_x']:+.4f}, {first['eef_y']:+.4f}, {first['eef_z']:+.4f})")
        print(f"  eef end   : ({last['eef_x']:+.4f}, {last['eef_y']:+.4f}, {last['eef_z']:+.4f})")
        print(f"  eef delta : ({last['eef_x'] - first['eef_x']:+.4f}, "
              f"{last['eef_y'] - first['eef_y']:+.4f}, "
              f"{last['eef_z'] - first['eef_z']:+.4f})")

        ys = np.array([s["eef_y"] for s in seg])
        zs = np.array([s["eef_z"] for s in seg])
        print(f"  eef y range: {ys.min():+.4f} .. {ys.max():+.4f}")
        print(f"  eef z range: {zs.min():+.4f} .. {zs.max():+.4f}")
        if zs.max() > first["eef_z"] + 0.005:
            print(f"  => eef RISES by {zs.max() - first['eef_z']:.4f} m during the exit.")
        if ys.max() > first["eef_y"] + 0.005:
            print(f"  => eef moves DEEPER (+Y) by {ys.max() - first['eef_y']:.4f} m before leaving.")

        print("\n--- 4. FINGER GAP (is the gripper actually open?) ---")
        print(f"  gap at exit start : {first['finger_gap']:.4f} m")
        print(f"  gap at exit end   : {last['finger_gap']:.4f} m")
        print(f"  gap range         : {min(s['finger_gap'] for s in seg):.4f} .. "
              f"{max(s['finger_gap'] for s in seg):.4f} m")
        print("  (open ~0.08 m, closed ~0.001 m)")

        print("\n--- 5. FINGER-TO-CUBE DISTANCE (contact check) ---")
        f1 = [s["finger1_to_cube"] for s in seg]
        f2 = [s["finger2_to_cube"] for s in seg]
        print(f"  finger1 min distance to cube centre: {min(f1):.4f} m")
        print(f"  finger2 min distance to cube centre: {min(f2):.4f} m")
        print("  (cube half-diagonal ~0.054 m; below that means contact)")

        print("\n--- 6. CUBE POSITION vs CABINET ---")
        print(f"  cube y = {last['cube_y']:+.4f}  (front opening at y={CABINET_FRONT_Y:+.3f})")
        print(f"  cube z = {last['cube_z']:+.4f}  "
              f"(floor {COMPARTMENT_FLOOR_Z:.3f}, shelf bottom {SHELF_1_BOTTOM_Z:.3f})")
        inside = last["cube_y"] > CABINET_FRONT_Y
        print(f"  cube is {'INSIDE' if inside else 'OUTSIDE'} the cabinet")

        # CSV
        out_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "phase0_exit.csv")
        with open(out_csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.samples[0].keys()))
            writer.writeheader()
            writer.writerows(self.samples)
        print(f"\nRaw samples written to {out_csv}")
        print("=" * 78)


def main():
    rclpy.init()
    node = Phase0Observer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.report()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
