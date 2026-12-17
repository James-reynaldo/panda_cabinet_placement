#!/usr/bin/env python3
"""Read-only probe: print the world AABBs of the cabinet geoms and the cube.

Used once to derive the success criterion for eval/run_eval.py. It does not
modify the project; it only instantiates the scene and reads the model.

Usage:
    /usr/bin/python3 eval/probe_geometry.py
"""

import os
import sys

import numpy as np

# Resolve the workspace from this file's location, so no absolute path is baked
# in and the probe works from any checkout.
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.join(os.path.dirname(HERE), "panda_ws")
sys.path.insert(0, os.path.join(WS, "src", "panda_collision_checker"))

from panda_collision_checker.Panda_scene import PandaScene  # noqa: E402


def main():
    env = PandaScene(
        robots=["Panda"],
        env_configuration="default",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    env.reset()

    model = env.sim.model
    data = env.sim.data

    print("=== cabinet geoms (world AABB) ===")
    for gid in range(model.ngeom):
        name = model.geom_id2name(gid)
        if not name:
            continue
        if not any(k in name for k in ("bottom", "shelf", "top", "back", "left", "right")):
            continue
        # geom_xpos is the geom centre in world coordinates
        centre = data.geom_xpos[gid]
        size = model.geom_size[gid]
        lo = centre - size
        hi = centre + size
        print(f"{name:<12} x {lo[0]:+.4f}..{hi[0]:+.4f}  "
              f"y {lo[1]:+.4f}..{hi[1]:+.4f}  "
              f"z {lo[2]:+.4f}..{hi[2]:+.4f}")

    print("\n=== cube ===")
    cube_id = model.body_name2id("red_cube_main")
    print("cube body pos:", np.round(data.body_xpos[cube_id], 4))
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] != cube_id:
            continue
        centre = data.geom_xpos[gid]
        size = model.geom_size[gid]
        print(f"  geom {model.geom_id2name(gid)}: "
              f"x {centre[0]-size[0]:+.4f}..{centre[0]+size[0]:+.4f}  "
              f"y {centre[1]-size[1]:+.4f}..{centre[1]+size[1]:+.4f}  "
              f"z {centre[2]-size[2]:+.4f}..{centre[2]+size[2]:+.4f}")

    print("\n=== table ===")
    for gid in range(model.ngeom):
        name = model.geom_id2name(gid)
        if name and "table" in name:
            centre = data.geom_xpos[gid]
            size = model.geom_size[gid]
            print(f"{name:<18} z {centre[2]-size[2]:+.4f}..{centre[2]+size[2]:+.4f}")


if __name__ == "__main__":
    main()
