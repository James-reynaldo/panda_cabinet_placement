# panda_cabinet_placement

A ROS 2 manipulation stack for a Franka Emika Panda arm in MuJoCo. The robot
picks a red cube off a table and places it into either the lower or the upper
compartment of a small cabinet.

The pipeline is split into four nodes so that each concern — simulation, task
sequencing, collision checking, and motion planning — can be tested and
debugged on its own. Motion planning runs in C++ against OMPL; everything else
is Python.

> **Status:** the motion pipeline is complete and working. The cube pose is
> read directly from the simulator; there is no perception stack yet.

---

## Demo

![The Panda arm picking up the cube and placing it in the cabinet](docs/demo.gif)

The arm moves to a pre-grasp pose, closes the gripper on the cube, carries it
to the drawer, releases it, retreats straight out of the compartment, and
returns to idle. Sending `upper` instead targets the upper compartment.

```bash
ros2 topic pub --once /drawer_target std_msgs/msg/String "{data: 'lower'}"
```

A higher-quality copy of the recording is in
[`docs/demo.mp4`](docs/demo.mp4) (H.264, 1280×796, 22 s).

---

## Architecture

```
                    /drawer_target (String: "lower" | "upper")
                                  │
                                  ▼
                        ┌───────────────────┐
                        │ task_planner_node │  state machine
                        └─────────┬─────────┘
                     /plan_motion │ ▲ trajectory
                                  ▼ │
                        ┌───────────────────┐        ┌───────────────────────┐
                        │   motion_planner  │───────▶│ collision_checker_node│
                        │   (C++ / OMPL)    │ /collision_check             │
                        └─────────┬─────────┘        └───────────────────────┘
                                  │ joint_trajectory
                                  ▼
                        ┌───────────────────┐
                        │    mujoco_node    │  robosuite + MuJoCo
                        └─────────┬─────────┘
                                  │ /motion_completed, cube_pose,
                                  │ panda_joint_states
                                  ▼
                            (back to task_planner_node)
```

### Nodes

| Node | Language | Role |
|---|---|---|
| `mujoco_node` | Python | Owns the robosuite environment. Steps the simulation, applies trajectories and gripper commands, publishes joint states and the cube pose, and signals `/motion_completed` once the arm has settled. |
| `task_planner_node` | Python | The state machine. Turns a drawer target into a sequence of pose requests, drives the gripper, and gates red-cube collision checking. |
| `collision_checker_node` | Python | Answers `/collision_check` for a joint configuration by testing the MuJoCo model for contacts. |
| `motion_planner` | C++ | Analytic IK (via `franka_ik_He.hpp`) plus OMPL RRT-Connect in joint space, then time-parameterises the path into a `JointTrajectory`. |

### Packages

| Package | Type | Contents |
|---|---|---|
| `panda_collision_checker` | `ament_python` | All four Python entry points, the robosuite scene, the collision checker, and the launch file. |
| `panda_planner` | `ament_cmake` | `motion_planner` and the IK header. |
| `panda_interfaces` | `ament_cmake` | The three service definitions. |

---

## Interfaces

### Topics

| Topic | Type | Direction |
|---|---|---|
| `/drawer_target` | `std_msgs/String` | in — `"lower"` or `"upper"` |
| `joint_trajectory` | `trajectory_msgs/JointTrajectory` | planner → simulator |
| `/gripper_command` | `std_msgs/Bool` | task planner → simulator (`true` = close) |
| `/motion_completed` | `std_msgs/Bool` | simulator → task planner |
| `cube_pose` | `geometry_msgs/PoseStamped` | simulator → task planner |
| `panda_joint_states` | `sensor_msgs/JointState` | simulator → planner |
| `panda_base_pose` | `geometry_msgs/PoseStamped` | simulator → planner |

### Services

| Service | Type | Purpose |
|---|---|---|
| `/plan_motion` | `panda_interfaces/PlanMotion` | Pose in → joint trajectory out. |
| `/collision_check` | `panda_interfaces/CollisionCheck` | Joint configuration → `collision_free`. |
| `/set_red_cube_collision_enabled` | `panda_interfaces/SetRedCubeCollisionEnabled` | Toggle cube contacts, so the gripper can close on it. |

`PlanMotion` returns a `message` field that distinguishes failure modes. Two
prefixes matter to callers:

- `IK_UNREACHABLE:` — no in-limit IK solution exists for the pose.
- `IK_BRANCH_JUMP:` — a solution exists, but only by swinging one joint through
  a huge arc.

---

## Task sequence

`task_planner_node` walks a fixed six-motion sequence per drawer target:

```
SETUP → GRASP → PRE_PLACE → PLACE → RETREAT → IDLE
```

| Motion | Target |
|---|---|
| `SETUP` | 0.20 m behind the cube, aligned with the grasp orientation |
| `GRASP` | 0.08 m behind the cube (fingers straddle it) |
| `PRE_PLACE` | 0.13 m in front of the drawer target |
| `PLACE` | the drawer target itself |
| `RETREAT` | 0.15 m straight back along −Y, out of the compartment |
| `IDLE` | a neutral pose clear of the cabinet |

Red-cube collision checking is disabled between `SETUP` and `RETREAT`, because
the gripper has to occupy the same space as the cube to pick it up. It is
re-enabled before the arm returns to idle.

---

## Requirements

- **ROS 2 Humble** (`/opt/ros/humble`)
- **robosuite 1.4.1** on `PYTHONPATH`
- **MuJoCo 3.9.0**
- **OMPL** (`ros-humble-ompl` or a system install)
- Python 3.10

```bash
sudo apt install ros-humble-ompl
pip install robosuite==1.4.1 mujoco==3.9.0
```

---

## Build

```bash
cd panda_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select panda_interfaces panda_planner panda_collision_checker
source install/setup.bash
```

Build `panda_interfaces` first — the other two depend on its generated service
headers.

---

## Run

```bash
source /opt/ros/humble/setup.bash
source panda_ws/install/setup.bash
ros2 launch panda_collision_checker all_nodes.launch.py
```

Then, in a second terminal:

```bash
ros2 topic pub --once /drawer_target std_msgs/msg/String "{data: 'lower'}"
```

### Headless

MuJoCo needs a GL context even without a window. Under Xvfb, launch it with
`setsid` — otherwise the X server is killed when the parent shell exits:

```bash
setsid nohup Xvfb :77 -screen 0 1280x1024x24 +extension GLX +render -noreset \
  >/dev/null 2>&1 < /dev/null & disown
export DISPLAY=:77 MUJOCO_GL=glx
```

### Manual control

```bash
ros2 run panda_collision_checker mujoco_node --ros-args \
  -p control_mode:=manual -p device_type:=keyboard
```

---

## Implementation notes

These are the non-obvious decisions, recorded because each one fixed a
specific failure.

### Trajectory timing

OMPL returns a geometric path with no notion of speed. Stamping every waypoint
0.1 s apart told the simulator to cover a 3 rad path in 0.1 s, which it cannot
do — the controller clips each step to ±0.1 rad, so the arm ran at the clip
limit and the trajectory finished long before its nominal duration.

Paths are now resampled at a fixed period and timestamped with a raised-cosine
(smoothstep) time scaling, sized to bound **both** velocity and acceleration:

```
T ≥ L·π / (2·v_max)          velocity
T ≥ √(L·π² / (2·a_max))      acceleration
```

Sizing from velocity alone makes the demanded acceleration `2v²/L`, which
explodes on short paths — a 0.39 rad grasp asked for 1.27 rad/s², the arm fell
behind, and every motion became fast-then-crawl. Bounding acceleration turned
each motion into a single smooth pass.

### Simulation-time playback

Trajectories are played back against `env.cur_time`, not wall clock. Under
Xvfb the simulation runs at roughly 0.5× realtime, so wall-clock playback
starved the trajectory and the arm never reached its targets.

### Motion completion

`/motion_completed` requires the arm to be within 0.01 rad of the target **and**
below 0.02 rad/s on every joint, sustained for 0.3 s. Position alone is not
enough — the arm passes through the target while still moving.

### Controller gain

The `JOINT_POSITION` controller is a pure P controller, so it settles with a
steady-state error proportional to load. At the robosuite default `kp = 50` the
arm stopped ~0.06 rad short — about 44 mm at the end effector, larger than the
40 mm cube. `kp = 500` brings that under a millimetre with no oscillation.

### IK branch selection

The Panda is redundant, so a pose usually has several joint-space solutions.
The solver sweeps the redundant wrist joint `q7` and prefers solutions that
keep every joint at least 0.1 rad from its limit. Two guards keep it from
picking a wildly different posture:

- **Margin penalty** — if honouring the safety margin costs more than 2× the
  joint travel of the closest in-limit solution, take the closer one.
- **Single-joint jump** — refuse any solution that would move one joint more
  than 3.0 rad. This catches the case the margin guard cannot see: when only
  *one* in-limit solution exists, the ratio is 1.0 and the margin guard never
  fires, even if that solution is a 5.4 rad wrist flip.

The task planner responds to a refused grasp by retrying from a higher target,
which moves the pose back onto the near IK branch.

### Geometry

Measured from the live model (world AABBs):

| Body | z range | Note |
|---|---|---|
| `table_collision` | 0.7500 – 0.8000 | table top |
| `cabinet_bottom` | 0.8000 – 0.8300 | lower compartment floor |
| `cabinet_shelf_1` | 0.9430 – 0.9670 | lower ceiling / upper floor |
| `cabinet_top` | 1.1200 – 1.1500 | upper ceiling |

The lower compartment is 113 mm tall and the cube is 100 mm, leaving 13 mm of
slack. The drawer front opening is at `y = 0.15`.

---

## Diagnostics

`panda_ws/` contains read-only tooling used to debug the pipeline. None of it is
needed to run the system.

| Script | Purpose |
|---|---|
| `jerk_observer.py` | Records joint states, cube pose, commanded trajectories, and events to CSV. |
| `run_jerk_diag.sh` | Runs N fresh launches and collects observer output per run. |
| `analyze_jerk.py` | Per-motion metrics: planned vs executed duration, peak velocity/acceleration/jerk, reversals, cube outcome. |
| `run_lower_upper_diag.sh` | Two launches, each doing LOWER then UPPER. |
| `analyze_lower_upper.py` | Isolates both GRASP motions and reports per-joint travel. |
| `verify_retrieval.sh` | Regression check: LOWER then UPPER must complete without a wrist flip. |
| `sweep_grasp_all.cpp` | Standalone IK enumeration for a pose. Build with `g++ -O2 -I src/panda_planner/include/panda_planner sweep_grasp_all.cpp -o /tmp/sweep_grasp_all`. |

---

## Known limitations

- **No perception.** The cube pose comes from the simulator. Replacing it with
  a camera estimate is the natural next step.
- **Fixed grasp orientation.** The gripper always approaches from the front
  with a fixed orientation derived from the cube's yaw. A cube rotated far from
  the nominal pose would need a different approach.
- **No drawer actuation.** The cabinet is static; the compartments are open
  shelves rather than drawers that slide.
- **Single cube, single target.** One object, one placement per sequence.
- **Retry only on GRASP.** If `PRE_PLACE` or `PLACE` fails for a reach reason,
  there is no equivalent fallback.

---

## License

MIT — see [LICENSE](LICENSE).
