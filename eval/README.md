# Evaluation: success rate and RRT-Connect planning time

Measures how often `panda_cabinet_placement` actually places the red cube in the
requested compartment, and how long OMPL's RRT-Connect takes to plan each
motion. Nothing in the project is modified — the harness only launches it,
publishes the trigger, and reads logs and topics.

---

## Quick start

```bash
cd panda_cabinet_placement

# 20 runs (default), 300 s timeout each, results in eval/results/
python3 eval/run_eval.py

# fewer runs
python3 eval/run_eval.py --runs 4

# custom timeout / output directory
python3 eval/run_eval.py --runs 20 --timeout 300 --out eval/results
```

The script starts Xvfb on `:77` itself if it is not already running, so no
manual headless setup is needed. A run takes roughly 150 s, so 20 runs is about
50 minutes.

---

## Success criterion

A run counts as a **success only if all three conditions hold**:

1. **The state machine reached `IDLE`** — all six motions
   (`SETUP → GRASP → PRE_PLACE → PLACE → RETREAT → IDLE`) completed.
2. **The final cube pose from the simulator lies inside the target
   compartment.** The pose is read from the `cube_pose` topic, which
   `mujoco_node` publishes straight from the MuJoCo model — there is no
   perception stack, so this is ground truth.
3. **The run did not hit its timeout.**

The compartment bounds are the measured world AABBs of the cabinet geoms
(`eval/probe_geometry.py` prints them):

| Bound | Value |
|---|---|
| interior footprint | `\|x\| < 0.16`, `0.16 < y < 0.44` |
| lower compartment | `0.82 < z < 0.963` |
| upper compartment | `0.957 < z < 1.14` |

The lower z bound sits ~30 mm below the compartment floor (`z = 0.8500`)
because the cube sinks into it under MuJoCo soft contacts. Measured resting
cube centres are `z ≈ 0.8799` (lower) and `z ≈ 1.0169` (upper), both well
inside their bands.

This is deliberately strict: a run that reaches `IDLE` but leaves the cube
outside the compartment is counted as a **failure**.

---

## What is measured

| Column | Meaning |
|---|---|
| `run` | run number, 1-based |
| `target` | `lower` or `upper`; alternates so both are used equally often |
| `success` | `True` / `False`, per the criterion above |
| `planning_ms_median` | median RRT-Connect solve time over the run's motions, ms |
| `planning_ms_max` | slowest single RRT-Connect solve in the run, ms |
| `planning_ms_all` | every individual solve time in the run, `;`-separated, ms |
| `planning_ms_by_phase` | the same solves labelled by motion, `PHASE:ms;...` |
| `n_plans` | how many solves were logged in the run |
| `run_duration_s` | wall-clock duration of the whole run, launch to teardown |
| `failure_phase` | `SETUP`, `GRASP`, `PRE_PLACE`, `PLACE`, `RETREAT`, `IDLE` |
| `failure_reason` | the planner's own message, or why the run was cut short |
| `cube_final_x/y/z` | final cube centre from the simulator |
| `completions` | number of `<Phase> motion completed.` lines in the log |

### Where the planning time comes from

OMPL logs its own solve time, one line per successful plan:

```
[motion_planner-4] Info:    RRTConnect: Solution found in 0.060895 seconds
```

That is the RRT-Connect solve itself — it excludes IK, the collision check of
the goal configuration, path simplification, and time parameterisation. The
harness parses exactly this line. If a run produces no such line, its planning
time is left **empty**, not zero, and the run is reported as not measurable.

---

## Results (measured 2026-12-17)

20 runs, 10 per compartment, 300 s timeout each, git `a6b7e1f`.

| Metric | Value |
|---|---|
| Runs | 20 |
| Successes | **20 / 20 (100.0 %)** |
| Success rate, lower | 10 / 10 (100.0 %) |
| Success rate, upper | 10 / 10 (100.0 %) |
| RRT-Connect solves measured | 120 (6 per run) |
| **Median planning time** | **44.0 ms** |
| Mean planning time | 410.5 ms |
| Max planning time | 4277.3 ms |
| Min planning time | 14.1 ms |
| Median run duration | 131 s |
| Max run duration | 146 s |
| Failure phases | none |

Every run ended with the cube resting at the same pose in the target
compartment — `z = 0.8799` for the lower, `z = 1.0169` for the upper — and all
six motions completed.

### Planning time is bimodal, not uniform

The median hides a strong per-motion split. Broken down by phase:

| Phase | n | median | mean | max |
|---|---|---|---|---|
| SETUP | 20 | 54.1 ms | 56.6 ms | 110.8 ms |
| GRASP | 20 | 27.9 ms | 30.4 ms | 66.8 ms |
| PRE_PLACE | 20 | 37.6 ms | 39.7 ms | 78.2 ms |
| **PLACE** | 20 | **1021.6 ms** | 1153.0 ms | 4277.3 ms |
| **RETREAT** | 20 | **804.7 ms** | 1158.0 ms | 4104.2 ms |
| IDLE | 20 | 25.1 ms | 25.1 ms | 37.1 ms |

`PLACE` and `RETREAT` are 20–40× slower than the other four motions. This is a
real property of the problem, not a measurement artefact: those two motions
start and end deep inside the cabinet, where the arm is close to its joint
limits and most sampled configurations are in collision. The planner log shows
it directly — a typical `PLACE` creates ~200 RRT states (197 on the start tree)
before finding a path, while `GRASP` and `IDLE` need 4–5.

So the honest single number depends on what is being claimed:

- **44.0 ms** — median over all 120 solves (what the summary prints).
- **30.8 ms** — median over the four unconstrained motions only.
- **~1 s** — typical for the two motions inside the cabinet.

The resume line uses the 44.0 ms figure, since that is the median over every
RRT-Connect solve actually performed.

### Reproducibility caveat

The success rate is 100 % across 20 runs, but the runs are **not seeded** (see
below), so this is an empirical result for this machine and this commit, not a
guarantee. The cube's final pose was identical to 4 decimal places in all 20
runs, which is expected: the cube starts from a fixed pose and the placement
target is fixed, so only the planner's random sampling varies.

---

## Reproducibility: no seed

**The project exposes no seed parameter.** There is no `seed` argument in any
node, launch file, or service, and `motion_planner.cpp` never calls
`ompl::RNG::setSeed()`. OMPL's `RNG()` constructor "always sets a different
random seed", so RRT-Connect samples differently on every run.

Consequently the runs are **not** bit-for-bit repeatable. What is repeatable is
the setup: the cube always starts at the same pose (`[-0.2, 0.0, 0.825]`, set
in `Panda_scene._reset_internal`), the arm always starts from the same
configuration, and the target alternates deterministically. Only the planner's
random sampling varies. `eval/results/provenance.txt` records the git commit
and the fact that no seed was used.

---

## Limitations

Read these before quoting the numbers.

1. **No seed.** The project exposes no seed parameter and the planner never
   calls `ompl::RNG::setSeed()`, so RRT-Connect samples differently on every
   run. The 20/20 result is an empirical measurement for this commit on this
   machine, not a reproducible guarantee. See the section above.

2. **Simulation only.** Everything is measured in MuJoCo through robosuite.
   There is no real robot, no perception stack, and no camera: the cube pose
   comes straight from the simulator model. The numbers say nothing about
   performance on physical hardware, where sensing noise, calibration error and
   contact uncertainty would all apply.

3. **The success criterion was defined for this evaluation.** The project
   itself has no success criterion — `task_planner_node` only logs
   `"Idle motion completed."`, which says the state machine finished, not that
   the cube landed where it should. The criterion used here (final cube pose
   inside the target compartment, read from `cube_pose`) was agreed with the
   project owner specifically for this measurement and is implemented in
   `run_eval.py`. It is not a pre-existing project feature, so a different
   criterion would give a different success rate.

4. **One task, one object.** A single red cube and a single placement per run.
   The result does not generalise to other objects, grasp orientations, or
   cluttered scenes.

5. **Timing is host-dependent.** Planning times were measured on one machine
   under Xvfb. Absolute milliseconds will differ on other hardware; the
   relative split between the motions (see above) is the more portable
   observation.

---

## Robustness

- Every run gets a fresh `ros2 launch` — there is no reset service, so the
  whole pipeline is relaunched.
- Each run has a hard timeout (`--timeout`, default 300 s). The observer exits
  on its own after six completions plus a grace period, or on its timeout.
- Processes are started in their own session and killed by **process group**
  (`SIGTERM`, then `SIGKILL`), so a hung node cannot leak into the next run.
- A stale-process sweep runs before and after every run. It matches only the
  four pipeline executables and the observer, never unrelated ROS processes.
- The CSV is rewritten after every run, so a crash does not lose earlier data.
- A run that crashes, fails, or cannot be measured is counted as a **failure**
  with the reason recorded — never silently dropped.

---

## Files

| File | Purpose |
|---|---|
| `run_eval.py` | the harness: N runs, CSV, summary |
| `observer.py` | read-only node recording `cube_pose` and `/motion_completed` |
| `_ros_env.sh` | sources ROS 2 Humble + the workspace, strips conda from `PATH` |
| `probe_geometry.py` | one-off: prints cabinet and cube world AABBs |
| `results/eval_results.csv` | the measurements |
| `results/run_NN/` | per-run `launch.log`, `observer.log`, `cube.csv`, `events.csv` |
| `results/provenance.txt` | git commit, run count, timeout, seed note |

---

## Reading the summary

The script prints, at the end:

- number of runs, successes (absolute and percent)
- success rate per compartment
- median / mean / max / min / stdev of the individual RRT-Connect solve times
- median and max run duration
- the most frequent failure phase, plus every failure with its reason

Planning statistics are pooled over **individual solves**, not per run, so a
run with six motions contributes six samples. The per-run median is also
reported, since that is what a single run would show.
