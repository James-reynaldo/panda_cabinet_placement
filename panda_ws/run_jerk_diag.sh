#!/bin/bash
# run_jerk_diag.sh - 5 fresh pipeline launches, each targeting the UPPER drawer.
#
# Every run gets a clean simulation (there is no reset service, so the whole
# pipeline is relaunched), a jerk_observer recording everything, and a single
# /drawer_target "upper" trigger. The observer stops itself when the sequence
# finishes (or times out); this script then tears everything down and starts
# the next run.
#
# Output: /tmp/jerk_diag/run_N/{launch.log,observer.log,samples.csv,cube.csv,
#         trajectories.csv,events.csv,DONE|TIMEOUT}
#
# Usage: bash run_jerk_diag.sh
# NOTE: no `set -u` - /opt/ros/humble/setup.bash references unset variables.

set -o pipefail

WS=/home/reynaldo/Documents/panda_cabinet_placement/panda_ws
OUT=/tmp/jerk_diag
PY=/usr/bin/python3

# --- environment -----------------------------------------------------------
# The parent shell may have conda base active; the conda shell function is not
# available inside a script, so strip miniconda from PATH directly. Otherwise
# ros2/colcon pick the conda python, which has no rclpy.
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v miniconda3 | paste -sd:)
unset CONDA_DEFAULT_ENV 2>/dev/null || true
unset CONDA_PREFIX 2>/dev/null || true

source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
export DISPLAY=:77 MUJOCO_GL=glx

mkdir -p "$OUT"
git -C "$WS" rev-parse HEAD > "$OUT/head.txt" 2>/dev/null
git -C "$WS" status --short > "$OUT/gitstatus.txt" 2>/dev/null

cleanup_pipeline() {
  pkill -f "ros2 launch" 2>/dev/null
  pkill -f mujoco_node 2>/dev/null
  pkill -f motion_planner 2>/dev/null
  pkill -f task_planner 2>/dev/null
  pkill -f collision_checker 2>/dev/null
  sleep 2
}

for RUN in 1 2 3 4 5; do
  DIR="$OUT/run_$RUN"
  rm -rf "$DIR"
  mkdir -p "$DIR"

  cleanup_pipeline
  pkill -f jerk_observer.py 2>/dev/null
  sleep 1

  # Xvfb must survive this script; setsid+disown detaches it (see repo memory).
  if ! pgrep -x Xvfb >/dev/null 2>&1; then
    setsid nohup Xvfb :77 -screen 0 1280x1024x24 +extension GLX +render -noreset \
      >/dev/null 2>&1 < /dev/null &
    sleep 4
  fi

  echo "[$(date +%H:%M:%S)] run $RUN: launching pipeline"
  setsid nohup ros2 launch panda_collision_checker all_nodes.launch.py \
    > "$DIR/launch.log" 2>&1 < /dev/null &

  # Wait for both the task planner and the simulator to be up.
  READY=0
  for _ in $(seq 1 20); do
    sleep 3
    if grep -q "Task Planner Node initialized" "$DIR/launch.log" 2>/dev/null \
       && grep -q "Cube ID" "$DIR/launch.log" 2>/dev/null; then
      READY=1
      break
    fi
  done
  if [ "$READY" != 1 ]; then
    echo "[$(date +%H:%M:%S)] run $RUN: pipeline did not come up; skipping"
    echo "INIT_FAILED" > "$DIR/TIMEOUT"
    cleanup_pipeline
    continue
  fi

  setsid nohup "$PY" "$WS/jerk_observer.py" --out "$DIR" --timeout 240 \
    > "$DIR/observer.log" 2>&1 < /dev/null &
  sleep 4

  # Publish the trigger until the task planner confirms it received it.
  #
  # `ros2 topic pub --once` is fire-and-forget: it waits for its OWN
  # subscription to be matched, not the task planner's. If the task planner
  # has not finished creating its subscription yet the message is simply
  # dropped, and the run sits at "No drawer target defined yet" forever.
  # That silently wasted 2 of 5 trials in the first diagnostic.
  echo "[$(date +%H:%M:%S)] run $RUN: sending UPPER target"
  TRIGGERED=0
  for _ in $(seq 1 15); do
    ros2 topic pub --once /drawer_target std_msgs/msg/String "{data: 'upper'}" \
      >/dev/null 2>&1
    sleep 2
    if grep -q "Drawer target set to UPPER" "$DIR/launch.log" 2>/dev/null; then
      TRIGGERED=1
      break
    fi
  done
  if [ "$TRIGGERED" != 1 ]; then
    echo "[$(date +%H:%M:%S)] run $RUN: trigger never acknowledged; skipping"
    echo "TRIGGER_FAILED" > "$DIR/TIMEOUT"
    pkill -f jerk_observer.py 2>/dev/null
    cleanup_pipeline
    continue
  fi
  echo "[$(date +%H:%M:%S)] run $RUN: trigger acknowledged"

  # The observer exits on its own (6 completions or its 240 s timeout).
  WAITED=0
  while pgrep -f jerk_observer.py >/dev/null 2>&1 && [ $WAITED -lt 300 ]; do
    sleep 5
    WAITED=$((WAITED + 5))
  done
  pkill -f jerk_observer.py 2>/dev/null
  cleanup_pipeline

  STATUS=PARTIAL
  [ -f "$DIR/DONE" ] && STATUS=COMPLETE
  echo "[$(date +%H:%M:%S)] run $RUN: finished ($STATUS)"
done

echo "[$(date +%H:%M:%S)] ALL RUNS COMPLETE"
