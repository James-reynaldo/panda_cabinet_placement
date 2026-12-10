#!/bin/bash
# run_lower_upper_diag.sh - 2 fresh pipeline launches, each doing LOWER -> UPPER.
#
# Reproduces the reported bug: after the LOWER sequence finishes, sending UPPER
# makes the arm rotate almost 360 degrees when it tries to grasp the cube again,
# instead of just moving forward.
#
# Each run gets a clean simulation (no reset service, so the whole pipeline is
# relaunched), a jerk_observer recording everything, and two triggers:
#   t=0    "lower"  -> full LOWER sequence (6 motions)
#   t=+N   "upper"  -> full UPPER sequence (6 motions)
#
# The observer stops itself after 12 motion completions (two full sequences) or
# on timeout.
#
# Output: /tmp/lu_diag/run_N/{launch.log,observer.log,*.csv,DONE|TIMEOUT}
#
# Usage: bash run_lower_upper_diag.sh

set -o pipefail

WS=/home/reynaldo/Documents/panda_cabinet_placement/panda_ws
OUT=/tmp/lu_diag
PY=/usr/bin/python3

# Strip miniconda from PATH: the conda shell function is unavailable in a
# script, and colcon/ros2 would otherwise pick the conda python (no rclpy).
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v miniconda3 | paste -sd:)
unset CONDA_DEFAULT_ENV 2>/dev/null || true
unset CONDA_PREFIX 2>/dev/null || true

source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
export DISPLAY=:77 MUJOCO_GL=glx

mkdir -p "$OUT"
git -C "$WS" rev-parse HEAD > "$OUT/head.txt" 2>/dev/null

cleanup_pipeline() {
  pkill -f "ros2 launch" 2>/dev/null
  pkill -f mujoco_node 2>/dev/null
  pkill -f motion_planner 2>/dev/null
  pkill -f task_planner 2>/dev/null
  pkill -f collision_checker 2>/dev/null
  sleep 2
}

# Count matching lines. `grep -c` prints 0 AND exits 1 when there are no
# matches, so `grep -c ... || echo 0` yields "0\n0" and breaks arithmetic.
count_in_log() {
  local n
  n=$(grep -c "$2" "$1" 2>/dev/null)
  echo "${n:-0}"
}

# Publish a target until the task planner confirms it, then wait for the
# sequence to finish. `ros2 topic pub --once` is fire-and-forget and races the
# task planner's subscription creation, so a single publish can be dropped.
send_target() {
  local dir="$1" target="$2" want="$3"
  local before
  before=$(count_in_log "$dir/launch.log" "motion completed")

  for _ in $(seq 1 15); do
    ros2 topic pub --once /drawer_target std_msgs/msg/String "{data: '$target'}" \
      >/dev/null 2>&1
    sleep 2
    if grep -q "Drawer target set to ${target^^}" "$dir/launch.log" 2>/dev/null; then
      echo "  [$target] acknowledged"
      break
    fi
  done

  # Wait for `want` more completions (or give up after 200 s).
  local waited=0
  while [ $waited -lt 200 ]; do
    local now
    now=$(count_in_log "$dir/launch.log" "motion completed")
    if [ "$now" -ge $((before + want)) ]; then
      echo "  [$target] sequence done ($now completions total)"
      return 0
    fi
    sleep 5
    waited=$((waited + 5))
  done
  echo "  [$target] TIMED OUT waiting for $want completions"
  return 1
}

for RUN in 1 2; do
  DIR="$OUT/run_$RUN"
  rm -rf "$DIR"
  mkdir -p "$DIR"

  cleanup_pipeline
  pkill -f jerk_observer.py 2>/dev/null
  sleep 1

  if ! pgrep -x Xvfb >/dev/null 2>&1; then
    setsid nohup Xvfb :77 -screen 0 1280x1024x24 +extension GLX +render -noreset \
      >/dev/null 2>&1 < /dev/null &
    sleep 4
  fi

  echo "[$(date +%H:%M:%S)] run $RUN: launching pipeline"
  setsid nohup ros2 launch panda_collision_checker all_nodes.launch.py \
    > "$DIR/launch.log" 2>&1 < /dev/null &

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
    echo "[$(date +%H:%M:%S)] run $RUN: pipeline did not come up"
    echo "INIT_FAILED" > "$DIR/TIMEOUT"
    cleanup_pipeline
    continue
  fi

  # 12 completions = two full sequences; 420 s covers both plus slack.
  setsid nohup "$PY" "$WS/jerk_observer.py" --out "$DIR" --timeout 420 \
    --stop-after 12 > "$DIR/observer.log" 2>&1 < /dev/null &
  sleep 4

  echo "[$(date +%H:%M:%S)] run $RUN: LOWER sequence"
  send_target "$DIR" lower 6

  echo "[$(date +%H:%M:%S)] run $RUN: UPPER sequence"
  send_target "$DIR" upper 6

  # Let the observer flush and exit.
  WAITED=0
  while pgrep -f jerk_observer.py >/dev/null 2>&1 && [ $WAITED -lt 60 ]; do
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
