#!/bin/bash
# verify_retrieval.sh - one clean launch: LOWER sequence, then UPPER.
#
# With the raised-target retry in place, the second sequence should now RUN
# instead of being refused. Expected:
#   1. LOWER runs all 6 motions and places the cube.
#   2. Sending "upper" starts a second sequence.
#   3. The second GRASP is retried at a higher target (the low pose is
#      unreachable), and the retry succeeds.
#   4. No 310-degree wrist flip: q5 must not swing more than ~3 rad.
#
# Usage: bash verify_retrieval.sh

set -o pipefail

WS=/home/reynaldo/Documents/panda_cabinet_placement/panda_ws
OUT=/tmp/verify_retrieval
PY=/usr/bin/python3

export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v miniconda3 | paste -sd:)
unset CONDA_DEFAULT_ENV 2>/dev/null || true
unset CONDA_PREFIX 2>/dev/null || true

source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
export DISPLAY=:77 MUJOCO_GL=glx

rm -rf "$OUT"; mkdir -p "$OUT"

count_in_log() {
  local n
  n=$(grep -c "$2" "$1" 2>/dev/null)
  echo "${n:-0}"
}

pkill -f "ros2 launch" 2>/dev/null
pkill -f mujoco_node 2>/dev/null
pkill -f motion_planner 2>/dev/null
pkill -f task_planner 2>/dev/null
pkill -f collision_checker 2>/dev/null
sleep 2

if ! pgrep -x Xvfb >/dev/null 2>&1; then
  setsid nohup Xvfb :77 -screen 0 1280x1024x24 +extension GLX +render -noreset \
    >/dev/null 2>&1 < /dev/null &
  sleep 4
fi

echo "[$(date +%H:%M:%S)] launching"
setsid nohup ros2 launch panda_collision_checker all_nodes.launch.py \
  > "$OUT/launch.log" 2>&1 < /dev/null &

for _ in $(seq 1 20); do
  sleep 3
  if grep -q "Task Planner Node initialized" "$OUT/launch.log" 2>/dev/null \
     && grep -q "Cube ID" "$OUT/launch.log" 2>/dev/null; then
    break
  fi
done

send_target() {
  local target="$1" want="$2"
  local before
  before=$(count_in_log "$OUT/launch.log" "motion completed")
  for _ in $(seq 1 15); do
    ros2 topic pub --once /drawer_target std_msgs/msg/String "{data: '$target'}" \
      >/dev/null 2>&1
    sleep 2
    grep -q "Drawer target set to ${target^^}" "$OUT/launch.log" 2>/dev/null && break
  done
  local waited=0
  while [ $waited -lt 260 ]; do
    local now
    now=$(count_in_log "$OUT/launch.log" "motion completed")
    [ "$now" -ge $((before + want)) ] && return 0
    sleep 5
    waited=$((waited + 5))
  done
  return 1
}

echo "[$(date +%H:%M:%S)] LOWER"
send_target lower 6
echo "[$(date +%H:%M:%S)] LOWER done ($(count_in_log "$OUT/launch.log" "motion completed") completions)"

echo "[$(date +%H:%M:%S)] UPPER (retrieval)"
send_target upper 6
echo "[$(date +%H:%M:%S)] UPPER done ($(count_in_log "$OUT/launch.log" "motion completed") completions)"

echo
echo "================ RESULT ================"
echo "completions   : $(count_in_log "$OUT/launch.log" "motion completed")"
echo "motions       : $(grep -oE 'Requested [A-Z_]+ motion' "$OUT/launch.log" | sed 's/Requested //;s/ motion//' | tr '\n' ' ')"
echo "retries       : $(count_in_log "$OUT/launch.log" "retrying")"
echo "IK unreachable: $(count_in_log "$OUT/launch.log" "IK_UNREACHABLE")"
echo "IK branch jump: $(count_in_log "$OUT/launch.log" "IK_BRANCH_JUMP")"
echo
echo "--- retry messages ---"
grep "retrying" "$OUT/launch.log" | sed 's/^/  /' | head -6
echo
echo "--- per-motion q5 (the joint that flipped) ---"
LC_ALL=C "$PY" - "$OUT" <<'PYEOF'
import re, sys
txt = open(sys.argv[1] + "/launch.log", errors="replace").read()
sols = re.findall(r"Selected IK solution: \[([^\]]+)\]", txt)
tgts = re.findall(r"Requested (\w+) motion plan", txt)
prev = None
for i, s in enumerate(sols):
    q = [float(x) for x in s.split(",")]
    name = tgts[i] if i < len(tgts) else "?"
    flag = ""
    if prev is not None and abs(q[4] - prev) > 3.0:
        flag = "  <-- q5 JUMP %.2f rad" % abs(q[4] - prev)
    print("  %-28s q5=%+7.3f%s" % (name, q[4], flag))
    prev = q[4]
PYEOF

pkill -f "ros2 launch" 2>/dev/null
pkill -f mujoco_node 2>/dev/null
pkill -f motion_planner 2>/dev/null
pkill -f task_planner 2>/dev/null
pkill -f collision_checker 2>/dev/null
echo "[$(date +%H:%M:%S)] done"
