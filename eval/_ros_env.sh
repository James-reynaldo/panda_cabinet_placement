#!/bin/bash
# Source the ROS 2 Humble + workspace environment, then exec the given command.
#
# The parent shell may have conda base active; the conda shell function is not
# available inside a script, so miniconda is stripped from PATH directly.
# Otherwise ros2/colcon pick the conda python, which has no rclpy.
#
# Usage: bash eval/_ros_env.sh ros2 launch panda_collision_checker all_nodes.launch.py

export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v miniconda3 | paste -sd:)
unset CONDA_DEFAULT_ENV 2>/dev/null || true
unset CONDA_PREFIX 2>/dev/null || true

# Resolve the workspace from this script's own location, so the harness works
# from any checkout path and no absolute path is baked in.
EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(dirname "$EVAL_DIR")/panda_ws"

source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"

# MuJoCo needs a GL context even without a window. Xvfb must already be running
# on :77 (see eval/README.md).
export DISPLAY=:77
export MUJOCO_GL=glx

exec "$@"
