#!/bin/bash
set -e

source "/opt/ros/${ROS_DISTRO}/setup.bash"
if [ -f /opt/deps_ws/install/setup.bash ]; then
    source /opt/deps_ws/install/setup.bash
fi
if [ -f "${HOME}/ros2_ws/install/setup.bash" ]; then
    source "${HOME}/ros2_ws/install/setup.bash"
fi

exec "$@"
