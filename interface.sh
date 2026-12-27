#!/usr/bin/env bash
set -e

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" != --practice ]]; then
    ros_setup="/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
    if [[ ! -r "$ros_setup" ]]; then
        printf 'ROS 2 setup file not found: %s\n' "$ros_setup" >&2
        exit 1
    fi
    source "$ros_setup"
    if [[ -f "$HOME/colcon_ws/install/setup.bash" ]]; then
        source "$HOME/colcon_ws/install/setup.bash"
    fi
fi

export PYTHONPATH="$here/src/send_script${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m send_script.studio "$@"
