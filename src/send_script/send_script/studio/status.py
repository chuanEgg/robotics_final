"""The robot's state for the window, as one JSON line about twice a second (only listens).

{"robot": bool (feedback is arriving), "run", "pause", "estop", "error", "error_text", "listen",
 "link", "speed" (%), "tcp_ok" (the robot's tool is the bare flange), "camera" (image_talker is up)}"""
import json
import math
import signal
import sys
import time

TCP_TOL_M = 0.002       # tool pose vs flange pose: further apart = a tool (the pen tip) is still set
FRESH_S = 2.5


def emit(d):
    sys.stdout.write(json.dumps(d) + '\n')
    sys.stdout.flush()


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        import rclpy
        from tm_msgs.msg import FeedbackState
    except ImportError as exc:
        emit({'robot': False, 'problem': 'ROS is not set up here (%s). Start with interface.sh' % exc})
        return 1
    rclpy.init()
    node = rclpy.create_node('studio_status')
    last = {'msg': None, 't': 0.0}

    def on_fb(msg):
        last['msg'], last['t'] = msg, time.monotonic()
    node.create_subscription(FeedbackState, 'feedback_states', on_fb, 10)
    said = 0.0
    try:
        while True:
            rclpy.spin_once(node, timeout_sec=0.1)
            now = time.monotonic()
            if now - said < 0.5:
                continue
            said = now
            m = last['msg']
            if m is None or now - last['t'] > FRESH_S:
                emit({'robot': False})
                continue
            emit({'robot': True, 'run': bool(m.project_run), 'pause': bool(m.project_pause),
                  'estop': bool(m.e_stop), 'error': bool(m.robot_error), 'error_code': int(m.error_code),
                  'error_text': str(m.error_content), 'listen': bool(m.is_sct_connected),
                  'link': bool(m.robot_link), 'speed': int(m.project_speed),
                  'tcp_ok': math.dist(list(m.tool_pose)[:3], list(m.tool0_pose)[:3]) < TCP_TOL_M,
                  'camera': node.count_publishers('techman_image') > 0})
    except (KeyboardInterrupt, SystemExit, BrokenPipeError):
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
