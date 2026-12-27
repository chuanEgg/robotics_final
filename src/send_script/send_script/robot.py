"""TM5 robot interface over the tm_driver ROS 2 services/topics.

TMRobot  - the real robot: send_script / set_io services, /feedback_states,
           techman_image (published when the TMflow vision job runs).
DryRobot - prints what would be sent; images come from a file. No ROS.

SendScript only queues a command on the robot, so every move is followed by
waiting on /feedback_states until the tool pose is at the target and the
joints have stopped. The gripper is only switched after that.
"""
import math
import time

from . import params as P
from . import vision


class RobotError(RuntimeError):
    pass


class ImageTimeout(RobotError):
    """The vision job was accepted but its image did not arrive."""


def fmt_pose(p):
    return ', '.join('%.2f' % v for v in p)


def move_script(pose, linear, speed):
    cmd = 'Line' if linear else 'PTP'
    return '%s("CPP",%s,%d,%d,0,false)' % (cmd, fmt_pose(pose), int(speed), P.ACCEL_MS)


def line_script(pose, speed_mms, accel_ms, blend_mm):
    """Line at constant absolute speed (mm/s) with a blend radius (whole mm).
    TM Expression Editor 9.7: Line("CAR", pose, speed, accel_time, blend, precise)."""
    return 'Line("CAR",%s,%d,%d,%d,false)' % (fmt_pose(pose), int(round(speed_mms)),
                                              int(accel_ms), int(round(blend_mm)))


def circle_script(via, end, speed_mms, accel_ms):
    """TMScript I664 §13.12. Zero arc angle ends at the specified endpoint."""
    return 'Circle("CAP",{%s},{%s},%d,%d,0,0,false)' % (
        fmt_pose(via), fmt_pose(end), int(round(speed_mms)), int(accel_ms))


def angle_err(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def check_target(pose):
    if len(pose) != 6 or not all(math.isfinite(v) for v in pose):
        raise RobotError('Bad pose %s' % pose)
    if pose[2] < P.Z_MIN - 1e-6:
        raise RobotError('Target Z %.1f below Z_MIN %.1f' % (pose[2], P.Z_MIN))


class DryRobot:
    """Same interface as TMRobot; prints commands. capture() returns image_file."""

    def __init__(self, image_file=None, log=print):
        self.image_file = image_file
        self.log = log
        self.pose_now = list(P.PHOTO_POSE)

    def move(self, pose, linear=False, speed=P.SPEED_TRAVEL):
        check_target(pose)
        self.log('[dry] ' + move_script(pose, linear, speed))
        self.pose_now = list(pose)

    def gripper(self, close):
        self.log('[dry] set_io %s' % ('CLOSE' if close else 'OPEN'))

    # queued pen motions (see TMRobot)
    verbose = False

    def queue_lines(self, moves):
        """moves: list of (pose, speed_mm_s, blend_mm)."""
        for pose, speed, blend in moves:
            check_target(pose)
            if self.verbose:
                self.log('[dry] ' + line_script(pose, speed, P.PEN_ACCEL_MS, blend))
            self.pose_now = list(pose)

    def queue_tag(self, tag):
        if self.verbose:
            self.log('[dry] QueueTag(%d)' % tag)
        return 0.0

    def wait_tag(self, tag, t_sent, final_pose, min_s=0.0, timeout_s=P.MOVE_TIMEOUT_S):
        return 'dry'

    def line(self, pose, speed_mms, accel_ms=None, pos_tol=None, quiet=False):
        check_target(pose)
        self.log('[dry] ' + line_script(pose, speed_mms,
                                        P.PEN_ACCEL_MS if accel_ms is None else accel_ms, 0))
        self.pose_now = list(pose)

    def stop(self):
        self.log('[dry] StopAndClearBuffer()')

    def capture(self, job=None):
        self.log('[dry] Vision_DoJob(%s)' % (job or P.VISION_JOB))
        if not self.image_file:
            raise RobotError('dry run needs --image to "capture"')
        import cv2
        img = cv2.imread(self.image_file)
        if img is None:
            raise RobotError('cannot read %s' % self.image_file)
        return img

    def current_pose(self):
        return list(self.pose_now)

    def wait(self, seconds):
        pass

    def shutdown(self):
        pass


class TMRobot:
    def __init__(self, node_name='hw3_part_e'):
        import rclpy
        from sensor_msgs.msg import Image
        from tm_msgs.msg import FeedbackState
        from tm_msgs.srv import SendScript, SetIO
        self._rclpy = rclpy
        self._SendScript, self._SetIO = SendScript, SetIO
        if not rclpy.ok():
            # no rclpy SIGINT handler: it shuts the ROS context down on Ctrl-C, and
            # then stop() can no longer send StopAndClearBuffer to the arm
            try:
                from rclpy.signals import SignalHandlerOptions
                rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
            except ImportError:
                rclpy.init()
        self.node = rclpy.create_node(node_name)
        self.log = self.node.get_logger().info
        self.warn = self.node.get_logger().warn
        self.fb = None
        self.fb_time = 0.0
        self._img_msg = None
        self._img_time = 0.0
        self.script_cli = self.node.create_client(SendScript, 'send_script')
        self.io_cli = self.node.create_client(SetIO, 'set_io')
        self.node.create_subscription(FeedbackState, 'feedback_states', self._on_fb, 10)
        self.node.create_subscription(Image, 'techman_image', self._on_img, 1)
        self._tag_done = {}                       # QueueTag number -> time reported
        try:
            from tm_msgs.msg import StaResponse
            self.node.create_subscription(StaResponse, 'sta_response', self._on_sta, 10)
        except ImportError:
            pass
        for cli, name in ((self.script_cli, 'send_script'), (self.io_cli, 'set_io')):
            while not cli.wait_for_service(timeout_sec=1.0):
                self.log('waiting for %s service (is tm_driver running?)' % name)
        t0 = time.monotonic()
        while self.fb is None:
            self.spin(0.1)
            if time.monotonic() - t0 > 5.0:
                raise RobotError('no /feedback_states received')
        self.check_status()
        sp = getattr(self.fb, 'project_speed', 100)
        if sp != 100:
            self.warn('project speed is %d%%: every motion runs at %d%% of the commanded speed '
                      '(timeouts are scaled to match)' % (sp, sp))

    # -- ROS plumbing -------------------------------------------------------
    def _on_fb(self, msg):
        self.fb = msg
        self.fb_time = time.monotonic()

    def _on_sta(self, msg):
        # TMSTA SubCmd 01 = QueueTag finished: subdata "<tag>,true"
        if msg.subcmd.strip() != '01':
            return
        parts = [p.strip() for p in msg.subdata.split(',')]
        try:
            tag = int(parts[0])
        except (ValueError, IndexError):
            return
        if any(p.lower() == 'true' for p in parts[1:]):
            self._tag_done[tag] = time.monotonic()

    def _on_img(self, msg):
        self._img_msg = msg
        self._img_time = time.monotonic()

    def spin(self, t=0.05):
        self._rclpy.spin_once(self.node, timeout_sec=t)

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.spin(min(0.05, max(0.0, end - time.monotonic())))

    def _call(self, cli, req, what, timeout=5.0):
        fut = cli.call_async(req)
        end = time.monotonic() + timeout
        while not fut.done():
            if time.monotonic() > end:
                raise RobotError('%s: no response (robot state unknown, check TMflow)' % what)
            self.spin(0.02)
        res = fut.result()
        if res is None or not res.ok:
            raise RobotError('%s rejected by the robot' % what)

    def check_status(self):
        if time.monotonic() - self.fb_time > 2.0:
            # nothing was spun while we waited (e.g. at an input() prompt):
            # catch up on the queued feedback before calling it stale
            end = time.monotonic() + 1.0
            while time.monotonic() - self.fb_time > 0.5 and time.monotonic() < end:
                self.spin(0.05)
            if time.monotonic() - self.fb_time > 2.0:
                raise RobotError('/feedback_states is stale')
        f = self.fb
        if f.e_stop:
            raise RobotError('emergency stop is pressed')
        if f.robot_error:
            raise RobotError('robot error %s: %s%s' % (f.error_code, f.error_content, self._error_details(f)))
        # the Listen-node flag drops out briefly now and then; only a lasting
        # disconnect is an error (e-stop / robot error above stay immediate)
        now = time.monotonic()
        if f.is_sct_connected:
            self._sct_lost = None
        else:
            self._sct_lost = getattr(self, '_sct_lost', None) or now
            if now - self._sct_lost > 2.0:
                raise RobotError('Listen node not connected (is the TMflow project running?)')

    @staticmethod
    def _error_details(f):
        """What the controller reported alongside the error. It sometimes sends code 0 and
        no text; the force, torques and safety flags then tell a contact stop from a motion fault."""
        def nums(v, k=1.0):
            return '[%s]' % ', '.join('%.1f' % (x * k) for x in list(v)) if len(v) else '-'
        try:
            return (' | TCP force %s, joint torque %s, joints %s deg, safeguard %s, project running %s, '
                    'script CPERR %s, data error %s'
                    % (nums(f.tcp_force), nums(f.joint_tor), nums(f.joint_pos, P.FB_ANG_TO_DEG),
                       f.safetyguard_a, f.project_run, f.tmscript_cperr, f.tmscript_dataerr))
        except (AttributeError, TypeError):
            return ''

    # -- state ----------------------------------------------------------------
    def current_pose(self):
        tp = list(self.fb.tool_pose)
        return [v * P.FB_POS_TO_MM for v in tp[:3]] + [v * P.FB_ANG_TO_DEG for v in tp[3:6]]

    def current_flange(self):
        tp = list(self.fb.tool0_pose)
        return [v * P.FB_POS_TO_MM for v in tp[:3]] + [v * P.FB_ANG_TO_DEG for v in tp[3:6]]

    def current_joints_deg(self):
        return [math.degrees(v) for v in self.fb.joint_pos[:6]]

    # -- commands -------------------------------------------------------------
    def script(self, text):
        req = self._SendScript.Request()
        req.id = 'hw3'
        req.script = text
        self._call(self.script_cli, req, 'send_script(%s)' % text)

    def move(self, pose, linear=False, speed=P.SPEED_TRAVEL):
        check_target(pose)
        self.check_status()
        text = move_script(pose, linear, speed)
        self.log(text)
        self.script(text)
        k = 100.0 / max(1, getattr(self.fb, 'project_speed', 100))
        self._wait_arrival(pose, timeout_s=P.MOVE_TIMEOUT_S * max(1.0, k))

    def _wait_arrival(self, pose, timeout_s=P.MOVE_TIMEOUT_S, pos_tol=None):
        pos_tol = P.POS_TOL_MM if pos_tol is None else pos_tol
        t_cmd = time.monotonic()
        end = t_cmd + timeout_s
        still_since = None
        while True:
            self.spin(0.02)
            self.check_status()
            if time.monotonic() > end:
                raise RobotError('move to (%s) not finished after %.0f s; now at (%s)'
                                 % (fmt_pose(pose), timeout_s, fmt_pose(self.current_pose())))
            if self.fb_time <= t_cmd:
                continue
            cur = self.current_pose()
            d = math.dist(cur[:3], pose[:3])
            da = max(angle_err(a, b) for a, b in zip(cur[3:], pose[3:]))
            still = all(abs(v) < P.STILL_JOINT_VEL for v in self.fb.joint_vel[:6])
            if d <= pos_tol and da <= P.ANG_TOL_DEG and still:
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since >= P.STILL_TIME_S:
                    return
            else:
                still_since = None

    # -- queued motions (pen drawing) ------------------------------------------
    # A stroke is sent as many Line commands without waiting, so the controller
    # blends them into one continuous motion; QueueTag(n) after the last one
    # reports (on /sta_response) when the stroke is finished.
    def queue_lines(self, moves):
        """moves: list of (pose, speed_mm_s, blend_mm). Sent PEN_LINES_PER_SCRIPT
        per script packet so sending keeps ahead of the motion."""
        for pose, _, _ in moves:
            check_target(pose)
        self.check_status()
        n = max(1, int(P.PEN_LINES_PER_SCRIPT))
        for i in range(0, len(moves), n):
            self.script('\r\n'.join(line_script(p, v, P.PEN_ACCEL_MS, b) for p, v, b in moves[i:i + n]))

    def queue_tag(self, tag):
        t = time.monotonic()
        self.script('QueueTag(%d)' % tag)
        return t

    def wait_tag(self, tag, t_sent, final_pose, min_s=0.0, timeout_s=P.MOVE_TIMEOUT_S):
        """Wait until QueueTag `tag` (sent at t_sent) is reported. Fallback if
        /sta_response is silent: at final_pose and still, but only after min_s
        (a closed stroke passes its end point once before it is drawn)."""
        # the TMflow project speed scales every motion (kept low on purpose for safety)
        k = 100.0 / max(1, getattr(self.fb, 'project_speed', 100))
        timeout_s *= k
        min_s *= k
        end = time.monotonic() + timeout_s
        still_since = None
        while True:
            self.spin(0.02)
            self.check_status()
            if self._tag_done.get(tag, 0.0) > t_sent:
                return 'tag'
            now = time.monotonic()
            if now > end:
                raise RobotError('QueueTag(%d) not reached after %.0f s; now at (%s)'
                                 % (tag, timeout_s, fmt_pose(self.current_pose())))
            if now - t_sent < min_s or self.fb_time <= t_sent:
                continue
            cur = self.current_pose()
            ok = (math.dist(cur[:3], final_pose[:3]) <= P.POS_TOL_MM
                  and max(angle_err(a, b) for a, b in zip(cur[3:], final_pose[3:])) <= P.ANG_TOL_DEG
                  and all(abs(v) < P.STILL_JOINT_VEL for v in self.fb.joint_vel[:6]))
            if ok:
                still_since = still_since or now
                if now - still_since >= max(P.STILL_TIME_S, 0.6):
                    return 'pose'
            else:
                still_since = None

    def line(self, pose, speed_mms, accel_ms=None, pos_tol=None, quiet=False):
        """One Line at absolute speed, then wait for arrival (jogging)."""
        check_target(pose)
        self.check_status()
        text = line_script(pose, speed_mms, P.PEN_ACCEL_MS if accel_ms is None else accel_ms, 0)
        if not quiet:
            self.log(text)
        dist = math.dist(self.current_pose()[:3], pose[:3])
        self.script(text)
        # allow for a project speed down to ~10% (seen 2026-11-27) before calling it stuck
        k = 100.0 / max(1, getattr(self.fb, 'project_speed', 100))
        self._wait_arrival(pose, timeout_s=max(P.MOVE_TIMEOUT_S, k * (3.0 * dist / max(speed_mms, 0.1) + 10.0)),
                           pos_tol=pos_tol)

    def stop(self):
        """Stop the arm and drop every queued motion."""
        try:
            self.script('StopAndClearBuffer()')
            self.log('sent StopAndClearBuffer()')
        except RobotError as exc:
            self.warn('StopAndClearBuffer failed: %s' % exc)

    def gripper(self, close):
        req = self._SetIO.Request()
        req.module, req.type, req.pin = P.IO_MODULE, P.IO_TYPE, P.IO_PIN
        req.state = P.GRIP_CLOSE if close else P.GRIP_OPEN
        self.log('gripper %s' % ('CLOSE' if close else 'OPEN'))
        self._call(self.io_cli, req, 'set_io')
        self.wait(P.GRIP_WAIT_S)

    def capture(self, job=None):
        """Run the TMflow vision job and return the next image (BGR)."""
        self.wait(P.PHOTO_SETTLE_S)
        t_req = time.monotonic()
        self.script('Vision_DoJob(%s)' % (job or P.VISION_JOB))
        end = t_req + P.IMAGE_TIMEOUT_S
        while self._img_time <= t_req:
            if time.monotonic() > end:
                raise ImageTimeout('no techman_image within %.0f s after Vision_DoJob'
                                 % P.IMAGE_TIMEOUT_S)
            self.spin(0.05)
        return vision.decode_image(self._img_msg)

    def shutdown(self):
        self.node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()
