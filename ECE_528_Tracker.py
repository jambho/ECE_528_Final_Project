import argparse
import json
import math
import os
import threading
import time

import cv2
from ultralytics import YOLO

try:
    import can
except ImportError:
    can = None


HERE = os.path.dirname(os.path.abspath(__file__))
LIMITS_FILE = os.path.join(HERE, "arm_limits.json")
MODEL_FILE = os.path.join(HERE, "yolov8n.pt")
WINDOW = "ECE 528 Tracker"

CAMERA_FOV = 70.0
SPEED_GAIN = 1.2
PAN_DEADBAND = 1.0
TILT_DEADBAND = 1.5
SMOOTHING = 0.4
LOOKAHEAD = 0.5
SEND_INTERVAL = 0.1
JOG_STEP = 1.0
JOG_SPEED = 5.0
COUNTS_PER_REV = 16384
SHOULDER_SHARE = 0.5

VERTICAL_SHARES = {"tilt": 1 - SHOULDER_SHARE, "shoulder": SHOULDER_SHARE}

PAUSED = "PAUSED"
TRACKING = "TRACKING"
MANUAL = "MANUAL"

TRANSITIONS = {
    (PAUSED, "space"): TRACKING,
    (PAUSED, "m"): MANUAL,
    (TRACKING, "space"): PAUSED,
    (TRACKING, "m"): MANUAL,
    (MANUAL, "space"): TRACKING,
    (MANUAL, "m"): PAUSED,
}

STATE_COLORS = {
    PAUSED: (0, 200, 255),
    TRACKING: (0, 255, 0),
    MANUAL: (255, 200, 0),
}

KEY_EVENTS = {
    ord(" "): "space",
    ord("m"): "m",
    ord("M"): "m",
}

QUIT_KEYS = {ord("q"), ord("Q"), 27}

ARROWS = {
    2424832: ("pan", -1),
    2555904: ("pan", 1),
    2490368: ("tilt", -1),
    2621440: ("tilt", 1),
}


class Joint:
    def __init__(self, name, can_id, gear_ratio, max_speed, acc, direction, coord_sign):
        self.name = name
        self.can_id = can_id
        self.gear_ratio = gear_ratio
        self.max_speed = max_speed
        self.acc = acc
        self.direction = direction
        self.coord_sign = coord_sign
        self.counts_per_deg = COUNTS_PER_REV * gear_ratio / 360
        self.min_deg = None
        self.max_deg = None


class Arm:
    def __init__(self, port):
        self.joints = {
            "pan": Joint("pan", 1, 13.5, 10.0, 240, -1, 1),
            "tilt": Joint("tilt", 3, 150.0, 6.0, 200, 1, -1),
            "shoulder": Joint("shoulder", 2, 150.0, 6.0, 200, -1, 1),
        }
        self.angles = {}
        self.last_reply = {}
        self.last_send = 0.0
        self.moving = set()
        self.running = True
        self.bus = None
        if port:
            self.bus = can.Bus(interface="slcan", channel=port, bitrate=500000)
            threading.Thread(target=self.listen, daemon=True).start()
        self.wait_for_angles()
        self.load_limits()

    def checksum(self, joint, data):
        return (joint.can_id + sum(data)) & 0xFF

    def send(self, joint, data):
        data = data + [self.checksum(joint, data)]
        if self.bus is None:
            print(f"[dry run] id {joint.can_id}: " + " ".join(f"{b:02X}" for b in data))
            return
        msg = can.Message(arbitration_id=joint.can_id, data=data, is_extended_id=False)
        try:
            self.bus.send(msg, timeout=0.05)
        except can.CanError as e:
            print(f"send to id {joint.can_id} failed: {e}")

    def listen(self):
        while self.running:
            try:
                msg = self.bus.recv(timeout=0.1)
            except Exception:
                continue
            if msg is not None:
                self.handle_reply(msg)

    def handle_reply(self, msg):
        data = list(msg.data)
        for joint in self.joints.values():
            if msg.arbitration_id != joint.can_id or len(data) != 8 or data[0] != 0x31:
                continue
            if data[7] != self.checksum(joint, data[:7]):
                continue
            counts = int.from_bytes(bytes(data[1:7]), "big", signed=True)
            self.angles[joint.name] = counts / joint.counts_per_deg
            self.last_reply[joint.name] = time.monotonic()

    def request_angles(self):
        for joint in self.joints.values():
            self.send(joint, [0x31])

    def wait_for_angles(self):
        if self.bus is None:
            self.angles = {name: 0.0 for name in self.joints}
            return
        start = time.monotonic()
        while len(self.angles) < len(self.joints) and time.monotonic() - start < 2:
            self.request_angles()
            time.sleep(0.1)
        if len(self.angles) < len(self.joints):
            self.close()
            raise SystemExit("No reply from the arm. Check the power, the COM port and the CAN wiring.")

    def load_limits(self):
        saved = {}
        if os.path.exists(LIMITS_FILE):
            with open(LIMITS_FILE) as f:
                saved = json.load(f)["joints"]
        for name, joint in self.joints.items():
            if name in saved and saved[name]["can_id"] == joint.can_id:
                joint.min_deg = saved[name]["min_deg"]
                joint.max_deg = saved[name]["max_deg"]
            else:
                joint.min_deg = self.angles[name] - 15
                joint.max_deg = self.angles[name] + 15
            print(f"{name}: limits {joint.min_deg:+.1f} to {joint.max_deg:+.1f}, now at {self.angles[name]:+.1f}")

    def update(self):
        if self.bus is not None:
            self.request_angles()

    def is_ok(self):
        if self.bus is None:
            return True
        now = time.monotonic()
        return all(now - self.last_reply.get(name, 0) < 0.5 for name in self.joints)

    def ready(self):
        return self.is_ok() and time.monotonic() - self.last_send >= SEND_INTERVAL

    def drive(self, speeds):
        for name, speed in to_joints(speeds).items():
            joint = self.joints[name]
            speed = max(-joint.max_speed, min(joint.max_speed, speed)) * joint.direction
            if speed == 0:
                self.stop_joint(joint)
            else:
                self.move_joint(joint, speed * LOOKAHEAD, abs(speed))
        self.last_send = time.monotonic()

    def jog(self, steps):
        for name, step in to_joints(steps).items():
            joint = self.joints[name]
            # A shared joint gets a smaller step at a lower speed, so the camera pitches
            # at JOG_SPEED in total, the same rate as a pan jog.
            self.move_joint(joint, step * joint.direction, JOG_SPEED * abs(step) / JOG_STEP)
        self.last_send = time.monotonic()

    def move_joint(self, joint, step, speed):
        current = self.angles[joint.name]
        low = min(joint.min_deg, current)
        high = max(joint.max_deg, current)
        target = max(low, min(high, current + step))
        if abs(target - current) < 0.05:
            self.stop_joint(joint)
            return
        speed = min(speed, joint.max_speed)
        rpm = max(1, round(speed / 360 * 60 * joint.gear_ratio))
        counts = round(target * joint.counts_per_deg) * joint.coord_sign
        counts = counts & 0xFFFFFF
        self.send(joint, [0xF5, rpm >> 8, rpm & 0xFF, joint.acc, counts >> 16, (counts >> 8) & 0xFF, counts & 0xFF])
        self.moving.add(joint.name)
        if self.bus is None:
            self.angles[joint.name] = target

    def stop_joint(self, joint):
        if joint.name in self.moving:
            self.send(joint, [0xF5, 0, 0, joint.acc, 0, 0, 0])
            self.moving.discard(joint.name)

    def stop(self):
        for joint in self.joints.values():
            self.send(joint, [0xF5, 0, 0, joint.acc, 0, 0, 0])
        self.moving.clear()

    def close(self):
        self.stop()
        self.running = False
        if self.bus is not None:
            time.sleep(0.1)
            self.bus.shutdown()


def to_joints(commands):
    """Turn image-direction commands {"pan": x, "tilt": y} into joint commands.

    Pan goes to the base. Tilt is split between the elbow and the shoulder (VERTICAL_SHARES).
    Works for both speeds (deg/s) and steps (deg).
    """
    joints = {}
    if "pan" in commands:
        joints["pan"] = commands["pan"]
    if "tilt" in commands:
        for name, share in VERTICAL_SHARES.items():
            joints[name] = commands["tilt"] * share
    return joints


class StateMachine:
    def __init__(self, arm):
        self.arm = arm
        self.state = PAUSED
        self.aim = None

    def handle(self, event):
        next_state = TRANSITIONS.get((self.state, event))
        if next_state is not None:
            print(f"{self.state} -> {next_state}")
            self.arm.stop()
            self.aim = None
            self.state = next_state

    def update(self, target, keys, width, height):
        if self.state == TRACKING:
            self.aim = smooth(self.aim, target)
            track_person(self.arm, self.aim, width, height)
        elif self.state == MANUAL:
            jog_arm(self.arm, keys)


def find_people(model, frame):
    result = model(frame, classes=[0], conf=0.5, verbose=False)[0]
    return [tuple(int(v) for v in box) for box in result.boxes.xyxy.tolist()]


def pick_target(people):
    if not people:
        return None
    return max(people, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))


def aim_point(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) // 2, int(y1 + 0.3 * (y2 - y1))


def angle_error(pixels, width):
    focal = (width / 2) / math.tan(math.radians(CAMERA_FOV / 2))
    return math.degrees(math.atan2(pixels, focal))


def smooth(old, target):
    if target is None:
        return None
    new = aim_point(target)
    if old is None:
        return new
    x = SMOOTHING * new[0] + (1 - SMOOTHING) * old[0]
    y = SMOOTHING * new[1] + (1 - SMOOTHING) * old[1]
    return x, y


def control_speed(error, deadband):
    if abs(error) < deadband:
        return 0.0
    return math.copysign(SPEED_GAIN * (abs(error) - deadband), error)


def track_person(arm, aim, width, height):
    if aim is None:
        if arm.moving:
            arm.stop()
        return
    x, y = aim
    pan_speed = control_speed(angle_error(x - width / 2, width), PAN_DEADBAND)
    tilt_speed = control_speed(angle_error(y - height / 2, width), TILT_DEADBAND)
    if arm.ready():
        arm.drive({"pan": pan_speed, "tilt": tilt_speed})


def jog_arm(arm, keys):
    steps = {}
    for key in keys:
        if key in ARROWS:
            name, direction = ARROWS[key]
            steps[name] = direction * JOG_STEP
    if steps and arm.ready():
        arm.jog(steps)


def read_keys():
    keys = set()
    key = cv2.waitKeyEx(1)
    while key != -1:
        keys.add(key)
        key = cv2.waitKeyEx(1)
    return keys


def open_camera(index):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise SystemExit(f"Could not open camera {index}")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def draw(frame, people, target, fsm, arm):
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for box in people:
        cv2.rectangle(frame, box[:2], box[2:], (150, 150, 150), 1)
    if target is not None:
        cv2.rectangle(frame, target[:2], target[2:], (0, 255, 0), 2)
        cv2.circle(frame, aim_point(target), 6, (0, 0, 255), -1)
    cv2.drawMarker(frame, (width // 2, height // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)
    cv2.putText(frame, fsm.state, (10, 30), font, 0.8, STATE_COLORS[fsm.state], 2)
    a = arm.angles
    info = f"pan {a['pan']:+.1f}  shoulder {a['shoulder']:+.1f}  elbow {a['tilt']:+.1f}  people {len(people)}"
    cv2.putText(frame, info, (10, 55), font, 0.55, (255, 255, 255), 1)
    if not arm.is_ok():
        cv2.putText(frame, "ARM NOT RESPONDING", (10, 80), font, 0.6, (0, 0, 255), 2)
    help_text = "SPACE track/pause   M manual   arrows jog (manual)   Q quit"
    cv2.putText(frame, help_text, (10, height - 10), font, 0.45, (200, 200, 200), 1)


def main():
    parser = argparse.ArgumentParser(description="ECE 528 Tracker: Arctos person tracker")
    parser.add_argument("--port", help="CANable COM port, e.g. COM8. Leave it out to run without the arm.")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    if args.port and can is None:
        raise SystemExit("python-can is not installed: pip install python-can")

    arm = Arm(args.port)
    model = YOLO(MODEL_FILE)
    camera = open_camera(args.camera)
    fsm = StateMachine(arm)

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from the camera")
                break
            height, width = frame.shape[:2]
            arm.update()

            people = find_people(model, frame)
            target = pick_target(people)

            keys = read_keys()
            if keys & QUIT_KEYS:
                break
            for key in keys:
                if key in KEY_EVENTS:
                    fsm.handle(KEY_EVENTS[key])

            fsm.update(target, keys, width, height)

            draw(frame, people, target, fsm, arm)
            cv2.imshow(WINDOW, frame)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        arm.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
