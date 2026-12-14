#!/usr/bin/env python3
"""
The swarm's eyes: runs YOLO on every drone's downward camera, and works out
WHERE on the ground a spotted person is.

Each drone's camera video (and its lens info) comes in through ROS 2
(start_camera_bridge.sh must be running). A background thread grabs the
newest frame from each drone a few times per second and asks YOLO "is there a
person in this?". When it sees one, it turns the box's position in the
picture into a spot on the ground, using where the drone is and how high it
is flying. Pictures with the box drawn on are saved to detections/.

Test it by itself while the drones fly:
    python3 vision.py
"""
import math
import os
import threading
import time

import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo

YOLO_MODEL = "yolo11n.pt"   # small and fast; downloads automatically
PERSON = 0                  # "person" is class 0 in YOLO's default classes
CHECK_EVERY = 0.3           # seconds between looks
SAVE_DIR = "detections"
SAVE_GAP = 2.0              # save at most one picture every 2 s


def to_numpy(msg):
    """Turn a ROS camera image into a picture array YOLO understands (BGR)."""
    img = np.frombuffer(msg.data, dtype=np.uint8)
    if msg.encoding in ("rgb8", "bgr8"):
        img = img.reshape(msg.height, msg.step // 3, 3)[:, :msg.width]
        return img[:, :, ::-1].copy() if msg.encoding == "rgb8" else img.copy()
    if msg.encoding in ("rgba8", "bgra8"):
        img = img.reshape(msg.height, msg.step // 4, 4)[:, :msg.width, :3]
        return img[:, :, ::-1].copy() if msg.encoding == "rgba8" else img.copy()
    if msg.encoding == "mono8":
        img = img.reshape(msg.height, msg.step)[:, :msg.width]
        return np.stack([img] * 3, axis=-1)
    raise ValueError(f"Unsupported camera encoding: {msg.encoding}")


MAX_RANGE = 60.0            # ignore ground spots farther than this (meters)


def pixel_to_ground(u, v, fx, fy, cx, cy, north, east, height, yaw,
                    tilt_deg=90.0):
    """
    Where on the ground is pixel (u, v)? Returns (north, east) or None.

    The camera faces the drone's front, tilted tilt_deg below the horizon
    (90 = straight down). The right of the picture is the drone's right.

    1. A pinhole camera turns the pixel into a direction (a "ray"):
       a = how far right of center, b = how far up from center.
    2. Tilting the camera rotates that ray forward/down.
    3. Follow the ray down until it hits the ground (height meters below).
    4. Turn the drone's front/right into north/east using its heading.
    """
    t = math.radians(tilt_deg)
    a = (u - cx) / fx
    b = (cy - v) / fy
    fwd = math.cos(t) + b * math.sin(t)     # ray, in the drone's frame
    right = a
    down = math.sin(t) - b * math.cos(t)
    if down <= 1e-6:
        return None                          # pixel is at or above the horizon
    scale = height / down                    # stretch the ray to the ground
    fwd_m, right_m = fwd * scale, right * scale
    if math.hypot(fwd_m, right_m) > MAX_RANGE:
        return None                          # too far away to trust
    n = north + fwd_m * math.cos(yaw) - right_m * math.sin(yaw)
    e = east + fwd_m * math.sin(yaw) + right_m * math.cos(yaw)
    return n, e


class Spotter:
    """Watches all drone cameras, finds people, and locates them."""

    def __init__(self, node, num_drones=3, confidence=0.35, pose_fn=None,
                 tilt_deg=90.0):
        """
        pose_fn(i) -> (north, east, height, yaw) for drone i (0-based), in
        meters from drone 1's start, or None if unknown. Without it, people
        are still detected but not located.
        """
        from ultralytics import YOLO
        self.node = node
        self.log = node.get_logger().info
        self.confidence = confidence
        self.pose_fn = pose_fn
        self.tilt_deg = tilt_deg
        self.model = YOLO(YOLO_MODEL)
        self.n = num_drones
        self.frames = [None] * num_drones
        self.lens = [None] * num_drones          # (fx, fy, cx, cy)
        self.lock = threading.Lock()
        self.active = False          # only look once the drones are up
        self.spotted = None          # first sighting: (drone number, confidence)
        self.sightings = []          # every located sighting: (drone, conf, n, e)
        self.frames_seen = [0] * num_drones
        self.last_save = 0.0
        os.makedirs(SAVE_DIR, exist_ok=True)

        for i in range(num_drones):
            node.create_subscription(
                Image, f"/drone{i + 1}/camera",
                lambda msg, i=i: self._on_frame(i, msg),
                qos_profile_sensor_data)
            node.create_subscription(
                CameraInfo, f"/drone{i + 1}/camera_info",
                lambda msg, i=i: self._on_info(i, msg),
                qos_profile_sensor_data)

        threading.Thread(target=self._watch, daemon=True).start()
        self.log(f"Vision ready: watching {num_drones} cameras with YOLO")

    def _on_frame(self, i, msg):
        with self.lock:
            self.frames[i] = msg
            self.frames_seen[i] += 1

    def _on_info(self, i, msg):
        k = msg.k
        if k[0] > 0:
            self.lens[i] = (k[0], k[4], k[2], k[5])

    def camera_status(self):
        return ", ".join(f"drone {i + 1}: {'OK' if n else 'NO VIDEO'}"
                         for i, n in enumerate(self.frames_seen))

    def best_estimate(self, last=10):
        """Average of the most recent located sightings, weighted by confidence."""
        recent = self.sightings[-last:]
        if not recent:
            return None
        w = np.array([s[1] for s in recent])
        n = float(np.average([s[2] for s in recent], weights=w))
        e = float(np.average([s[3] for s in recent], weights=w))
        return n, e, len(recent)

    def _locate(self, i, box, msg):
        if self.pose_fn is None:
            return None
        pose = self.pose_fn(i)
        if pose is None:
            return None
        lens = self.lens[i]
        if lens is None:
            # No lens info yet: use the PX4 mono_cam's 1.74 rad (100 deg) lens
            fx = msg.width / (2 * math.tan(1.74 / 2))
            lens = (fx, fx, msg.width / 2, msg.height / 2)
        x1, y1, x2, y2 = box
        u, v = (x1 + x2) / 2, (y1 + y2) / 2       # center of the person's box
        return pixel_to_ground(u, v, *lens, *pose, tilt_deg=self.tilt_deg)

    def _watch(self):
        """Keep looking; if YOLO ever crashes, say so loudly instead of
        silently leaving the drones blind."""
        import traceback
        while True:
            try:
                self._watch_loop()
            except Exception:
                self.node.get_logger().error(
                    "YOLO CRASHED, the drones are blind!\n"
                    + traceback.format_exc())
                time.sleep(5)

    def _watch_loop(self):
        import cv2
        while True:
            time.sleep(CHECK_EVERY)
            if not self.active:
                continue
            with self.lock:
                frames = list(self.frames)
            for i, msg in enumerate(frames):
                if msg is None:
                    continue
                try:
                    img = to_numpy(msg)
                except ValueError as e:
                    self.log(str(e))
                    continue
                result = self.model.predict(img, classes=[PERSON],
                                            conf=self.confidence,
                                            verbose=False)[0]
                if not len(result.boxes):
                    continue
                best = int(result.boxes.conf.argmax())
                conf = float(result.boxes.conf[best])
                box = result.boxes.xyxy[best].tolist()
                spot = self._locate(i, box, msg)
                if spot is not None:
                    self.sightings.append((i + 1, conf, *spot))

                now = time.time()
                if self.spotted is None or now - self.last_save > SAVE_GAP:
                    self.last_save = now
                    path = os.path.join(
                        SAVE_DIR, f"drone{i + 1}_{time.strftime('%H%M%S')}.jpg")
                    cv2.imwrite(path, result.plot())
                    where = (f" at {spot[0]:.1f} m north, {spot[1]:.1f} m east"
                             if spot else "")
                    self.log(f"YOLO: drone {i + 1} sees a PERSON ({conf:.0%} sure)"
                             f"{where}. Saved {path}")
                if self.spotted is None:
                    self.spotted = (i + 1, conf)


def main():
    """Stand-alone test: just watch the cameras and print what YOLO sees."""
    import rclpy
    from rclpy.node import Node

    rclpy.init()
    node = Node("vision_test")
    spotter = Spotter(node)
    spotter.active = True
    node.create_timer(5.0, lambda: node.get_logger().info(
        f"Cameras -> {spotter.camera_status()}"))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
