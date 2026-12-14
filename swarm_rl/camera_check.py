#!/usr/bin/env python3
"""
Debug tool: what do the drone cameras actually see, and what does YOLO think?

Run it while the drones are flying (and start_camera_bridge.sh is running):
    python3 camera_check.py

For each drone it saves the latest camera picture to camera_check/, runs YOLO
with a very low bar, and prints how sure YOLO is that there's a person in it
(even guesses it would normally ignore), plus the top other things it sees.
"""
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from vision import to_numpy, YOLO_MODEL

NUM_DRONES = 3
OUT = "camera_check"


def main():
    import cv2
    from ultralytics import YOLO

    rclpy.init()
    node = Node("camera_check")
    frames = {}
    for i in range(1, NUM_DRONES + 1):
        node.create_subscription(Image, f"/drone{i}/camera",
                                 lambda m, i=i: frames.__setitem__(i, m),
                                 qos_profile_sensor_data)
    print("Listening for camera video for 5 seconds...")
    end = time.time() + 5
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)

    model = YOLO(YOLO_MODEL)
    os.makedirs(OUT, exist_ok=True)
    for i in range(1, NUM_DRONES + 1):
        msg = frames.get(i)
        if msg is None:
            print(f"Drone {i}: NO VIDEO received. Check the cameras tab.")
            continue
        img = to_numpy(msg)
        r = model.predict(img, conf=0.01, verbose=False)[0]
        people = [float(c) for c, k in zip(r.boxes.conf, r.boxes.cls) if int(k) == 0]
        others = sorted(((float(c), r.names[int(k)]) for c, k in
                         zip(r.boxes.conf, r.boxes.cls) if int(k) != 0),
                        reverse=True)[:3]
        cv2.imwrite(f"{OUT}/drone{i}_raw.jpg", img)
        cv2.imwrite(f"{OUT}/drone{i}_yolo.jpg", r.plot())
        best = f"{max(people):.0%}" if people else "none"
        print(f"Drone {i}: {msg.width}x{msg.height} {msg.encoding}, "
              f"brightness {img.mean():.0f}/255 | best 'person' guess: {best} "
              f"| other guesses: {', '.join(f'{n} {c:.0%}' for c, n in others) or 'none'}")
    print(f"\nPictures saved in {os.path.abspath(OUT)}")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
