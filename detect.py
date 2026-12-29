"""Find people and report their position relative to an RGB-D camera.

Gazebo:     python detect.py
Saved data: python detect.py color.png depth_mm.png intrinsics.json
"""
import json
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo26n-seg.pt")


def locate_people(color, depth_m, fx, fy, cx, cy):
    """color: BGR image. depth_m: depth in meters, same size as color."""
    result = model.predict(color, classes=[0], conf=0.4, retina_masks=True, verbose=False)[0]
    view = result.plot()
    people = []
    if result.masks is None:
        return people, view

    for box, mask in zip(result.boxes, result.masks.data.cpu().numpy()):
        mask = (mask > 0.5).astype(np.uint8)
        inner = cv2.erode(mask, np.ones((5, 5), np.uint8))  # drop edge pixels
        valid = (inner > 0) & np.isfinite(depth_m) & (depth_m > 0)
        if valid.sum() < 20:
            continue  # not enough depth to trust
        z = float(np.median(depth_m[valid]))
        v, u = np.nonzero(valid)
        x = (float(np.median(u)) - cx) * z / fx  # + is right
        y = (float(np.median(v)) - cy) * z / fy  # + is down
        x1, y1, w, h = *box.xyxy[0, :2].tolist(), *box.xywh[0, 2:].tolist()
        people.append(dict(X=x, Y=y, Z=z, box_w_px=w, box_h_px=h))
        cv2.putText(view, f"X={x:.2f} Z={z:.2f} m", (int(x1), int(y1) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return people, view


def report(people):
    if not people:
        print("No person found")
    for p in people:
        print(f"Person: X={p['X']:.2f} Y={p['Y']:.2f} Z={p['Z']:.2f} m, "
              f"box {p['box_w_px']:.0f} x {p['box_h_px']:.0f} px")


def run_files(color_path, depth_path, intrinsics_path):
    color = cv2.imread(color_path)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    with open(intrinsics_path) as f:
        k = json.load(f)
    people, view = locate_people(color, depth.astype(np.float32) * k["depth_units_m"],
                                 k["fx"], k["fy"], k["cx"], k["cy"])
    report(people)
    cv2.imwrite("result.png", view)
    print("Saved result.png")


def run_gazebo():
    from gz.msgs10.camera_info_pb2 import CameraInfo
    from gz.msgs10.image_pb2 import Image
    from gz.transport13 import Node

    latest = {}

    def keep(name):
        return lambda msg: latest.__setitem__(name, msg)

    node = Node()
    node.subscribe(Image, "/rgbd/image", keep("color"))
    node.subscribe(Image, "/rgbd/depth_image", keep("depth"))
    node.subscribe(CameraInfo, "/rgbd/camera_info", keep("info"))
    print("Waiting for camera... (Ctrl+C to stop)")

    while True:
        if len(latest) < 3:
            time.sleep(0.1)
            continue
        c, d, k = latest["color"], latest["depth"], latest["info"].intrinsics.k
        rgb = np.frombuffer(c.data, np.uint8).reshape(c.height, c.width, 3)
        depth = np.frombuffer(d.data, np.float32).reshape(d.height, d.width)
        people, view = locate_people(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth,
                                     k[0], k[4], k[2], k[5])
        report(people)
        cv2.imshow("people", view)
        if cv2.waitKey(100) & 0xFF == ord("q"):
            break


if __name__ == "__main__":
    if len(sys.argv) == 4:
        run_files(*sys.argv[1:])
    else:
        run_gazebo()