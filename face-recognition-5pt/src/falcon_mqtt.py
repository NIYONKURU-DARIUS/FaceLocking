# src/falcon_mqtt.py  -- drop this file into face-recognition-5pt/src/
#
# Camera -> face position (origin = CENTER of frame) -> horizontal angle
# -> paho-mqtt -> local Mosquitto -> ESP8266 -> 28BYJ-48 tachometer needle.
#
# Run from the face-recognition-5pt folder (same as the other scripts):
#   python -m src.falcon_mqtt --broker 192.168.137.1                (largest face)
#   python -m src.falcon_mqtt --broker 192.168.137.1 --target DariusN  (locked identity)
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import paho.mqtt.client as mqtt

from src.haar_5pt import Haar5ptDetector

TOPIC_NEEDLE = "falcon/eye/needle"        # plain number 0..180  (ESP8266 subscribes)
TOPIC_TELEMETRY = "falcon/eye/telemetry"  # JSON, for debugging / dashboards


# ---------------------------------------------------------------- mapping ---
def to_center_coords(cx_px: float, cy_px: float, w: int, h: int):
    """Image coords (origin top-left, y down) -> centered coords.
    (0,0) is the middle of the frame, +x = right, +y = up.
    Returns pixels and normalised values in [-1, 1]."""
    x = cx_px - w / 2.0
    y = h / 2.0 - cy_px
    return x, y, x / (w / 2.0), y / (h / 2.0)


def x_to_angle(x_px: float, w: int, hfov_deg: float) -> float:
    """Pinhole model: horizontal angle (deg) of a point x_px from the optical
    axis. Negative = left, positive = right."""
    f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return math.degrees(math.atan2(x_px, f))


def angle_to_needle(angle_deg: float, hfov_deg: float) -> float:
    """Camera angle -30..+30 (for 60 deg FOV) -> needle 0..180. 90 = centre."""
    half = hfov_deg / 2.0
    frac = max(-1.0, min(1.0, angle_deg / half))
    return 90.0 + frac * 90.0


# ------------------------------------------------------------------- main ---
def build_source(args):
    """Returns a function frame -> (box or None). Optional identity lock."""
    detector = Haar5ptDetector(min_size=(70, 70), debug=False, max_faces=8)
    if not args.target:
        def largest(frame):
            faces = detector.detect(frame, max_faces=8)
            if not faces:
                return None
            f = max(faces, key=lambda f: (f.x2 - f.x1) * (f.y2 - f.y1))
            return (f.x1, f.y1, f.x2, f.y2)
        return largest

    from src.face_tracking import LockedFaceTracker
    from src.recognize import ArcFaceEmbedderONNX, FaceDBMatcher, load_db_npz
    embedder = ArcFaceEmbedderONNX(model_path="models/embedder_arcface.onnx",
                                   input_size=(112, 112))
    matcher = FaceDBMatcher(load_db_npz(Path("data/db/face_db.npz")),
                            dist_thresh=args.threshold)
    tracker = LockedFaceTracker(args.target, detector, embedder, matcher)

    def locked(frame):
        face, _ = tracker.update(frame)
        return None if face is None else tracker.box(face)
    return locked


def main():
    p = argparse.ArgumentParser(description="Falcon Eye -> MQTT tachometer")
    p.add_argument("--broker", required=True, help="IP of this computer (hotspot IP, e.g. 192.168.137.1)")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--hfov", type=float, default=60.0, help="webcam horizontal field of view in degrees (default 60)")
    p.add_argument("--target", default="", help="enrolled name to lock onto (empty = largest face)")
    p.add_argument("--threshold", type=float, default=0.34)
    p.add_argument("--alpha", type=float, default=0.35, help="smoothing 0..1 (higher = faster/noisier)")
    p.add_argument("--dead-deg", type=float, default=1.0, help="ignore needle changes smaller than this")
    p.add_argument("--hz", type=float, default=15.0, help="max publish rate")
    p.add_argument("--lost-timeout", type=float, default=1.5, help="seconds without a face before needle returns to centre")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the image")
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="falcon_eye_vision")
    client.connect(args.broker, args.port, keepalive=30)
    client.loop_start()

    find_face = build_source(args)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Camera not available")

    smooth_x = None
    last_sent_needle = None
    last_sent_t = 0.0
    last_seen_t = time.time()
    min_dt = 1.0 / args.hz

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)   # so your right = screen right
            h, w = frame.shape[:2]
            now = time.time()

            box = find_face(frame)
            needle = None
            info = {"tracking": False}

            if box is not None:
                last_seen_t = now
                cx = (box[0] + box[2]) / 2.0
                cy = (box[1] + box[3]) / 2.0
                x_px, y_px, nx, ny = to_center_coords(cx, cy, w, h)
                smooth_x = x_px if smooth_x is None else args.alpha * x_px + (1 - args.alpha) * smooth_x
                angle = x_to_angle(smooth_x, w, args.hfov)
                needle = angle_to_needle(angle, args.hfov)
                info = {
                    "tracking": True,
                    "x_px": round(x_px, 1), "y_px": round(y_px, 1),
                    "x_norm": round(nx, 3), "y_norm": round(ny, 3),
                    "angle_deg": round(angle, 1),
                    "direction": "CENTER" if abs(angle) < 2 else ("RIGHT" if angle > 0 else "LEFT"),
                    "needle": round(needle, 1),
                }
            elif now - last_seen_t > args.lost_timeout:
                smooth_x = None
                needle = 90.0     # face gone -> centre the needle
                info = {"tracking": False, "needle": 90.0}

            if needle is not None and now - last_sent_t >= min_dt:
                if last_sent_needle is None or abs(needle - last_sent_needle) >= args.dead_deg:
                    client.publish(TOPIC_NEEDLE, f"{needle:.1f}", qos=0)
                    client.publish(TOPIC_TELEMETRY, json.dumps(info), qos=0)
                    last_sent_needle, last_sent_t = needle, now

            if not args.headless:
                view = frame
                cv2.line(view, (w // 2, 0), (w // 2, h), (90, 90, 90), 1)   # (0,0) axes
                cv2.line(view, (0, h // 2), (w, h // 2), (90, 90, 90), 1)
                if box is not None:
                    cv2.rectangle(view, box[:2], box[2:], (255, 170, 0), 2)
                    cv2.circle(view, (int(cx), int(cy)), 5, (0, 255, 255), -1)
                    txt = (f"{info['direction']}  {info['angle_deg']:+.1f} deg  "
                           f"x={info['x_px']:+.0f} y={info['y_px']:+.0f}  needle={info['needle']:.0f}")
                else:
                    txt = "NO FACE"
                cv2.putText(view, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(view, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow("Falcon Eye", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        client.publish(TOPIC_NEEDLE, "90", qos=0)
        client.loop_stop()
        client.disconnect()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()