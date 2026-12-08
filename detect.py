"""Road accident detection from traffic video.

Pipeline: YOLOv8 vehicle detection -> ByteTrack multi-object tracking ->
per-track speed estimation -> collision heuristic (box overlap + sudden stop).
"""
import argparse, csv, os
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


class AccidentDetector:
    def __init__(self, iou_thr=0.15, drop_ratio=0.5, min_speed=4.0, history=15):
        self.iou_thr, self.drop_ratio, self.min_speed = iou_thr, drop_ratio, min_speed
        self.centers = defaultdict(lambda: deque(maxlen=history))

    def speed(self, tid):
        c = self.centers[tid]
        if len(c) < 3:
            return 0.0, 0.0
        steps = np.linalg.norm(np.diff(np.array(c), axis=0), axis=1)
        half = len(steps) // 2
        return float(steps[:half].mean()), float(steps[half:].mean())

    def sudden_stop(self, tid):
        before, now = self.speed(tid)
        return before > self.min_speed and now < before * self.drop_ratio

    def update(self, boxes, ids):
        for b, t in zip(boxes, ids):
            self.centers[t].append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
        events = []
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if iou(boxes[i], boxes[j]) > self.iou_thr and (
                    self.sudden_stop(ids[i]) or self.sudden_stop(ids[j])
                ):
                    events.append((ids[i], ids[j]))
        return events


def main():
    ap = argparse.ArgumentParser(description="Road accident detection")
    ap.add_argument("--source", required=True, help="video path, URL or webcam index")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="output")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    src = int(a.source) if a.source.isdigit() else a.source
    model, det = YOLO(a.model), AccidentDetector()
    writer, log = None, open(os.path.join(a.out, "events.csv"), "w", newline="")
    csv_w = csv.writer(log)
    csv_w.writerow(["frame", "track_a", "track_b"])

    for f, r in enumerate(model.track(src, stream=True, persist=True, conf=a.conf,
                                      classes=list(VEHICLES), tracker="bytetrack.yaml", verbose=False)):
        frame = r.orig_img.copy()
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(os.path.join(a.out, "result.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
        boxes, ids = [], []
        if r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy().tolist()
            ids = r.boxes.id.int().cpu().tolist()
        events = det.update(boxes, ids)
        hit = {t for e in events for t in e}
        for b, t in zip(boxes, ids):
            color = (0, 0, 255) if t in hit else (0, 200, 0)
            cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, 2)
            cv2.putText(frame, f"#{t}", (int(b[0]), int(b[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if events:
            cv2.putText(frame, "ACCIDENT DETECTED", (20, 45), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)
            for e in events:
                csv_w.writerow([f, *e])
        writer.write(frame)
        if a.show:
            cv2.imshow("accident-detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if writer:
        writer.release()
    log.close()
    cv2.destroyAllWindows()
    print(f"Done. Results saved to {a.out}/")


if __name__ == "__main__":
    main()
