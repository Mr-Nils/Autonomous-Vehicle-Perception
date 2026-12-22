
from ultralytics import YOLO
import cv2, cvzone
import numpy as np
from collections import defaultdict, deque
import random
import time

cap = cv2.VideoCapture("V4.mp4")
model = YOLO("yolo26n.pt")

trajectory_history = defaultdict(
    lambda: deque(maxlen=100)
)

track_colors = {}

def get_color(track_id):
    if track_id not in track_colors:
        track_colors[track_id] = (
            random.randint(30, 255),
            random.randint(30, 255),
            random.randint(30, 255)
        )

    return track_colors[track_id]


prev_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))

    results = model.track(
        frame,
        device="mps",
        imgsz=640,
        conf=0.3,
        verbose=False,
        persist=True,
        tracker="botsort.yaml"
    )

    result = results[0] #type: ignore

    if result.boxes.id is not None: #type: ignore
        boxes = result.boxes.xyxy.cpu().numpy() #type: ignore
        ids = result.boxes.id.cpu().numpy().astype(int) #type: ignore
        classes = result.boxes.cls.cpu().numpy().astype(int) #type: ignore
        confs = result.boxes.conf.cpu().numpy() #type: ignore

        for box, track_id, cls, conf in zip(
            boxes, ids, classes, confs
        ):
            x1, y1, x2, y2 = map(int, box)

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            class_name = model.names[cls]

            if class_name in [
                "car", "truck", "bus", "motorcycle", "person"
            ]:
                trajectory_history[track_id].append((cx, cy))
                color = get_color(track_id)

                label = f"{class_name} ID:{track_id} {conf:.2f}"

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2), color, 2
                )

                cvzone.putTextRect(
                    frame,
                    label,
                    (max(0, x1), max(35, y1)),
                    scale=0.6, #type: ignore
                    thickness=1,
                    offset=3
                )

                cv2.circle(frame, (cx, cy), 5, color, -1)

                points = trajectory_history[track_id]

                if len(points) > 1:
                    for i in range(1, len(points)):
                        cv2.line(
                            frame,
                            points[i - 1],
                            points[i],
                            color,
                            3
                        )

    curr_time = time.time()
    fps = 1 / max(curr_time - prev_time, 1e-6)
    prev_time = curr_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("YOLO26 + BoT-SORT", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
