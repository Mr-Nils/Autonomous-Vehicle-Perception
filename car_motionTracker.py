from ultralytics import YOLO
import cv2, cvzone
import numpy as np
from collections import defaultdict, deque
import random

cap = cv2.VideoCapture("V4.mp4")
model = YOLO("yolo26n.pt")

trajectory_history = defaultdict(
    lambda: deque(
        maxlen=100
    )
)

track_colors = {}

def get_color(track_id):
    if track_id not in track_colors:
        track_colors[track_id] = (random.randint(30, 255), random.randint(30, 255), random.randint(30, 255))

    return track_colors[track_id]


while True:
    ret, frame = cap.read()

    frame = cv2.resize(frame, (1280, 720))

    if not ret:
        break

    results = model.track(
        frame,
        device="mps",
        verbose=False, 
        persist=True,
        tracker="bytetrack.yaml"
    )

    result = results[0] #type: ignore

    if result.boxes.id is not None: #type: ignore
        boxes = result.boxes.xyxy.cpu().numpy() #type: ignore
        ids = result.boxes.id.cpu().numpy().astype(int) #type: ignore
        classes = result.boxes.cls.cpu().numpy().astype(int) #type: ignore

        for box, track_id, cls in zip(boxes, ids, classes):
            x1, y1, x2, y2 = map(int, box)

            w = x2 - x1
            h = y2 - y1

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            class_name = model.names[cls]
            label = f"{class_name} ID:{track_id}"

            if class_name in ["car", "truck", "bus", "motorcycle", "person"]:

                trajectory_history[track_id].append((cx, cy))
                color = get_color(track_id)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cvzone.putTextRect(frame, f"{label}", (max(0, x1), max(35, y1)), 
                               scale=0.6, thickness=1, offset=3) #type: ignore
                cv2.circle(frame, (cx, cy), 5, color, -1)

                points = trajectory_history[track_id]

                if len(points) > 1:
                    for i in range(1, len(points)):
                        cv2.line(
                            frame,
                            points[i-1],
                            points[i],
                            color,
                            3
                        )




    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()