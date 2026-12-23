from collections import defaultdict, deque
import cv2, cvzone
import numpy as np
from trackers import ByteTrackTracker
from ultralytics import YOLO
import supervision as sv 
import random

cap = cv2.VideoCapture("V5.mp4")
model = YOLO("yolo26n.pt")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30

SOURCE = np.array([
    [1252, 787], 
    [2298, 803], 
    [5039, 2159], 
    [-550, 2159]
])

TARGET_WIDTH = 25
TARGET_HEIGHT = 250

TARGET = np.array([
    [0, 0],
    [TARGET_WIDTH - 1, 0],
    [TARGET_WIDTH - 1, TARGET_HEIGHT - 1],
    [0, TARGET_HEIGHT - 1]
])

class viewTransformer:
    def __init__(self, source, target):
        self.m = cv2.getPerspectiveTransform(
            source.astype(np.float32), 
            target.astype(np.float32)
        )

    def transform_points(self, points):
        if points.size == 0:
            return points

        points = points.reshape(-1, 1, 2).astype(np.float32)
        return cv2.perspectiveTransform(points, self.m).reshape(-1, 2)


view_transformer = viewTransformer(SOURCE, TARGET)
polygon_zone = sv.PolygonZone(polygon=SOURCE)
byte_tracker = sv.ByteTrack(frame_rate=fps, track_activation_threshold=0.3)

trajectory_history = defaultdict(
    lambda: deque(
        maxlen=int(fps * 2)
    )
)

coordinates = defaultdict(
    lambda: deque(
        maxlen=int(fps)
    )
)

track_colors = {}

def get_color(track_id):
    if track_id not in track_colors:
        track_colors[track_id] = (random.randint(30, 255), random.randint(30, 255), 
                                  random.randint(30, 255))

    return track_colors[track_id]

def calculate_speed(distance, elapsed_frames):

    elapsed_time = elapsed_frames / fps
    return distance / elapsed_time * 3.6

frame_index = 0

cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Video", 1280, 720)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(
        frame,
        device="mps",
        conf=0.3,
        iou=0.7, 
        verbose=False
    )

    result = results[0] #type: ignore

    detections = sv.Detections.from_ultralytics(result)
    detections = detections[polygon_zone.trigger(detections)]
    detections = byte_tracker.update_with_detections(detections)
    detections = detections[detections.tracker_id != -1]

    points = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
    points = view_transformer.transform_points(points).astype(int)

    for box, track_id, point in zip(detections.xyxy, detections.tracker_id, points):
        x1, y1, x2, y2 = map(int, box)
        track_id = int(track_id)

        cx = (x1 + x2) // 2

        coordinates[track_id].append((frame_index, point[1]))
        history = coordinates[track_id]

        label = f"ID:{track_id}"
        elapsed_frames = history[-1][0] - history[0][0]

        if elapsed_frames >= fps / 2:
            distance = abs(history[-1][1] - history[0][1])
            speed = calculate_speed(distance, elapsed_frames)
            label = f"ID:{track_id} {int(speed)} km/h"

        trajectory_history[track_id].append((cx, y2))
        color = get_color(track_id)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cvzone.putTextRect(frame, label, (x2 - cv2.getTextSize(label, cv2.FONT_HERSHEY_PLAIN, 3, 3)[0][0] - 10, max(50, y1 - 10))
                           , scale=3, thickness=3, #type: ignore
                           offset=10) 
        cv2.circle(frame, (cx, y2), 5, color, -1)

        trail = trajectory_history[track_id]

        if len(trail) > 1:
            for i in range(1, len(trail)):
                cv2.line(
                    frame,
                    trail[i-1],
                    trail[i],
                    color,
                    3
                )


    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    frame_index += 1


cap.release()
cv2.destroyAllWindows()




