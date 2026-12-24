"""This is slightly advanced version version of velocity.py for more accuracy 
and solving problems like occlusion. The baseline is same, just adding and removing some stuffs 
for better precision"""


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
byte_tracker = sv.ByteTrack(
    frame_rate=fps,
    track_activation_threshold=0.3,
    lost_track_buffer=int(fps * 2),
    minimum_matching_threshold=0.8
)

trajectory_history = defaultdict(
    lambda: deque(
        maxlen=int(fps * 2)
    )
)

kalman_tracks = {}
max_filter_age = int(fps * 3)
first_seen = {}

track_colors = {}

def get_color(track_id):
    if track_id not in track_colors:
        track_colors[track_id] = (random.randint(30, 255), random.randint(30, 255), 
                                  random.randint(30, 255))

    return track_colors[track_id]

class VehicleKalman:
    def __init__(self, fps):
        dt = 1.0 / fps
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)

        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 10

        self.initialized = False
        self.missed = 0

    def initialize(self, point):
        self.kf.statePost = np.array([
            [point[0]],
            [point[1]],
            [0],
            [0]
        ], dtype=np.float32)

        self.initialized = True
        self.missed = 0

    def predict(self):
        if self.initialized:
            self.kf.predict()
            self.missed += 1

    def update(self, point):
        measurement = np.array([
            [point[0]],
            [point[1]]
        ], dtype=np.float32)

        if not self.initialized:
            self.initialize(point)
            return np.array(point), 0.0

        self.kf.correct(measurement)
        self.missed = 0

        state = self.kf.statePost.flatten()
        speed = np.linalg.norm(state[2:4]) * 3.6

        return state[:2], speed


frame_index = 0

cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Video", 1280, 720)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    for track in kalman_tracks.values():
        track.predict()

    results = model(
        frame,
        device="mps",
        conf=0.3,
        iou=0.7, 
        verbose=False
    )

    result = results[0] #type: ignore

    detections = sv.Detections.from_ultralytics(result)
    detections = byte_tracker.update_with_detections(detections)
    detections = detections[detections.tracker_id != -1]
    inside_zone = polygon_zone.trigger(detections)
    detections = detections[inside_zone]

    points = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
    points = view_transformer.transform_points(points)

    for box, track_id, point in zip(detections.xyxy, detections.tracker_id, points):
        x1, y1, x2, y2 = map(int, box)
        track_id = int(track_id)

        cx = (x1 + x2) // 2

        if track_id not in kalman_tracks:
            kalman_tracks[track_id] = VehicleKalman(fps)
            first_seen[track_id] = frame_index

        filtered_position, speed = kalman_tracks[track_id].update(point)
        label = f"ID:{track_id}"

        if frame_index - first_seen[track_id] >= fps / 2:
            label = f"ID:{track_id} {speed:.1f} km/h"

        trajectory_history[track_id].append((cx, y2))

        color = get_color(track_id)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cvzone.putTextRect(frame, label, (max(0, x1), max(50, y1 - 10)),
                           scale=2, thickness=2, offset=8)

        cv2.circle(frame, (cx, y2), 5, color, -1)

        trail = trajectory_history[track_id]

        if len(trail) > 1:
            for i in range(1, len(trail)):
                cv2.line(
                    frame,
                    trail[i - 1],
                    trail[i],
                    color,
                    3
                )

    expired_tracks = [track_id for track_id, track in kalman_tracks.items()
        if track.missed > max_filter_age
    ]

    for track_id in expired_tracks:
        del kalman_tracks[track_id]
        first_seen.pop(track_id, None)
        trajectory_history.pop(track_id, None)
        track_colors.pop(track_id, None)

    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    frame_index += 1


cap.release()
cv2.destroyAllWindows()