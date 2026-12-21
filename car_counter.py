from ultralytics import YOLO
import cv2
import cvzone
from sort import *
import numpy as np

cap = cv2.VideoCapture("V1.mp4")
model = YOLO("yolo11n.pt")
mask = cv2.imread("maskV2.png")
tracker = Sort(max_age=80, min_hits=3, iou_threshold=0.15)
limits = [0, 750, 1990, 650]
total_cnt = []


while True:
    success, img = cap.read()

    if not success:
        break

    # region = cv2.bitwise_and(img, mask) #type: ignore
    result = model(img, stream=True, verbose=False, device = "mps")

    detections = np.empty((0, 5))

    for r in result:
        boxes = r.boxes #type: ignore
        for box in boxes: #type: ignore
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1

            conf = float(box.conf[0])
            name = model.names[int(box.cls[0])]
            
            if name in ["car", "truck", "bus", "motorcycle"] and conf > 0.4:

                # cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=4)
                # cvzone.putTextRect(img, f"{name} {conf:.2f}", (max(0, x1), max(35, y1)), 
                #                 scale=0.6, thickness=1, offset=3) #type: ignore
                curr_array = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, curr_array))

            

    result_tracker = tracker.update(detections)
    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0,0,255), 5)

    for i in result_tracker:
        x1, y1, x2, y2, id = i
        x1, y1, x2, y2, id = int(x1), int(y1), int(x2), int(y2), int(id)
        w, h = x2 - x1, y2 - y1

        cx, cy = x1 + w // 2 , y1 + h // 2

        if limits[0] < cx < limits[2] and limits[3] - 20 < cy < limits[1] + 20:
            if total_cnt.count(id) == 0:
                total_cnt.append(id)
        
        cvzone.putTextRect(img, f"Count: {len(total_cnt)}", (50, 50))
        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 255))
        cvzone.putTextRect(img, f"{id}", (max(0, x1), max(35, y1)), 
                            scale=2, thickness=3, offset=10) #type: ignore

        
        

    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
