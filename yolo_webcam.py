from ultralytics import YOLO
import cv2
import cvzone

cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)

model = YOLO("yolo11n.pt")

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    result = model(img, stream=True)

    for r in result:
        boxes = r.boxes #type: ignore
        for box in boxes: #type: ignore
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1

            conf = float(box.conf[0])
            name = model.names[int(box.cls[0])]

            cvzone.cornerRect(img, (x1, y1, w, h))
            cvzone.putTextRect(img, f"{name} {conf:.2f}", (max(0, x1), max(35, y1)))
            



    cv2.imshow("Image", img)
    cv2.waitKey(1)