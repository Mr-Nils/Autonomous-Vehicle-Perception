from ultralytics import YOLO
import cv2

model = YOLO("yolo11n.pt")
result = model("Sample1.jpg", verbose=False)[0] #type: ignore

# for box in result.boxes: #type: ignore
#     name = model.names[int(box.cls)]
#     score = float(box.conf)
#     x1, y1, x2, y2 = box.xyxy[0].tolist()
#     print(f"{name:7} {score:.2f} ({x1:.0f}, {y1:.0f}) to ({x2:.0f}, {y2:.0f})")


drawn = result.plot() #type: ignore
print("Drawn Image: ", drawn.shape)
cv2.imwrite("S1_drawn.png", drawn)




