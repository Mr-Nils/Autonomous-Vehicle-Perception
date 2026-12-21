import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
result = model("Sample1.jpg", verbose=False)[0] #type: ignore
img = cv2.imread("Sample1.jpg")

for xyxy in result.boxes.xyxy.tolist(): #type: ignore

    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 4) #type: ignore

print("Drew", len(result.boxes), "Boxes") #type: ignore
cv2.imwrite("Our_box.png", img) #type: ignore
    
    