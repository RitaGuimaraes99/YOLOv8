from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
import torch

model = YOLO("yolov9c.pt")

model.train(data="coco8.yaml", epochs=10, imgsz=640)

img = cv2.imread('frutas.jpg')

results = model(img)

for result in results:
    boxes = result.boxes
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].int().tolist()

        accuracy = box.conf[0].item()
        label = box.cls[0].item()

        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

        text = f'{model.names[int(label)]}: {accuracy:.2f}'
        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

        cv2.rectangle(img, (x1, y1 - text_height - 10), (x1 + text_width, y1), (255, 0, 0), -1)
        cv2.putText(img, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img_rgb)
plt.axis('off')
plt.show()