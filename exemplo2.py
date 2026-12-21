from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
import torch

def predict(model, img, classes=[], conf=0.5):
    if classes:
        results = model.predict(img, classes=classes, conf=conf)
    else:
        results = model.predict(img, conf=conf)
    return results

def predict_and_detect(model, img, classes=[], conf=0.5, rectangle_thickness=2, text_thickness=2):
    results = predict(model, img, classes, conf=conf)
    for result in results:
        for box in result.boxes:
            cv2.rectangle(img, (int(box.xyxy[0][0]), int(box.xyxy[0][1])),
                (int(box.xyxy[0][2]), int(box.xyxy[0][3])), (255, 0, 0), rectangle_thickness)
            cv2.putText(img, f"{result.names[int(box.cls[0])]}:{box.conf[0].item() :.2f} ",
                (int(box.xyxy[0][0]), int(box.xyxy[0][1]) - 10),
            cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), text_thickness)
    return img, results

model = YOLO("yolov9c.pt")
image = cv2.imread("bus.jpg")
result_img, _ = predict_and_detect(model, image, classes=[], conf=0.5)

img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(img_rgb)
plt.axis('off')
plt.show()


