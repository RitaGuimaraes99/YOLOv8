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


def create_video_writer(cap, output_directory):
    # Get the width and height of the frames of the video
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Get the frames per second (fps) of the input video
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for .mp4 file
    out = cv2.VideoWriter(output_directory, fourcc, fps, (frame_width, frame_height))
    
    return out

model = YOLO("yolov9c.pt")
#Definir a localização do vídeo
video_path = "video.mp4"
#Definir a localização de armazenamento do vídeo final
output_directory = "video_final.mp4"
# Abrir o vídeo 
cap = cv2.VideoCapture(video_path)
#Processar as frames
writer = create_video_writer(cap, output_directory)
#Aplicar o algoritmo de classificação a cada frame do vídeo
while True:
    success, img = cap.read()
    if not success:
        print("O vídeo não consegue ser carregado.")
        break

    result_img, _ = predict_and_detect(model, img, classes=[], conf=0.5)
    writer.write(result_img)
    cv2.waitKey(1)

writer.release()
print("O vídeo foi processado com sucesso.")
