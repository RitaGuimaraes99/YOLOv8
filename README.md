# Object Detection with YOLOv8

## Introduction

This project explores object detection using the [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) framework and OpenCV. It consists of three exercises that demonstrate how to detect objects in images and videos, visualize detection results, and process media using a pre-trained YOLO model.

Although the exercises use the Ultralytics YOLO framework, the model weights specified in the code are `yolov9c.pt`.

## Exercises

### 1. Object Detection in Images

The first exercise introduces object detection in images using YOLO.

**Main steps:**
- Load the YOLO model using the `yolov9c.pt` weights.
- Train the model using the COCO8 dataset for 10 epochs, with an image size of 640 pixels.
- Load an image (`frutas.jpg`) using OpenCV.
- Run object detection on the image.
- Extract the bounding box coordinates, predicted class labels, and confidence scores.
- Draw bounding boxes around detected objects and display their labels and confidence scores.
- Convert the image from BGR to RGB and display the final result using Matplotlib.

**Objective:** Understand the basic object detection workflow and visualize detected objects in an image.

### 2. Object Detection in Images Using Functions

The second exercise builds on the first one by organizing the detection process into reusable functions.

**Main functions:**

- `predict()`: Runs object detection on an image, allowing the user to specify which classes to detect and the minimum confidence threshold.
- `predict_and_detect()`: Uses the prediction function to detect objects, draw bounding boxes, and add class labels and confidence scores to the image.

**Main steps:**
- Load the YOLO model using `yolov9c.pt`.
- Load an image (`bus.jpg`) using OpenCV.
- Run object detection with a confidence threshold of 0.5.
- Optionally filter detections by object class.
- Draw bounding boxes and labels around detected objects.
- Display the resulting image using Matplotlib.

**Objective:** Make the detection process reusable and configurable through functions, allowing object detection to be applied to different images and classes.

### 3. Object Detection in Videos

The third exercise extends object detection from individual images to video processing.

It reuses the `predict()` and `predict_and_detect()` functions from the previous exercise and introduces an additional function for saving the processed video.

**Main function:**

- `create_video_writer()`: Creates a video writer using the input video's frame dimensions and FPS, allowing the processed frames to be saved into a new video file.

**Main steps:**
- Load the YOLO model using `yolov9c.pt`.
- Open the input video (`video.mp4`) using OpenCV.
- Create a video writer for the output file (`video_final.mp4`).
- Read the video frame by frame.
- Apply object detection to each frame using a confidence threshold of 0.5.
- Draw bounding boxes, object labels, and confidence scores on each frame.
- Write the processed frames to the output video.
- Release the video writer once processing is complete.

**Objective:** Apply object detection to video streams by processing individual frames and generating a new video containing the detection results.

## Technologies and Libraries

- **Python** – Main programming language.
- **Ultralytics YOLO** – Object detection model and prediction framework.
- **OpenCV (`cv2`)** – Image and video loading, processing, annotation, and saving.
- **Matplotlib** – Displaying images and detection results.
- **PyTorch (`torch`)** – Deep learning framework used by Ultralytics.

## Requirements

Install the required Python libraries:

```bash
pip install ultralytics opencv-python matplotlib torch
```

## Input and Output Files

| Exercise | Input | Output |
|---|---|---|
| 1. Image Detection | `frutas.jpg` | Displayed image with detections |
| 2. Image Detection with Functions | `bus.jpg` | Displayed image with detections |
| 3. Video Detection | `video.mp4` | `video_final.mp4` |

**Note:** The YOLO model weights (`yolov9c.pt`) and the input media files must be available in the working directory or referenced using their correct paths. The COCO8 dataset is downloaded or made available through Ultralytics when training is performed.

## Conclusion

These three exercises demonstrate the application of YOLO-based object detection to different types of media. They progress from basic image detection to reusable detection functions and, finally, video processing, illustrating how computer vision techniques can be applied to both static images and video sequences.
