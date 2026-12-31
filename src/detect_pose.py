
from ultralytics import YOLO
import cv2
import os

# Load human pose estimation model
model = YOLO("yolo11n-pose.pt")

# Input and output folders
input_folder = "data/frames"
output_folder = "outputs/pose_detections"

os.makedirs(output_folder, exist_ok=True)

# Process football images
for filename in os.listdir(input_folder):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        image_path = os.path.join(input_folder, filename)

        # Detect human body keypoints
        results = model(
            image_path,
            conf=0.25,
            imgsz=1280,
            verbose=False
        )

        # Draw clean skeleton lines without boxes or text
        annotated_image = results[0].plot(
            boxes=False,
            labels=False,
            conf=False,
            kpt_line=True,
            kpt_radius=2,
            line_width=2
        )

        # Save result
        output_path = os.path.join(output_folder, filename)

        cv2.imwrite(output_path, annotated_image)

        print("Processed:", filename)

print("PLAYER POSE DETECTION COMPLETED!")
