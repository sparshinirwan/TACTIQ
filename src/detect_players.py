
from ultralytics import YOLO
import cv2
import os

# 1. Load the AI model
model = YOLO("yolo11n.pt")

# 2. Define input and output folders
input_folder = "data/frames"
output_folder = "outputs/detections"

os.makedirs(output_folder, exist_ok=True)

# 3. Read all extracted football images
for filename in os.listdir(input_folder):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        image_path = os.path.join(input_folder, filename)

        # 4. Detect people in the image
        results = model(
    image_path,
    classes=[0],
    conf=0.15,
    imgsz=1280
)

        # 5. Draw detection boxes
        annotated_image = results[0].plot()

        # 6. Save the processed image
        output_path = os.path.join(output_folder, filename)

        cv2.imwrite(output_path, annotated_image)

        print("Processed:", filename)

print("PLAYER DETECTION COMPLETED!")

