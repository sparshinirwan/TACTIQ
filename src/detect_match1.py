
from ultralytics import YOLO
import cv2
import os

# Load YOLO detection model
model = YOLO("yolo11n.pt")

# Original dataset
input_folder = "data/frames"

# New output folder
output_folder = "outputs/match1_clean"

os.makedirs(output_folder, exist_ok=True)

# Process each extracted frame
for filename in sorted(os.listdir(input_folder)):

    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image_path = os.path.join(input_folder, filename)
    image = cv2.imread(image_path)

    if image is None:
        continue

    # Detect people
    results = model(
        image,
        classes=[0],
        conf=0.25,
        imgsz=1280,
        verbose=False
    )

    output = image.copy()

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            score = float(box.conf[0])

            # Clean rectangular box
            green = (50, 220, 100)

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                green,
                2
            )

            # Minimal confidence label
            label = f"{score:.2f}"

            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.5
            thickness = 1

            (tw, th), _ = cv2.getTextSize(
                label, font, scale, thickness
            )

            label_y = max(th + 8, y1)

            cv2.rectangle(
                output,
                (x1, label_y - th - 8),
                (x1 + tw + 8, label_y),
                green,
                -1
            )

            cv2.putText(
                output,
                label,
                (x1 + 4, label_y - 4),
                font,
                scale,
                (0, 0, 0),
                thickness,
                cv2.LINE_AA
            )

    # Save processed image
    output_path = os.path.join(
        output_folder, filename
    )

    cv2.imwrite(output_path, output)

    print("Processed:", filename)

print("TACTIQ MATCH 1 DETECTION COMPLETED!")
