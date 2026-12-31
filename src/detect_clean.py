
from ultralytics import YOLO
import cv2
import os

model = YOLO("yolo11n-pose.pt")

input_folder = "data/frames2"
output_folder = "outputs/clean_v2"

os.makedirs(output_folder, exist_ok=True)

# COCO human skeleton connections
connections = [
    (5, 6), (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16)
]

for filename in os.listdir(input_folder):

    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image_path = os.path.join(input_folder, filename)
    image = cv2.imread(image_path)

    if image is None:
        continue

    results = model(
        image,
        conf=0.40,
        imgsz=1280,
        verbose=False
    )

    result = results[0]
    output = image.copy()

    if result.boxes is not None and result.keypoints is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        keypoints = result.keypoints.xy.cpu().numpy()

        keypoint_conf = None
        if result.keypoints.conf is not None:
            keypoint_conf = result.keypoints.conf.cpu().numpy()

        for i, box in enumerate(boxes):

            x1, y1, x2, y2 = map(int, box)
            width = x2 - x1
            height = y2 - y1
            score = float(scores[i])

            # Filter small background detections
            if height < 100 or width < 30:
                continue

            if height / max(width, 1) < 1.1:
                continue

            # Draw clean rectangle
            green = (50, 220, 100)

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                green,
                2
            )

            # Minimal confidence label
            label = f"PLAYER {score:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX

            cv2.putText(
                output,
                label,
                (x1, max(18, y1 - 8)),
                font,
                0.5,
                green,
                1,
                cv2.LINE_AA
            )

            # Draw body joints
            points = keypoints[i]

            for a, b in connections:

                pa = points[a]
                pb = points[b]

                if keypoint_conf is not None:
                    if keypoint_conf[i][a] < 0.35:
                        continue
                    if keypoint_conf[i][b] < 0.35:
                        continue

                if pa[0] <= 0 or pa[1] <= 0:
                    continue
                if pb[0] <= 0 or pb[1] <= 0:
                    continue

                cv2.line(
                    output,
                    tuple(map(int, pa)),
                    tuple(map(int, pb)),
                    (255, 180, 40),
                    2,
                    cv2.LINE_AA
                )

            # Draw visible keypoints
            for j, point in enumerate(points):

                if keypoint_conf is not None:
                    if keypoint_conf[i][j] < 0.35:
                        continue

                px, py = map(int, point)

                if px > 0 and py > 0:
                    cv2.circle(
                        output,
                        (px, py),
                        3,
                        (255, 255, 255),
                        -1
                    )

    cv2.imwrite(
        os.path.join(output_folder, filename),
        output
    )

    print("Processed:", filename)

print("TACTIQ CLEAN V2 COMPLETED!")
