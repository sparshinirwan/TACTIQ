
from ultralytics import YOLO
import cv2
import numpy as np
import os

model = YOLO("yolo11n.pt")

video_path = "data/videos/match2.mp4"
output_folder = "outputs/player_positioning2"
os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Cannot open video")
    exit()

PITCH_WIDTH = 800
PITCH_HEIGHT = 500

def draw_pitch():
    pitch = np.zeros((PITCH_HEIGHT, PITCH_WIDTH, 3), dtype=np.uint8)
    pitch[:] = (40, 120, 40)

    white = (255, 255, 255)

    cv2.rectangle(pitch, (20, 20), (780, 480), white, 2)
    cv2.line(pitch, (400, 20), (400, 480), white, 2)
    cv2.circle(pitch, (400, 250), 65, white, 2)
    cv2.circle(pitch, (400, 250), 4, white, -1)

    cv2.rectangle(pitch, (20, 130), (130, 370), white, 2)
    cv2.rectangle(pitch, (650, 130), (780, 370), white, 2)

    return pitch

print("TACTIQ MATCH 2 PLAYER POSITIONING STARTED")

frame_count = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=0.25,
        imgsz=1280,
        verbose=False
    )

    pitch = draw_pitch()
    result = results[0]

    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().tolist()

        for box, player_id in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)

            center_x = (x1 + x2) // 2
            center_y = y2

            pitch_x = int((center_x / frame.shape[1]) * 760 + 20)
            pitch_y = int((center_y / frame.shape[0]) * 460 + 20)

            pitch_x = max(20, min(780, pitch_x))
            pitch_y = max(20, min(480, pitch_y))

            cv2.circle(pitch, (pitch_x, pitch_y), 8, (0, 255, 255), -1)

            cv2.putText(
                pitch, str(player_id),
                (pitch_x + 10, pitch_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1
            )

    output_path = os.path.join(
        output_folder, f"pitch_{frame_count}.jpg"
    )

    cv2.imwrite(output_path, pitch)

    frame_count += 1

    if frame_count % 100 == 0:
        print("Processed frames:", frame_count)

cap.release()

print("MATCH 2 PLAYER POSITIONING COMPLETED!")
print("Total pitch frames:", frame_count)
print("Saved in:", output_folder)
