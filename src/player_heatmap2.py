
from ultralytics import YOLO
import cv2
import numpy as np
import os

model = YOLO("yolo11n.pt")

video_path = "data/videos/match2.mp4"
output_folder = "outputs/player_heatmaps2"
os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Cannot open video")
    exit()

pitch_width = 800
pitch_height = 500

heatmap = np.zeros((pitch_height, pitch_width), dtype=np.float32)

def draw_pitch():
    pitch = np.zeros((pitch_height, pitch_width, 3), dtype=np.uint8)
    pitch[:] = (40, 120, 40)

    white = (255, 255, 255)

    cv2.rectangle(pitch, (20, 20), (780, 480), white, 2)
    cv2.line(pitch, (400, 20), (400, 480), white, 2)
    cv2.circle(pitch, (400, 250), 65, white, 2)
    cv2.circle(pitch, (400, 250), 4, white, -1)
    cv2.rectangle(pitch, (20, 130), (130, 370), white, 2)
    cv2.rectangle(pitch, (650, 130), (780, 370), white, 2)

    return pitch

print("TACTIQ MATCH 2 HEATMAP STARTED")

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

    result = results[0]

    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            center_x = (x1 + x2) // 2
            center_y = y2

            pitch_x = int((center_x / frame.shape[1]) * 760 + 20)
            pitch_y = int((center_y / frame.shape[0]) * 460 + 20)

            pitch_x = max(20, min(780, pitch_x))
            pitch_y = max(20, min(480, pitch_y))

            cv2.circle(heatmap, (pitch_x, pitch_y), 12, 1, -1)

    frame_count += 1

    if frame_count % 100 == 0:
        print("Processed frames:", frame_count)

cap.release()

heatmap = cv2.GaussianBlur(heatmap, (0, 0), 15)
heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
heatmap = heatmap.astype(np.uint8)

heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

pitch = draw_pitch()

output = cv2.addWeighted(pitch, 0.5, heatmap_color, 0.5, 0)

output_path = os.path.join(output_folder, "match2_heatmap.jpg")
cv2.imwrite(output_path, output)

print("MATCH 2 HEATMAP COMPLETED!")
print("Saved:", output_path)
