
from ultralytics import YOLO
import cv2
import numpy as np
import os
from collections import Counter

model = YOLO("yolo11n.pt")

video_path = "data/videos/match.mp4"
output_folder = "outputs/formations"
os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Cannot open video")
    exit()

PITCH_WIDTH = 800
PITCH_HEIGHT = 500

all_positions = []

print("TACTIQ FORMATION DETECTION STARTED")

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
        ids = result.boxes.id.int().cpu().tolist()

        for box, player_id in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)

            center_x = (x1 + x2) // 2
            center_y = y2

            pitch_x = int((center_x / frame.shape[1]) * 760 + 20)
            pitch_y = int((center_y / frame.shape[0]) * 460 + 20)

            pitch_x = max(20, min(780, pitch_x))
            pitch_y = max(20, min(480, pitch_y))

            all_positions.append((pitch_x, pitch_y))

    frame_count += 1

    if frame_count % 100 == 0:
        print("Processed frames:", frame_count)

cap.release()

if not all_positions:
    print("No players detected.")
    exit()

positions = np.array(all_positions)

# Divide pitch into three horizontal zones
defense = np.sum(positions[:, 1] < 173)
midfield = np.sum((positions[:, 1] >= 173) & (positions[:, 1] < 327))
attack = np.sum(positions[:, 1] >= 327)

total = defense + midfield + attack

defense_pct = defense / total * 100
midfield_pct = midfield / total * 100
attack_pct = attack / total * 100

pitch = np.zeros((PITCH_HEIGHT, PITCH_WIDTH, 3), dtype=np.uint8)
pitch[:] = (40, 120, 40)

white = (255, 255, 255)

cv2.rectangle(pitch, (20, 20), (780, 480), white, 2)
cv2.line(pitch, (400, 20), (400, 480), white, 2)
cv2.circle(pitch, (400, 250), 65, white, 2)

for x, y in all_positions[::max(1, len(all_positions)//300)]:
    cv2.circle(pitch, (x, y), 4, (0, 255, 255), -1)

cv2.putText(pitch, "TACTIQ - MATCH 1 POSITION ANALYSIS",
            (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, white, 2)

cv2.putText(pitch, f"Defensive zone: {defense_pct:.1f}%",
            (25, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.55, white, 2)

cv2.putText(pitch, f"Midfield zone: {midfield_pct:.1f}%",
            (280, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.55, white, 2)

cv2.putText(pitch, f"Attacking zone: {attack_pct:.1f}%",
            (550, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.55, white, 2)

output_path = os.path.join(output_folder, "match1_formation.jpg")
cv2.imwrite(output_path, pitch)

print("\nMATCH 1 POSITION ANALYSIS COMPLETED!")
print("Defensive zone:", round(defense_pct, 1), "%")
print("Midfield zone:", round(midfield_pct, 1), "%")
print("Attacking zone:", round(attack_pct, 1), "%")
print("Saved:", output_path)
