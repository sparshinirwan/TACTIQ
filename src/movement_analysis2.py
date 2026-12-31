
from ultralytics import YOLO
import cv2
import os
import math
import json
from collections import defaultdict

model = YOLO("yolo11n.pt")

video_path = "data/videos/match2.mp4"
output_folder = "outputs/movement_analysis2"
os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Cannot open video")
    exit()

player_tracks = defaultdict(list)

print("TACTIQ MATCH 2 MOVEMENT ANALYSIS STARTED")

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

            player_tracks[player_id].append(
                (center_x, center_y)
            )

    frame_count += 1

    if frame_count % 100 == 0:
        print("Processed frames:", frame_count)

cap.release()

report = {}

for player_id, positions in player_tracks.items():

    total_distance = 0
    forward = 0
    backward = 0

    for i in range(1, len(positions)):

        previous = positions[i - 1]
        current = positions[i]

        dx = current[0] - previous[0]
        dy = current[1] - previous[1]

        distance = math.sqrt(dx**2 + dy**2)
        total_distance += distance

        if dy < -2:
            forward += 1
        elif dy > 2:
            backward += 1

    report[f"Player {player_id}"] = {
        "positions_recorded": len(positions),
        "movement_distance_pixels": round(total_distance, 2),
        "forward_movement_frames": forward,
        "backward_movement_frames": backward
    }

report_path = os.path.join(
    output_folder, "match2_movement_report.json"
)

with open(report_path, "w") as file:
    json.dump(report, file, indent=4)

print("\nMATCH 2 MOVEMENT ANALYSIS COMPLETED!")
print("Players tracked:", len(player_tracks))
print("Report saved:", report_path)

for player, details in report.items():
    print(
        player,
        "| Distance:", details["movement_distance_pixels"],
        "| Positions:", details["positions_recorded"]
    )
