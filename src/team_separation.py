
from ultralytics import YOLO
import cv2
import numpy as np
import os
import subprocess
from collections import defaultdict, Counter

# ---------------- SETTINGS ----------------

model = YOLO("yolo11n.pt")

video_path = "data/videos/match.mp4"
output_folder = "outputs/team_separation"

os.makedirs(output_folder, exist_ok=True)

temp_video = os.path.join(output_folder, "temp_team.mp4")
output_path = os.path.join(output_folder, "team_separated.mp4")

# Open original video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Cannot open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Use high-quality intermediate encoding
writer = cv2.VideoWriter(
    temp_video,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

# Team colours in BGR
TEAM_A_COLOR = (255, 255, 255)  # White
TEAM_B_COLOR = (255, 100, 0)    # Blue
UNKNOWN_COLOR = (180, 180, 180)

# Store stable team predictions
player_teams = defaultdict(list)

print("TACTIQ TEAM SEPARATION STARTED")

frame_count = 0

# ---------------- PROCESS VIDEO ----------------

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

            # Keep coordinates inside the image
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            box_height = y2 - y1
            box_width = x2 - x1

            if box_height <= 0 or box_width <= 0:
                continue

            # Crop central upper body to reduce background pixels
            jersey_y1 = y1 + int(box_height * 0.18)
            jersey_y2 = y1 + int(box_height * 0.48)

            jersey_x1 = x1 + int(box_width * 0.20)
            jersey_x2 = x2 - int(box_width * 0.20)

            jersey = frame[
                jersey_y1:jersey_y2,
                jersey_x1:jersey_x2
            ]

            if jersey.size == 0:
                continue

            # Convert to HSV
            hsv = cv2.cvtColor(jersey, cv2.COLOR_BGR2HSV)

            # White jersey pixels
            white_mask = cv2.inRange(
                hsv,
                np.array([0, 0, 150]),
                np.array([180, 80, 255])
            )

            # Blue jersey pixels
            blue_mask = cv2.inRange(
                hsv,
                np.array([90, 50, 40]),
                np.array([135, 255, 255])
            )

            total = jersey.shape[0] * jersey.shape[1]

            white_ratio = cv2.countNonZero(white_mask) / total
            blue_ratio = cv2.countNonZero(blue_mask) / total

            # Classify jersey
            detected_team = "UNKNOWN"

            if white_ratio > 0.30 and white_ratio > blue_ratio:
                detected_team = "TEAM A"

            elif blue_ratio > 0.15:
                detected_team = "TEAM B"

            # Save reliable observations
            if detected_team != "UNKNOWN":
                player_teams[player_id].append(detected_team)

            # Keep only recent observations
            recent = player_teams[player_id][-15:]

            if recent:
                team = Counter(recent).most_common(1)[0][0]
            else:
                team = "UNKNOWN"

            if team == "TEAM A":
                color = TEAM_A_COLOR
            elif team == "TEAM B":
                color = TEAM_B_COLOR
            else:
                color = UNKNOWN_COLOR

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # Draw readable label with dark background
            label = f"{team} | ID {player_id}"

            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.5
            thickness = 1

            (text_w, text_h), _ = cv2.getTextSize(
                label, font, scale, thickness
            )

            label_y = max(text_h + 10, y1)

            cv2.rectangle(
                frame,
                (x1, label_y - text_h - 8),
                (x1 + text_w + 8, label_y),
                color,
                -1
            )

            text_color = (0, 0, 0) if team == "TEAM A" else (255, 255, 255)

            cv2.putText(
                frame,
                label,
                (x1 + 4, label_y - 4),
                font,
                scale,
                text_color,
                thickness,
                cv2.LINE_AA
            )

    writer.write(frame)
    frame_count += 1

    if frame_count % 100 == 0:
        print("Processed frames:", frame_count)

cap.release()
writer.release()

# ---------------- FINAL ENCODING ----------------

print("Encoding final high-quality video...")

subprocess.run([
    "ffmpeg",
    "-y",
    "-i", temp_video,
    "-c:v", "libx264",
    "-preset", "slow",
    "-crf", "16",
    "-pix_fmt", "yuv420p",
    "-c:a", "copy",
    output_path
], check=True)

if os.path.exists(temp_video):
    os.remove(temp_video)

print("TEAM SEPARATION COMPLETED!")
print("Resolution:", width, "x", height)
print("Total frames:", frame_count)
print("Saved:", output_path)
