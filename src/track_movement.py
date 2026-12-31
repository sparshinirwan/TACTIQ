
from ultralytics import YOLO
import cv2
import os
import math
from collections import defaultdict, deque

# Load YOLO model
model = YOLO("yolo11n.pt")

# Original football video
video_path = "data/videos/match.mp4"

# Output video
output_folder = "outputs/movement_tracking"
os.makedirs(output_folder, exist_ok=True)

# Store recent positions of each player
tracks = defaultdict(lambda: deque(maxlen=30))

# Different colours for player IDs
def get_color(player_id):
    return (
        (player_id * 67) % 255,
        (player_id * 137) % 255,
        (player_id * 197) % 255
    )

# Open video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

output_path = os.path.join(output_folder, "tracked_match.mp4")

writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

print("TACTIQ MOVEMENT TRACKING STARTED")

# Track players frame by frame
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
        scores = result.boxes.conf.cpu().tolist()

        for box, player_id, score in zip(boxes, ids, scores):

            x1, y1, x2, y2 = map(int, box)

            # Position near player's feet
            center_x = (x1 + x2) // 2
            center_y = y2

            tracks[player_id].append((center_x, center_y))

            color = get_color(player_id)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # Draw player ID and confidence
            label = f"ID {player_id} | {score:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA
            )

            # Draw movement trail
            points = list(tracks[player_id])

            for i in range(1, len(points)):

                cv2.line(
                    frame,
                    points[i - 1],
                    points[i],
                    color,
                    3,
                    cv2.LINE_AA
                )

            # Draw direction arrow
            if len(points) >= 2:

                cv2.arrowedLine(
                    frame,
                    points[-2],
                    points[-1],
                    color,
                    2,
                    cv2.LINE_AA,
                    tipLength=0.4
                )

    writer.write(frame)

cap.release()
writer.release()

print("PLAYER MOVEMENT TRACKING COMPLETED!")
print("Saved:", output_path)
