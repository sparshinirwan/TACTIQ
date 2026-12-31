
import cv2
import os

# Video location
video_path = "data/videos/match.mp4"

# Folder to save extracted frames
output_folder = "data/frames"

os.makedirs(output_folder, exist_ok=True)

# Open football video
video = cv2.VideoCapture(video_path)

if not video.isOpened():
    print("Error: Cannot open video")
    exit()

# Get video information
fps = video.get(cv2.CAP_PROP_FPS)

print("TACTIQ VIDEO PROCESSING STARTED")
print("Video FPS:", fps)

frame_number = 0
saved_frames = 0

# Read video frame by frame
while True:

    success, frame = video.read()

    if not success:
        break

    # Save every 25th frame
    if frame_number % 25 == 0:

        filename = f"{output_folder}/frame_{saved_frames}.jpg"

        cv2.imwrite(filename, frame)

        saved_frames += 1

    frame_number += 1

video.release()

print("Total frames processed:", frame_number)
print("Frames saved:", saved_frames)
print("PROCESSING COMPLETED!")
