
import cv2
import os

video_path = "data/videos/match2.mp4"
output_folder = "data/frames2"

os.makedirs(output_folder, exist_ok=True)

video = cv2.VideoCapture(video_path)

if not video.isOpened():
    print("Error: Cannot open match2.mp4")
    exit()

fps = video.get(cv2.CAP_PROP_FPS)

print("TACTIQ NEW VIDEO PROCESSING STARTED")
print("Video FPS:", fps)

frame_number = 0
saved_frames = 0

while True:
    success, frame = video.read()

    if not success:
        break

    # Save approximately 2 frames per second
    if frame_number % max(1, round(fps / 2)) == 0:
        filename = f"{output_folder}/frame_{saved_frames}.jpg"
        cv2.imwrite(filename, frame)
        saved_frames += 1

    frame_number += 1

video.release()

print("Frames processed:", frame_number)
print("Frames saved:", saved_frames)
print("NEW VIDEO EXTRACTION COMPLETED!")
