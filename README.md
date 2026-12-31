
# TACTIQ – AI-Powered Football Tactical Analysis

TACTIQ is a computer vision-based football analysis project that uses YOLO and OpenCV to detect players, track their movements, and generate visual tactical insights from match footage.

The project currently processes two football match videos and generates player tracking visualisations, approximate pitch positioning, heatmaps, and movement reports.

## Features

- Player Detection: Detects football players in match footage using YOLO.
- Player Tracking: Tracks detected players across video frames using ByteTrack.
- Movement Trails: Displays coloured movement trails and direction arrows to visualise player movement.
- 2D Player Positioning: Maps detected player positions onto a simplified top-down football pitch.
- Player Heatmaps: Generates heatmaps showing areas with frequent player detections.
- Zone Analysis: Divides the pitch into defensive, midfield, and attacking zones to examine player distribution.
- Movement Statistics: Generates reports containing recorded positions, estimated movement distance in pixels, and directional movement counts.

## Tech Stack

- Python
- YOLO (Ultralytics)
- OpenCV
- ByteTrack
- NumPy
- Streamlit

## Project Structure

```text
TACTIQ/
│
├── data/
│   └── videos/
│
├── models/
│
├── src/
│   ├── detect_players.py
│   ├── detect_match1.py
│   ├── track_movement.py
│   ├── track_movement2.py
│   ├── player_positioning.py
│   ├── player_positioning2.py
│   ├── player_heatmap.py
│   ├── player_heatmap2.py
│   ├── formation_detection.py
│   ├── formation_detection2.py
│   ├── movement_analysis.py
│   └── movement_analysis2.py
│
├── outputs/
│   ├── final_demos/
│   │   ├── match1_tracking.mp4
│   │   └── match2_tracking.mp4
│   ├── movement_tracking/
│   ├── movement_tracking2/
│   ├── player_positioning/
│   ├── player_positioning2/
│   ├── player_heatmaps/
│   ├── player_heatmaps2/
│   ├── formations/
│   ├── formations2/
│   ├── movement_analysis/
│   └── movement_analysis2/
│
├── app.py
├── dashboard.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/TACTIQ.git
cd TACTIQ
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download or add your football videos inside:

```text
data/videos/
```

The current scripts expect the input videos to be named:

```text
match.mp4
match2.mp4
```

## Running the Project

Run the player tracking scripts:

```bash
python src/track_movement.py
python src/track_movement2.py
```

Run the positioning scripts:

```bash
python src/player_positioning.py
python src/player_positioning2.py
```

Generate heatmaps:

```bash
python src/player_heatmap.py
python src/player_heatmap2.py
```

Generate zone analysis:

```bash
python src/formation_detection.py
python src/formation_detection2.py
```

Generate movement reports:

```bash
python src/movement_analysis.py
python src/movement_analysis2.py
```

## Demo Outputs

The project includes processed tracking videos for two football matches:

- `outputs/final_demos/match1_tracking.mp4`
- `outputs/final_demos/match2_tracking.mp4`

Additional outputs include player heatmaps, pitch-positioning images, zone-distribution visualisations, and movement reports.

## Current Limitations

- Player IDs are temporary tracking IDs and may change when players become occluded or the camera changes.
- Team classification is experimental and may not reliably distinguish both teams.
- Pitch positioning is an approximate mapping of video coordinates, not calibrated real-world pitch coordinates.
- Movement distances are measured in pixels, not metres.
- Zone analysis shows approximate player distribution; it does not yet identify standard football formations such as 4-3-3 or 4-4-2.
- Results depend on video quality, camera angle, and player visibility.

## Future Improvements

- More reliable team classification.
- Accurate pitch calibration and player positioning.
- Formation recognition.
- Ball detection and tracking.
- Tactical pattern recognition.
- Automated match analysis reports.

---

TACTIQ

*Turning football footage into visual tactical insights.*
