
import streamlit as st
import os
import json

# PAGE CONFIGURATION
st.set_page_config(
    page_title="TACTIQ | Football Intelligence",
    page_icon="⚽",
    layout="wide"
)

# HEADER
st.title("TACTIQ")
st.subheader("AI-Powered Football Tactical Intelligence")
st.markdown("---")

# MATCH SELECTION
match = st.sidebar.selectbox(
    "Select Match",
    ["Match 1", "Match 2"]
)

# MATCH FILE PATHS
if match == "Match 1":
    video = "outputs/movement_tracking/tracked_match.mp4"
    heatmap = "outputs/player_heatmaps/match1_heatmap.jpg"
    formation = "outputs/formations/match1_formation.jpg"
    movement = "outputs/movement_analysis/match1_movement_report.json"
    positioning = "outputs/player_positioning"

else:
    video = "outputs/movement_tracking2/tracked_match2.mp4"
    heatmap = "outputs/player_heatmaps2/match2_heatmap.jpg"
    formation = "outputs/formations2/match2_formation.jpg"
    movement = "outputs/movement_analysis2/match2_movement_report.json"
    positioning = "outputs/player_positioning2"


# DASHBOARD TITLE
st.header(f"{match} Intelligence Report")

# PLAYER TRACKING AND HEATMAP
col1, col2 = st.columns(2)

with col1:
    st.subheader("Player Movement Tracking")

    if os.path.exists(video):
        st.video(video)
    else:
        st.warning("Tracking video not found.")

with col2:
    st.subheader("Player Heatmap")

    if os.path.exists(heatmap):
        st.image(heatmap)
    else:
        st.warning("Heatmap not found.")


st.markdown("---")

# FORMATION ANALYSIS
st.subheader("Formation & Position Analysis")

if os.path.exists(formation):
    st.image(formation)
else:
    st.warning("Formation image not found.")


st.markdown("---")

# MOVEMENT STATISTICS
st.subheader("Player Movement Statistics")

if os.path.exists(movement):

    with open(movement, "r") as file:
        report = json.load(file)

    st.metric("Players Tracked", len(report))

    for player, details in report.items():

        with st.expander(player):

            st.write(
                "Positions recorded:",
                details["positions_recorded"]
            )

            st.write(
                "Movement distance (pixels):",
                details["movement_distance_pixels"]
            )

            st.write(
                "Forward movement frames:",
                details["forward_movement_frames"]
            )

            st.write(
                "Backward movement frames:",
                details["backward_movement_frames"]
            )

else:
    st.warning("Movement report not found.")


st.markdown("---")

# 2D PLAYER POSITIONING
st.subheader("2D Player Positioning")

if os.path.exists(positioning):

    images = sorted([
        filename
        for filename in os.listdir(positioning)
        if filename.lower().endswith(".jpg")
    ])

    if images:

        selected_image = st.selectbox(
            "Select Pitch Frame",
            images
        )

        image_path = os.path.join(
            positioning,
            selected_image
        )

        st.image(image_path)

    else:
        st.warning("No pitch images found.")

else:
    st.warning("Positioning folder not found.")


st.markdown("---")

# FOOTER
st.caption("TACTIQ | Football Tactical Intelligence Prototype")
