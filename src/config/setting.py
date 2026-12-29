import datetime
from pathlib import Path

video_name = "Afternoon1.mp4"

# Video Path
ROOT_DIR = Path(__file__).resolve().parents[2]
video_path = (
    ROOT_DIR /
    "data" /
    "raw_video"/
    f"{video_name}"
)
#Check Video Path
if not video_path.exists():
    raise FileNotFoundError(
        f"Video not found: {video_path}"
    )

print("Video path:", video_path)

VIDEO_CONFIG = {
	"VIDEO_CAP" : video_path,
	"IS_CAM" : False,
	"CAM_APPROX_FPS": 3,
	"HIGH_CAM": True,
	"START_TIME": datetime.datetime(2020, 11, 5, 0, 0, 0, 0)
}

# YOLO Model Configuration
# Supported versions: yolov8n/s/m/l/x, yolov9n/s/m/c/e,
#                     yolov26n/s/m 
# For GPU support, change device from 'cpu' to 0 (or GPU device ID)
YOLO_CONFIG = {
	"MODEL_VERSION": "yolov8n.pt",  # Change to yolov26, yolov9, etc.
	"DEVICE": "auto"              # Use "cpu" or GPU device ID (0, 1, etc.)
}
POSE_CONFIG = {
    "MODEL_VERSION": "yolo26n-pose.pt",  # Change to yolov26, yolov9, etc.
    "DEVICE": "auto"              # Use "cpu" or GPU device ID (0, 1, etc.)
}
# Allow pose inference on visible tracks without a current detector match.
ESTIMATE_POSE_ON_PREDICTIONS = True

# Show individuals detected
SHOW_PROCESSING_OUTPUT = True
# Show individuals detected
SHOW_DETECT = True
# Data record
DATA_RECORD = True
# Target samples per second for recordings, capped at the source FPS.
DATA_RECORD_RATE = 5
# Check for restricted entry
RE_CHECK = False
# Restricted entry time (H:M:S)
RE_START_TIME = datetime.time(0,0,0) 
RE_END_TIME = datetime.time(23,0,0)
# Check for social distance violation
SD_CHECK = False
# Show tracking id
SHOW_TRACKING_ID = True
# Threshold for human detection minumun confindence
MIN_CONF = 0.2
# Seconds since the last matched detection, inclusive of each deadline.
TRACK_MAX_AGE = 3.0  # Keep a confirmed identity eligible for matching.
TRACK_PREDICTION_TIMEOUT = 1.0  # Show a predicted position during short gaps.
