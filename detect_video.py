from ultralytics import YOLO
import argparse
from collections import Counter

# Load our PPE detection model
model = YOLO("./ppe.pt")

# Command-line argument for video path
parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True, help="Path to input video")
args = parser.parse_args()

print("\nStarting PPE detection...")
print("Model classes:", model.names)

# Run detection
results = model.predict(
    source=args.video,
    conf=0.25,
    imgsz=640,
    save=True,
    show=True,
    verbose=False
)

print("\nDetection completed.")