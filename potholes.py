

import cv2
import torch
import numpy as np
from pathlib import Path

# Configuration - UPDATE THESE PATHS

VIDEO_PATH = "input_video.mp4"  # Path to your input video
MODEL_PATH = "D:/Work/Code/VS Code/yolov5/runs/train/exp5/weights/best.pt"  # Your trained model
OUTPUT_PATH = "D:/Work/Code/VS Code/yolov5/pothole_output.mp4"
CONF_THRESHOLD = 0.5  # Confidence threshold
IOU_THRESHOLD = 0.45  # IoU threshold
FRAME_SKIP = 2  # Process every nth frame (for faster processing)

def main():
    # Load YOLOv5 model
    model = torch.hub.load('ultralytics/yolov5', 'custom', path=MODEL_PATH, force_reload=True)
    model.conf = CONF_THRESHOLD
    model.iou = IOU_THRESHOLD

    # Open video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise ValueError(f"Could not open video {VIDEO_PATH}")

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))
    if not out.isOpened():
        raise IOError(f"Could not create output video {OUTPUT_PATH}")

    frame_count = 0
    pothole_count = 0

    print(f"Processing video: {VIDEO_PATH}")
    print(f"Resolution: {width}x{height} @ {fps} FPS")
    print(f"Total frames: {total_frames}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        if frame_count % FRAME_SKIP != 0:
            continue
        
        # Convert BGR to RGB and run inference
        results = model(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Process detections
        detections = results.pandas().xyxy[0]
        current_potholes = 0
        
        for _, det in detections.iterrows():
            if det['confidence'] > CONF_THRESHOLD:
                x1, y1, x2, y2 = int(det['xmin']), int(det['ymin']), int(det['xmax']), int(det['ymax'])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                label = f"Pothole: {det['confidence']:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                current_potholes += 1
        
        pothole_count += current_potholes
        out.write(frame)
        
        if frame_count % 100 == 0:
            print(f"Processed {frame_count}/{total_frames} frames | Potholes: {current_potholes}")

    # Release resources
    cap.release()
    out.release()  # This finalizes the video file
    
    print(f"\nProcessing complete!")
    print(f"Total frames processed: {frame_count}")
    print(f"Total potholes detected: {pothole_count}")
    print(f"Output saved to: {Path(OUTPUT_PATH).absolute()}")

if __name__ == "__main__":
    main()

