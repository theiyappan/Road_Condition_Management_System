# Road Condition Monitoring System

Detects road damage in images and video with a YOLOv5 model fine-tuned on a custom dataset.

This repository holds the computer vision part of the project: the dataset configuration, a video detection script, and the YOLOv5 code used for training and inference.

## Detected classes

`clean_road` · `crack` · `pothole` · `waterlog`

## What's specific to this project

| File | Purpose |
| --- | --- |
| [`data.yaml`](data.yaml) | Dataset paths and the four road condition classes |
| [`potholes.py`](potholes.py) | Runs a trained model on a video and saves an annotated copy |

The rest of the repository is [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5).

## Setup

Use Python 3.8 or later. A CUDA GPU is recommended for training.

```sh
git clone https://github.com/theiyappan/Road_Condition_Management_System.git
cd Road_Condition_Management_System
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dataset and trained weights are not included. You need your own images labelled in YOLO format, with the `train`, `val` and `test` paths in `data.yaml` pointing to them.

## Train

```sh
python train.py --img 640 --batch 16 --epochs 100 --data data.yaml --weights yolov5s.pt
```

The best weights are saved to `runs/train/exp/weights/best.pt`. Later runs use `exp2`, `exp3` and so on.

## Detect

On images, a video or a webcam:

```sh
python detect.py --weights runs/train/exp/weights/best.pt --source road.mp4
python detect.py --weights runs/train/exp/weights/best.pt --source 0
```

Results are saved under `runs/detect/`.

To use the project's video script, set `VIDEO_PATH`, `MODEL_PATH` and `OUTPUT_PATH` at the top of `potholes.py`, then run:

```sh
python potholes.py
```

It processes every second frame, draws boxes around detections and prints a total. It labels every detection "Pothole", whatever its class, and counts detections per frame, so one pothole seen in ten frames counts ten times. Use `detect.py` when you need the class names.

## Evaluate

```sh
python val.py --weights runs/train/exp/weights/best.pt --data data.yaml
```

## License and credits

Built on [YOLOv5](https://github.com/ultralytics/yolov5) by Ultralytics and distributed under the [AGPL-3.0 license](LICENSE).
