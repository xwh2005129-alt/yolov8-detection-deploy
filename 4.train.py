from ultralytics import YOLO
import torch
from pathlib import Path

device=0 if torch.cuda.is_available() else "cpu"

weight=Path(__file__).resolve().parent/"yolov8n.pt"
if weight.exists():
    model=YOLO(str(weight))
else:
    model=YOLO("yolov8n.pt")

model.train(
    data="configs/data.yaml",
    epochs=30,
    imgsz=640,
    batch=8,
    device=device,
    project="model",
    name="YOLOv8n_voc",
    workers=0,
    lr0=1e-2,           #初始学习率lr0，结束时学习率时lrf
    resume=False 
)