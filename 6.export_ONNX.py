from ultralytics import YOLO
import torch
from pathlib import Path
import glob

import numpy as np
import onnx


model=YOLO(r'models\best.pt')
device=0 if torch.cuda.is_available() else 'cpu'

ONNX=model.export(format="onnx",
                  dynamic=True,
                  device=device
                  )

weight=Path(ONNX)


if Path(weight).exists():
    print(f"导出成功,在{weight}")
    onnx_model=YOLO(weight)
    onnx.checker.check_model(onnx.load(weight))

    x_inputs=r'dataset\images\val'
    x=glob.glob(f"{x_inputs}/*.jpg")

    pt_outputs=model.predict(
        save=False,
        conf=0.35,
        iou=0.65,
        device=device,
        source=x[0:10]
    )
#    onnx_outputs=[]
    onnx_outputs=onnx_model.predict(
        save=False,
        conf=0.35,
        iou=0.65,
        device=device,
        source=x[0:10]
    )
    for i in range(len(x[0:10])):
        print("boxes cls ","pt:",pt_outputs[i].boxes.cls,"onnx:",onnx_outputs[i].boxes.cls)
        if len(pt_outputs[i].boxes)==len(onnx_outputs[i].boxes):
            print("conf: ",np.abs((pt_outputs[i].boxes.conf.cpu()).numpy()-(onnx_outputs[i].boxes.conf.cpu()).numpy()))
            print("xyxy:",np.abs((pt_outputs[i].boxes.xyxy.cpu()).numpy()-(onnx_outputs[i].boxes.xyxy.cpu()).numpy()))
else:
    print("没有找到导出文件，导出失败")

