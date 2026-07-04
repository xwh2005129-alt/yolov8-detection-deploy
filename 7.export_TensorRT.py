from ultralytics import YOLO
from pathlib import Path
import glob
import numpy as np

model=YOLO("models/best.pt")
Path_export=r"models\best.engine"
if not Path(Path_export).exists():
    model.export(format="engine",
                dynamic=True,
                device=0,
                imgsz=640,
                batch=64  #1->8->16->32->64->128->256
                          #之后改动态不要写batch，dynamic保持true
                )
weight=Path(Path_export)

test_data=glob.glob(r"dataset\images\val\*.jpg")
test=test_data[0:10]

pt_outputs=model.predict(
    source=test,
    iou=0.65,
    conf=0.35,
    save=False,
    device=0,
    imgsz=640
)

if not weight.exists():
    print("没有目标文件，请重新导入")
else:
    print(f"engine路径: {weight}")
    Tensor_model=YOLO(weight)

    Tensor_outputs=Tensor_model.predict(
        source=test,
        iou=0.65,
        conf=0.35,
        save=False,
        device=0
    )
    print("开始对比 pt 和 TensorRT")
    for i in range(len(test)):
        pt_b = pt_outputs[i].boxes
        trt_b = Tensor_outputs[i].boxes

        print("第", i, "张图")
        print("pt框数:", len(pt_b), "tensor框数:", len(trt_b))

        if len(pt_b) != len(trt_b):
            print("框数量不一样，跳过这张")
            print("-" * 40)
            continue

        if len(pt_b) == 0:
            print("这张图没检测到东西")
            print("-" * 40)
            continue

        cls_same = (pt_b.cls.cpu() == trt_b.cls.cpu()).all()
        conf_cha = np.abs(pt_b.conf.cpu().numpy() - trt_b.conf.cpu().numpy()).max()
        xyxy_cha = np.abs(pt_b.xyxy.cpu().numpy() - trt_b.xyxy.cpu().numpy()).max()

        print("类别一样吗:", cls_same.item())
        print("conf最大差:", conf_cha)
        print("xyxy最大差:", xyxy_cha)
        print("-" * 40)

    print("对比结束")

