#可以直接用yolo自带的指令推理
#yolo + 任务类型 + 子命令 + 参数1=值 + 参数2=值 + 参数3=值 +······
#例如：yolo detect predict model=models\best.pt source=dataset\images\val\000019.jpg save=True
#如果save是True，最终保存在~\runs\detect\predict

from ultralytics import YOLO
import cv2

model=YOLO(r'models\best.pt')
val_source=r'dataset\images\val'

#help(model.predict)
result=model.predict(
    source=val_source,
    imgsz=640,
    conf=0.35,
    iou=0.65,
    save=True,
    project='predict',
    name='val-1',
    verbose=False,
    device=0 
)

for r in result[0:3]:
    content=f"检测出{len(r.boxes)}个类,每个框的中心坐标是{r.boxes.xyxy},每个框的类是{r.boxes.cls}置信度是{r.boxes.conf}"
    print(f"检测结果是{content}\n")
    r=r.plot()
    cv2.imshow("imgs",r)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


