from fastapi import FastAPI,File,UploadFile,HTTPException
from fastapi.responses import Response
from ultralytics import YOLO
import numpy as np
import cv2
import torch
import io,zipfile
from pathlib import Path
from typing import Annotated,List
import llm 
import json


onnx_model=YOLO(r"models\best.onnx")
sor1_model=YOLO(r"models\best-batch1.engine")
sor8_model=YOLO(r"models\best-batch8.engine")
sor16_model=YOLO(r"models\best-batch16.engine")
sor32_model=YOLO(r"models\best-batch32.engine")
app=FastAPI()
device=0 if torch.cuda.is_available() else 'cpu'



async def predict_image(file,backend):
    imgs=[]
    filename=[]
    for i in file:
        content=await i.read()
        nmp=np.frombuffer(content,np.uint8)
        img=cv2.imdecode(nmp,cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400,detail="error: invalid image")
        filename.append(i.filename)
        imgs.append(img)

    if len(imgs) == 0:
        raise HTTPException(status_code=400,detail="error: no valid images")
    if len(imgs) >32:
        raise HTTPException(status_code=400,detail="error: max 32 images")
    if len(imgs) !=len(filename):
        raise HTTPException(status_code=500, detail="img and filename mismatch")
    
    actual_model='trt'
    batch=1

    result=[]
    if (backend=="auto" and device==0 and len(imgs)==1) or (backend=="trt" and device==0 and len(imgs)==1):
        model=sor1_model
    elif (backend=="auto" and device==0 and len(imgs)>1 and len(imgs)<=8) or (backend=="trt" and device==0 and len(imgs)>1 and len(imgs)<=8):
        model=sor8_model
        batch=8
    elif (backend=="auto" and device==0 and len(imgs)>8 and len(imgs)<=16) or (backend=="trt" and device==0 and len(imgs)>8 and len(imgs)<=16):
        model=sor16_model
        batch=16
    elif (backend=="auto" and device==0 and len(imgs)>16 and len(imgs)<=32) or (backend=="trt" and device==0 and len(imgs)>16 and len(imgs)<=32):
        model=sor32_model
        batch=32

    elif (backend in ("auto","trt") and device=='cpu') or (backend=="onnx") :
        model=onnx_model
        actual_model='onnx'    
 

    if backend=="trt" and not torch.cuda.is_available():
        raise HTTPException(status_code=400,detail="error: trt not suitable environment")
    if backend not in ("trt","onnx","auto"):
        raise HTTPException(status_code=400,detail="error: not find model")
    
    result=model.predict(
    source=imgs,
    iou=0.65,
    conf=0.35,
    save=False,
    imgsz=640,
    batch=batch,
    device=device
    )

    return actual_model,result,filename,batch


def build_detect_json(actual_model,results,filename,batch,summary:bool):
    jsons=[]
    for i in range(len(results)):
        r=results[i]
        names=r.names
        if not summary:
            smys=[]
        else:
            smys=[f"图中出现了{names[int(id)]},位于{xyxy.tolist()}，对应的置信度是{float(conf):.2f}"
                    for id,xyxy,conf in zip(r.boxes.cls.cpu(),r.boxes.xyxy.cpu(),r.boxes.conf.cpu())]
        jsons.append({
            "filename": filename[i],
            "summary": [] if not summary else [str(s) for s in smys],
            "detections": [
                {"class_id": int(class_id), "class_name": names[int(class_id)],
                 "conf": float(class_conf), "xyxy": class_ip.tolist()}
                for class_id, class_conf, class_ip in zip(
                r.boxes.cls.cpu().numpy(),r.boxes.conf.cpu().numpy(),r.boxes.xyxy.cpu().numpy())
            ],
        })
    return {
        "backend": actual_model,
        "batch_size": batch,
        "count": len(results),
        "results": jsons,
    }


@app.get("/health")
def health():
    return {"status":"Ok"}

@app.post("/detect")
async def detect(file:UploadFile=File(...),
                 backend:str="auto",
                 summary:bool=False
                 ):
    actual_model,results,filename,batch=await predict_image([file],backend)
    return build_detect_json(actual_model,results,filename,batch,summary)

@app.post("/detect/batch")
async def detect_batch(files:List[UploadFile]=File(...),
                      backend:str="auto",
                      summary:bool=False
                 ):
    actual_model,results,filename,batch=await predict_image(files,backend)
    return build_detect_json(actual_model,results,filename,batch,summary)

@app.post("/detect/images")
async def image(file:UploadFile=File(...),
                backend:str="auto"):
    _,results,filenames,_=await predict_image([file],backend)
    vis_img=results[0].plot()
    ok,buf=cv2.imencode(".jpg",vis_img,[cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="error: encode failed")
    return Response(content=buf.tobytes(),media_type="image/jpeg")
    
@app.post("/detect/images/batch")
async def image_batch(files:List[UploadFile]=File(...),
                      backend:str="auto"):
    _,results,filenames,_=await predict_image(files,backend)
    item=[]
    for i in range(len(results)):
        result=results[i]
        vis_img=result.plot()
        ok,buf=cv2.imencode('.jpg',vis_img,[cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise HTTPException(status_code=500,detail="error: encode failed")
        item.append((f"{i}_{Path(filenames[i]).name}",buf.tobytes()))

    if len(item)==1:
        return Response(content=item[0][1],media_type="image/jpeg")
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,"w",compression=zipfile.ZIP_DEFLATED) as zf:
        for name,data in item:
            zf.writestr(name,data)
    mem.seek(0)
    return Response(mem.read(),media_type="application/zip",headers={"Content-Disposition":"attachment;filename=detect_vis.zip"})

@app.post("/detect/llm")
async def llm_output(file:UploadFile=File(...),
                     backend:str="auto"):
    actual_model,results,filenames,batch=await predict_image([file],backend)
    vis_img=results[0].plot()
    ok,buf=cv2.imencode(".jpg",vis_img,[cv2.IMWRITE_JPEG_QUALITY,85])
    if not ok:
        raise HTTPException(status_code=500,detail="error:encode failed")
    detect_json=build_detect_json(actual_model,results,filenames,batch,summary=True)

    return { 
        "backend": actual_model,
        "detect_json": detect_json,
        "llm_output": llm.output(buf.tobytes(),json.dumps(detect_json,ensure_ascii=False))
        }
