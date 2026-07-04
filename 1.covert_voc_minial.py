import os
import glob
from pathlib import Path
xml_path=r"dataset\VOCtrainval_06-Nov-2007\VOCdevkit\VOC2007\Annotations"

xmls=glob.glob(f"{xml_path}/*.xml")

if not Path('./dataset/txt').exists():
    os.mkdir('./dataset/txt')

class_id={
    "aeroplane":0,
    "bicycle":1,
    "bird":2,
    "boat":3,
    "bottle":4,
    "bus":5,
    "car":6,
    "cat":7,
    "chair":8,
    "cow":9,
    "diningtable":10,
    "dog":11,
    "horse":12,
    "motorbike":13,
    "person":14,
    "pottedplant":15,
    "sheep":16,
    "sofa":17,
    "train":18,
    "tvmonitor":19,
    "head":-1,
    "hand":-1,
    "foot":-1
}

def conf(w,h,xi,yi,xm,ym):
    x_cent=(xi+xm)/2/w
    y_cent=(yi+ym)/2/h
    width=(xm-xi)/w
    height=(ym-yi)/h
    return x_cent,y_cent,width,height
for xml in xmls:
    with open(xml,"r") as fils:
        lines=[]
        txt=[]
        part=False
        name=None
        fils_name=None

        for fil in fils.readlines():
            if '<part>' in fil:
                part=True
                continue
            if '<part/>' in fil:
                part=False
                continue
            if '<width>' in fil :
                width=fil[fil.index('>')+1:fil.index('<',fil.index('<')+1)]
                continue
            if '<height>' in fil :
                height=fil[fil.index('>')+1:fil.index('<',fil.index('<')+1)]
                continue
            if '<filename>' in fil :
                fils_name=fil[fil.index('>')+1:fil.index('<',fil.index('<')+1)]
                continue
            if '<name>' in fil :
                op=fil[fil.index('>')+1:fil.index('<',fil.index('<')+1)]
                if op not in class_id:
                    continue
                if class_id[op]==-1:
                    continue
                name=op
                txt=[]
                continue
            if part:
                continue
            if '<xmin>' in fil or '<ymin>' in fil or '<xmax>' in fil or '<ymax>' in fil:
                if name==None:
                    continue
                op=fil[fil.index('>')+1:fil.index('<',fil.index('<')+1)]
                txt.append(op)
            if len(txt) == 4 and name is not None:
                name_id=class_id[name]
                xc,yc,d_m,h_m=conf(int(width),int(height),int(txt[0]),int(txt[1]),int(txt[2]),int(txt[3]))
                line=f"{name_id} {xc:.4f} {yc:.4f} {d_m:.4f} {h_m:.4f}\n"
                lines.append(line)
                txt.clear()
                name=None

        if fils_name is not None:
            stem=fils_name.replace(".jpg","")
            with open(f"./dataset/labels/{stem}.txt","w") as f:
                f.writelines(lines)
