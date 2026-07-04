#检验目标：
#1.train和label数量对其
#2.可视化展示框是否对齐
from pathlib import Path
import glob
import cv2

labels=r'dataset\labels'
trainvals=r'dataset\VOCtrainval_06-Nov-2007\VOCdevkit\VOC2007\JPEGImages'

label=glob.glob(f"{labels}/*.txt")
trainval=glob.glob(f"{trainvals}/*.jpg")

t_empty=[]
if len(label) == len(trainval):
    print("数据与标签数量等齐")
else:
    print(f"txt:{len(label)},jpg:{len(trainval)}\n数据缺少")

s=0
for t,j in zip(label,trainval):
    t_name=Path(t).stem
    j_name=Path(j).stem
    if t_name != j_name:
        print(f"文件名不匹配,{t_name},{j_name}")
    else:
        with open(t,"r") as ts:
            op=ts.readlines()
            if not op:
                t_empty.append(t_name)
                continue
            if s>=10:
                continue
            img=cv2.imread(j)
            for ip in op:
                ip=ip.split()
                if img is None:
                    print(f"{j_name}存在问题")
                    break
                img_h,img_w=img.shape[:2]
                name,x,y,w,h=ip[0],float(ip[1]),float(ip[2]),float(ip[3]),float(ip[4])
                x=x*img_w
                y=y*img_h
                w=w*img_w
                h=h*img_h

                cv2.rectangle(img,(int(x-w/2),int(y-h/2)),(int(x+w/2),int(y+h/2)),(0,255,0),2)
            cv2.imshow("img",img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            s+=1
            ts.close()

if len(t_empty) != 0:
    print(f"txt空白文件有{t_empty}\n合计:{len(t_empty)}")




