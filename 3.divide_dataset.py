#1.train:5011
#train:3500
#test:756
#val:755
#2.label:
#train
#test
#val

import os
import glob
from pathlib import Path
import shutil
import random

labels=r'dataset\labels'
imgs=r'dataset\VOCtrainval_06-Nov-2007\VOCdevkit\VOC2007\JPEGImages'

labels=glob.glob(f'{labels}/*.txt')
imgs=glob.glob(f'{imgs}/*.jpg')

labels=sorted(labels,key=lambda p:int(Path(p).stem))
imgs=sorted(imgs,key=lambda p:int(Path(p).stem))

Train='dataset/images'
label='dataset/labels'
Train_train=f'{Train}/train'
Train_test=f'{Train}/test'
Train_val=f'{Train}/val'
label_train=f'{label}/train'
label_test=f'{label}/test'
label_val=f'{label}/val'

if not Path(Train).exists():
    os.mkdir(Train)
    os.mkdir(Train_train)
    os.mkdir(Train_test)
    os.mkdir(Train_val)
if not Path(label).exists():
    os.mkdir(label)
    os.mkdir(label_train)
    os.mkdir(label_test)
    os.mkdir(label_val)

pair_data=[[j,t] for t,j in zip(labels,imgs) if Path(t).stem==Path(j).stem]
print(f"有效数据对{len(pair_data)}")

random.seed(114514)
random.shuffle(pair_data)

for it,data in enumerate(pair_data):
    if it<3500:
        shutil.copy(data[0],Train_train)
        shutil.copy(data[1],label_train)
        continue
    if it<3500+756:
        shutil.copy(data[0],Train_test)
        shutil.copy(data[1],label_test)
        continue
    else:
        shutil.copy(data[0],Train_val)
        shutil.copy(data[1],label_val)

