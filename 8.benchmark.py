from ultralytics import YOLO
import glob

pt_model,onnx_model,sor_model=YOLO("models/best.pt"),YOLO("models/best.onnx"),YOLO("models/best-batch1.engine")

val_data=r"dataset\images\val"
data=glob.glob(f"{val_data}\*.jpg")
test_data=data[0:30]
pt_outputs_CPU,pt_outputs_GPU,onnx_outputs_CPU,onnx_outputs_GPU,sor_outputs_GPU=[],[],[],[],[]
for i in test_data:
    pt_outputs_CPU.append(pt_model.predict(
    #    source=test_data,
        source=i,
        iou=0.65,
        conf=0.35,
        save=False,
        imgsz=640,
        device='cpu',
        batch=1
    )[0])
    pt_outputs_GPU.append(pt_model.predict(
    #    source=test_data,
        source=i,
        iou=0.65,
        conf=0.35,
        save=False,
        imgsz=640,
        device=0,
        batch=1
    )[0])
    onnx_outputs_CPU.append(onnx_model.predict(
    #    source=test_data,
        source=i,
        iou=0.65,
        conf=0.35,
        save=False,
        imgsz=640,
        device='cpu',
        batch=1
    )[0])
    onnx_outputs_GPU.append(onnx_model.predict(
    #    source=test_data,
        source=i,
        iou=0.65,
        conf=0.35,
        save=False,
        imgsz=640,
        device=0,
        batch=1
    )[0])
    sor_outputs_GPU.append(sor_model.predict(
    #    source=test_data,
        source=i,
        iou=0.65,
        conf=0.35,
        save=False,
        imgsz=640,
        device=0,
        batch=1
    )[0])


pt_infer_times_cpu,onnx_infer_times_cpu=[],[]
pt_post_times_cpu,onnx_post_times_cpu=[],[]
pt_infer_times_gpu,onnx_infer_times_gpu,sor_infer_times_gpu=[],[],[]
pt_post_times_gpu,onnx_post_times_gpu,sor_post_times_gpu=[],[],[]
if len(pt_outputs_GPU)==len(onnx_outputs_GPU) and len(onnx_outputs_GPU)==len(sor_outputs_GPU):
    print("推理结果等齐")
else:
    print("推理结果不等齐")
for i in range(len(test_data)):
#cpu 
    pt_infer_times_cpu.append(pt_outputs_CPU[i].speed["inference"])
    pt_post_times_cpu.append(pt_outputs_CPU[i].speed["postprocess"])
    onnx_infer_times_cpu.append(onnx_outputs_CPU[i].speed["inference"])
    onnx_post_times_cpu.append(onnx_outputs_CPU[i].speed["postprocess"])

#gpu
    pt_infer_times_gpu.append(pt_outputs_GPU[i].speed["inference"])
    pt_post_times_gpu.append(pt_outputs_GPU[i].speed["postprocess"])
    onnx_infer_times_gpu.append(onnx_outputs_GPU[i].speed["inference"])
    onnx_post_times_gpu.append(onnx_outputs_GPU[i].speed["postprocess"])
    sor_infer_times_gpu.append(sor_outputs_GPU[i].speed["inference"])
    sor_post_times_gpu.append(sor_outputs_GPU[i].speed["postprocess"])

pt_infer_avg_cpu=sum(pt_infer_times_cpu)/len(test_data)
pt_avg_cpu=sum(i+j for i,j in zip(pt_infer_times_cpu,pt_post_times_cpu))/len(test_data)
onnx_infer_avg_cpu=sum(onnx_infer_times_cpu)/len(test_data)
onnx_avg_cpu=sum(i+j for i,j in zip(onnx_infer_times_cpu,onnx_post_times_cpu))/len(test_data)

pt_infer_avg_gpu=sum(pt_infer_times_gpu)/len(test_data)
pt_avg_gpu=sum(i+j for i,j in zip(pt_infer_times_gpu,pt_post_times_gpu))/len(test_data)
onnx_infer_avg_gpu=sum(onnx_infer_times_gpu)/len(test_data)
onnx_avg_gpu=sum(i+j for i,j in zip(onnx_infer_times_gpu,onnx_post_times_gpu))/len(test_data)
sor_infer_avg_gpu=sum(sor_infer_times_gpu)/len(test_data)
sor_avg_gpu=sum(i+j for i,j in zip(sor_infer_times_gpu,sor_post_times_gpu))/len(test_data)
print("-"*100)
print("CPU环境")
print("-"*100)
print("model type"," "*3,"infer_mean"," "*3,"infer_max"," "*3,"infer+post_mean"," "*3,"infer+post_max")
print(f"{" "*4}pt{" "*9}{pt_infer_avg_cpu:.2f}{" "*9}{max(pt_infer_times_cpu):.2f}{" "*12}{pt_avg_cpu:.2f}{" "*15}{max(i+j for i,j in zip(pt_infer_times_cpu,pt_post_times_cpu)):.2f}")
print(f"{" "*4}onnx{" "*9}{onnx_infer_avg_cpu:.2f}{" "*9}{max(onnx_infer_times_cpu):.2f}{" "*12}{onnx_avg_cpu:.2f}{" "*15}{max(i+j for i,j in zip(onnx_infer_times_cpu,onnx_post_times_cpu)):.2f}")
print("-"*100)
print("GPU环境")
print("-"*100)
print("model type"," "*3,"infer_mean"," "*3,"infer_max"," "*3,"infer+post_mean"," "*3,"infer+post_max")
print(f"{" "*4}pt{" "*9}{pt_infer_avg_gpu:.2f}{" "*9}{max(pt_infer_times_gpu):.2f}{" "*12}{pt_avg_gpu:.2f}{" "*15}{max(i+j for i,j in zip(pt_infer_times_gpu,pt_post_times_gpu)):.2f}")
print(f"{" "*4}onnx{" "*9}{onnx_infer_avg_gpu:.2f}{" "*9}{max(onnx_infer_times_gpu):.2f}{" "*12}{onnx_avg_gpu:.2f}{" "*15}{max(i+j for i,j in zip(onnx_infer_times_gpu,onnx_post_times_gpu)):.2f}")
print(f"{" "*4}sor{" "*9}{sor_infer_avg_gpu:.2f}{" "*9}{max(sor_infer_times_gpu):.2f}{" "*12}{sor_avg_gpu:.2f}{" "*15}{max(i+j for i,j in zip(sor_infer_times_gpu,sor_post_times_gpu)):.2f}")
