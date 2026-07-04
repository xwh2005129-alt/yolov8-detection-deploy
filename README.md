# YOLO-mini

基于 YOLOv8n 在 VOC2007 上微调，打通 **数据转换 → 训练 → 推理 → ONNX/TensorRT 部署 → FastAPI 服务 → GLM-4V 链式视觉理解 → Bad case 分析** 的完整链路。

## 效果一览

| 指标 | 数值 |
|------|------|
| mAP50 | 0.727 |
| mAP50-95 | 0.504 |
| Precision / Recall | 0.743 / 0.667 |
| ONNX 相比 PyTorch 推理提速（CPU 单张） | 约 71% |
| TensorRT 相比 PyTorch 推理提速（GPU 单张） | 约 71% ~ 87% |

> 训练配置、导出验证、测速、Bad case 统计见 [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)

## 技术链路

```
VOC→YOLO 转换 → 校验 → 划分 → 训练 → 推理 → ONNX/TensorRT 导出 → 测速
    → FastAPI 多接口 → GLM-4V 自然语言描述 → Bad case 分析
```

## 功能接口（FastAPI）

| 接口 | 说明 |
|------|------|
| `GET /health` | 健康检查 |
| `POST /detect` | 单张图片检测，返回 JSON |
| `POST /detect/batch` | 批量图片检测，返回 JSON |
| `POST /detect/images` | 单张图片检测，返回可视化 JPEG |
| `POST /detect/images/batch` | 批量图片检测，返回可视化 ZIP |
| `POST /detect/llm` | 单张图片检测 + GLM-4V 自然语言描述 |

模型路由会根据 **图片数量** 与 **运行环境（GPU/CPU）** 自动选择 TensorRT 或 ONNX 后端。

## 环境准备

```bash
pip install -r requirements.txt
```

- **GPU 推理 / TensorRT**：需 NVIDIA 驱动 + CUDA；TensorRT 通常单独安装（见 `requirements.txt` 注释）
- **GLM-4V**：需智谱 API Key，通过环境变量注入，勿写入代码

```bash
# Windows PowerShell
$env:ZHIPUAI_API_KEY="your_key"

# Linux / macOS
export ZHIPUAI_API_KEY="your_key"
```

## 数据与权重

仓库 **不包含** 完整 VOC 数据集与训练权重（见 `.gitignore`）。使用前请自行准备：

1. **VOC2007 trainval** 解压到 `dataset/VOCtrainval_06-Nov-2007/...`
2. 按顺序运行数据处理脚本（见下表），或自行准备 `dataset/images/`、`dataset/labels/` 及 `configs/data.yaml`
3. 运行 `4.train.py` 生成 `models/best.pt`，再执行导出脚本生成 `.onnx` / `.engine`

## 脚本流水线（按顺序）

| 脚本 | 作用 |
|------|------|
| `1.covert_voc_minial.py` | VOC XML → YOLO txt |
| `2.vetify_txt.py` | 标签校验与可视化 |
| `3.divide_dataset.py` | 划分 train / val / test |
| `4.train.py` | YOLOv8n 微调（配置：`configs/data.yaml`） |
| `5.predict.py` | 验证集推理 |
| `6.export_ONNX.py` | 导出 ONNX 并对比 pt |
| `7.export_TensorRT.py` | 导出 TensorRT engine 并对比 pt |
| `8.benchmark.py` | PyTorch / ONNX / TensorRT 测速 |
| `9_API.py` | FastAPI 服务 |
| `10.bad-case.py` | Bad case（FN/FP/错类）统计 |
| `llm.py` | GLM-4V 视觉理解（供 `9_API.py` 调用） |

## Quickstart（API 服务）

确保 `models/` 下已有 `best.onnx` 及对应 batch 的 `.engine` 文件后：

```bash
uvicorn 9_API:app --host 0.0.0.0 --port 8000 --reload
```

浏览器打开：<http://127.0.0.1:8000/docs>  
批量上传接口建议用 Apifox 测试（Swagger 对多文件支持有限，见实验日志）。

## 项目结构

```
YOLO-mini/
├── 1.covert_voc_minial.py    # 数据：VOC → YOLO
├── 2.vetify_txt.py           # 数据：校验
├── 3.divide_dataset.py       # 数据：划分
├── 4.train.py                # 训练
├── 5.predict.py              # 推理
├── 6.export_ONNX.py          # ONNX 导出
├── 7.export_TensorRT.py      # TensorRT 导出
├── 8.benchmark.py            # 推理测速
├── 9_API.py                  # FastAPI 服务
├── 10.bad-case.py            # Bad case 分析
├── llm.py                    # GLM-4V 模块
├── configs/
│   └── data.yaml             # 数据集配置
├── models/                   # 权重（.pt / .onnx / .engine，需训练或自行放置）
├── dataset/                  # 数据（默认不提交仓库）
├── docs/
│   └── EXPERIMENT_LOG.md     # 实验记录与踩坑
├── requirements.txt
├── .gitignore
└── README.md
```

## 说明

- 本项目为 **链式多模态调用**（YOLO 检测 JSON → GLM-4V 生成描述），**并非** 端到端联合训练的多模态大模型。
