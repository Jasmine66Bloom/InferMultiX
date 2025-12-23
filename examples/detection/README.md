# YOLOv8 目标检测示例

本示例展示了如何使用 InferMultiX 框架进行 YOLOv8 目标检测任务。InferMultiX 的核心能力是**只需要一套推理代码，就能调度多 GPU、多副本实例**，实现高吞吐量的图片推理。

### 方案概览

1. `infer.py` 通过 `ModelInstancePool` 初始化多个 `YOLOModel` 实例，自动映射到 `--devices` 指定的 GPU，并按照 `--num-replicas` 在每块卡上生成多个副本。
2. 任务调度：
   - 单实例模式：每张图片获取一个可用实例，完成后释放（`pool.get_available_instance()` / `instance.release()`）。
   - 并行模式：`pool.parallel_predict()` 将图片切成批次，按实例池实时调度。
   - 流式模式：`pool.stream_predict()` 将异步生成的图片流与实例池绑定，按完成顺序回传结果，保持顺序。
3. 调度过程中，InferMultiX 负责：
   - 负载均衡：`ModelInstancePool` 动态选择低负载设备与实例。
   - 批处理：支持 `--batch-size`，提升 GPU 利用率。
   - 结果收集：统一回传 `DetectionResult`，供可视化与统计使用。

示意代码（节选自 `infer.py`）：

```python
pool = ModelInstancePool(
    model_cls=YOLOModel,
    model_kwargs=config.__dict__,
    devices=args.devices,
    num_instances=args.num_replicas,
)
await pool.initialize()

results = await pool.parallel_predict(
    image_bytes,
    task_id=str(int(time.time() * 1000)),
)
await pool.cleanup()
```

## 使用示例

### 1. 环境准备

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
.\venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt

# 安装 GPU 依赖（可选）
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cu116
```

### 2. 下载模型

```bash
# 创建模型目录
mkdir -p weights

# 下载模型
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt -O weights/yolov8n.pt
```

### 3. 准备数据

```bash
# 创建图片目录
mkdir -p images

# 复制测试图片
cp path/to/your/images/*.jpg images/
```

### 4. 运行推理

#### 基本用法
```bash
# 单 GPU 推理
python infer.py \
    --model weights/yolov8n.pt \
    --input images/ \
    --output results/ \
    --devices cuda:0 \
    --save-viz

# 查看结果
ls -l results/
```

#### 多 GPU / 多实例并行
```bash
# 使用两个 GPU，每个 GPU 两个实例
python infer.py \
    --model weights/yolov8n.pt \
    --input images/ \
    --output results/ \
    --devices cuda:0 cuda:1 \
    --num-replicas 2 \
    --batch-size 4 \
    --save-viz
```

## 输出说明

### 1. 目录结构
```
results/
├── images/           # 可视化结果
│   ├── img1.jpg
│   └── img2.jpg
├── labels/           # 检测结果（YOLO格式）
│   ├── img1.txt
│   └── img2.txt
└── performance.txt   # 性能测试报告
```

### 2. 检测结果格式
每个 txt 文件包含多行，每行代表一个检测框：
```
<class_id> <x_center> <y_center> <width> <height> <confidence>
```

示例：
```
0 0.716797 0.395833 0.216406 0.147222 0.863281  # person
2 0.687500 0.379167 0.255208 0.175000 0.803385  # car
```

### 3. 性能报告示例
```
测试配置:
测试时间: 2024-02-05_14-30-00
总图片数: 1,000
GPU数量: 2
批处理大小: 4
CUDA版本: 11.6
PyTorch版本: 1.12.0

性能对比:
| 推理方案 | 总时间(s) | 每张耗时(ms) | FPS | 吞吐量(img/s) | 加速比 | 并行效率 |
|----------|-----------|--------------|-----|--------------|---------|-----------|
| 直接推理 | 25.50 | 25.50 | 39.2 | 39.2 | 1.00x | 100.0% |
| 单实例推理 (InferMultiX) | 15.30 | 15.30 | 65.4 | 65.4 | 1.67x | 83.5% |
| 并行推理 (InferMultiX) | 8.20 | 8.20 | 122.0 | 122.0 | 3.11x | 77.8% |
```

> **测试结论**：在 2×GPU / 每卡 2 副本配置下，InferMultiX 并行推理方案相较单 GPU 直接推理实现 **3.11× 加速**，吞吐量提升至 122 img/s；单实例模式也能在无需编写多套代码的前提下获得 1.67× 提升。性能报告会自动写入 `results/performance_results_*.md`，可直接用于评估不同实例/批大小组合。

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --model | YOLOv8 模型路径 | 必需参数 |
| --input | 输入图片目录 | 必需参数 |
| --output | 输出目录 | 必需参数 |
| --devices | 设备列表，例如：cuda:0 cuda:1 | ['cpu'] |
| --num-replicas | 每个设备的模型实例数量 | 1 |
| --batch-size | 批处理大小 | 1 |
| --save-viz | 是否保存可视化结果 | False |
| --conf-thres | 置信度阈值 | 0.25 |
| --iou-thres | NMS IOU阈值 | 0.45 |

## 性能优化

### 1. GPU 优化
- 使用多 GPU 并行推理
  ```bash
  --devices cuda:0 cuda:1
  ```
- 增加每个设备的实例数
  ```bash
  --num-replicas 2
  ```
- 调整批处理大小
  ```bash
  --batch-size 4
  ```

### 2. 检测优化
- 调整置信度阈值
  ```bash
  --conf-thres 0.4  # 提高阈值减少误检
  ```
- 调整 NMS 阈值
  ```bash
  --iou-thres 0.5  # 调整重叠框过滤
  ```

## 项目结构

```
detection/
├── README.md           # 本文档
├── requirements.txt    # 依赖列表
├── infer.py           # 推理脚本
├── yolo_model.py      # YOLOv8 模型封装
└── visualizer.py      # 可视化工具
```

## 参考资料

- [YOLOv8 官方文档](https://docs.ultralytics.com/)
- [InferMultiX 文档](https://modelscope.github.io/InferMultiX)

## 许可证

本项目采用 MIT 许可证，详见 [LICENSE](../../LICENSE) 文件。

## 技术支持

- 问题反馈：[GitHub Issues](https://github.com/modelscope/InferMultiX/issues)
- 技术讨论：[Discussions](https://github.com/modelscope/InferMultiX/discussions)
- 邮件列表：[Google Groups](https://groups.google.com/g/InferMultiX)
