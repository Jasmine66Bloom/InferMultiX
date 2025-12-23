# InferMultiX 示例

本目录包含了 InferMultiX 框架的各种示例，展示了如何使用 InferMultiX 部署和优化不同类型的模型。每个示例都包含详细的说明文档和完整的示例代码。

## 示例列表

### 1. 目标检测 (detection/)

使用 YOLOv8 模型进行目标检测的示例，重点演示：
- InferMultiX `ModelInstancePool` 如何在多 GPU/多副本下调度一套推理代码
- 自动批处理优化与流式推理
- TensorRT 等推理加速技巧
- 性能评测与可视化输出

[查看详情](detection/README.md)

### 2. API 服务器 (api_server/)

基于 FastAPI 的 HTTP 服务示例，展示了：
- `ServiceApp` + `ModelService` 组合构建标准化推理 API
- 异步处理与中间件（限流、缓存、监控）
- Prometheus 指标和健康检查
- 自定义路由和鉴权

[查看详情](api_server/README.md)

### 3. 图像分类 (classification/)

使用 ResNet/ViT 模型进行图像分类的示例，展示了：
- 多模型共存时的配置与热切换
- InferMultiX 统一请求/响应 schema
- 数据预处理与批量推理
- 结果后处理及评估指标

[查看详情](classification/README.md)

### 4. 实例分割 (segmentation/)

使用 Mask R-CNN 模型进行实例分割的示例，展示了：
- 复杂输出（mask）在 InferMultiX 中的序列化方案
- 可视化渲染管线
- 大分辨率图片的批量推理
- 端到端性能调优

[查看详情](segmentation/README.md)

## InferMultiX 能力映射

| 示例 | 关键 InferMultiX 组件 | 说明 |
|------|----------------------|------|
| detection | `ModelInstancePool` / `Deployment` | 一套 YOLO 推理代码即刻扩展到多 GPU、多副本，自动负载均衡与批处理 |
| api_server | `ServiceApp` / `ModelService` | 暴露统一 HTTP API、内置中间件、监控、元数据路由 |
| classification | `schemas` / `ResourceConfig` | 使用统一请求/响应模型与资源配置，方便多模型实验 |
| segmentation | `results` schema / streaming | 处理大体积 mask 结果，演示流式回传场景 |

> 快速对比：在 detection 示例中，2×GPU ×2 副本配置的并行推理相对单 GPU 直接推理获得 **3.11× 吞吐提升**，详见 `detection/results/performance_results_*.md`。

## 快速开始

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

### 2. 运行示例

```bash
# 1. 目标检测示例
cd detection
python infer.py \
  --model weights/yolov8n.pt \
  --input images/ \
  --devices cuda:0 cuda:1 \
  --num-replicas 2 \
  --batch-size 4

# 2. API 服务器示例
cd api_server
python server.py

# 3. 图像分类示例
cd classification
python classify.py --model resnet50 --input images/

# 4. 实例分割示例
cd segmentation
python segment.py --model mask_rcnn --input images/
```

## 性能优化

### 1. GPU 优化

- **选择合适的批大小**
  ```python
  model_config = {
      'batch_size': 32,  # 根据显存大小调整
      'fp16': True,     # 使用半精度
      'fuse': True      # 融合模型层
  }
  ```

- **使用 TensorRT**
  ```python
  # 导出模型
  model.export(format='engine', device='cuda:0')

  # 使用 TensorRT
  model = YOLOModel(
      model_path='model.engine',
      backend='tensorrt'
  )
  ```

- **多 GPU 并行**
  ```python
  from infermultix.deployment.pool import ModelInstancePool

  pool = ModelInstancePool(
      model_cls=YOLOModel,
      model_kwargs={"model_path": "weights/yolov8n.pt"},
      devices=["cuda:0", "cuda:1"],
      num_instances=2,
      max_instances_per_device=2,
  )
  await pool.initialize()
  results = await pool.parallel_predict(image_bytes, batch_size=4)
  ```

### 2. CPU 优化

- **量化优化**
  ```python
  # INT8 量化
  model.export(format='onnx', dynamic=True)
  model = onnx.load('model.onnx')
  model_int8 = quantize(model)
  ```

- **线程优化**
  ```python
  # 设置线程数
  torch.set_num_threads(8)
  ```

- **内存优化**
  ```python
  # 使用内存池
  torch.backends.cudnn.benchmark = True
  ```

### 3. 推理优化

- **动态批处理**
  ```python
  model_config = {
      'dynamic_batching': True,
      'max_batch_size': 64,
      'batch_timeout_ms': 10
  }
  ```

- **预取优化**
  ```python
  loader_config = {
      'num_workers': 4,
      'prefetch_factor': 2,
      'pin_memory': True
  }
  ```

- **缓存优化**
  ```python
  # 模型缓存
  @lru_cache(maxsize=100)
  def preprocess_image(image_path):
      return load_and_preprocess(image_path)
  ```

## 监控指标

### 1. 性能指标
- 推理延迟
- GPU 利用率
- 内存使用率
- 批处理吞吐量
- CPU 负载

### 2. 准确率指标
- 平均精度(mAP)
- 召回率
- 误检率
- 漏检率

## 最佳实践

### 1. 模型选择

根据实际需求选择合适的模型：

| 模型类型 | 适用场景 | 性能特点 |
|---------|---------|----------|
| 轻量级   | 边缘设备 | 低延迟，低资源占用 |
| 中等规模 | 普通服务器 | 均衡的性能和精度 |
| 大规模   | 高性能服务器 | 高精度，需要强大硬件 |

### 2. 部署策略

- **开发环境**
  ```bash
  # 使用调试模式
  python server.py --debug --reload
  ```

- **测试环境**
  ```bash
  # 使用测试配置
  python server.py --config config/test.yaml
  ```

- **生产环境**
  ```bash
  # 使用生产配置
  gunicorn server:app -c config/prod.py
  ```

### 3. 错误处理

```python
try:
    result = model.predict(image)
except ModelError as e:
    logger.error(f"Model error: {e}")
    return {"error": str(e)}, 500
except ValueError as e:
    logger.warning(f"Invalid input: {e}")
    return {"error": str(e)}, 400
```

## 常见问题

### 1. 安装问题

Q: CUDA 版本不匹配
```bash
# 检查 CUDA 版本
nvcc --version

# 安装匹配版本
pip install torch==1.12.0+cu116
```

Q: 依赖冲突
```bash
# 创建新环境
conda create -n InferMultiX python=3.8
conda activate InferMultiX

# 按顺序安装
pip install -r requirements.txt
```

### 2. 运行问题

Q: 显存不足
```python
# 减小批大小
model_config['batch_size'] = 16

# 使用梯度检查点
model.gradient_checkpointing = True
```

Q: 性能不佳
```python
# 使用性能分析
python -m torch.utils.bottleneck main.py

# 开启 JIT
torch.jit.script(model)
```

## 项目结构

```
examples/
├── README.md           # 本文档
├── requirements.txt    # 公共依赖
├── detection/         # 目标检测示例
├── api_server/       # API 服务器示例
├── classification/   # 图像分类示例
├── segmentation/    # 实例分割示例
└── utils/          # 公共工具
    ├── data.py    # 数据处理
    ├── model.py   # 模型工具
    └── vis.py     # 可视化工具
```

## 参考资料

- [InferMultiX 文档](https://modelscope.github.io/InferMultiX)
- [PyTorch 文档](https://pytorch.org/docs/)
- [CUDA 编程指南](https://docs.nvidia.com/cuda/)
- [TensorRT 文档](https://developer.nvidia.com/tensorrt)

## 许可证

本项目采用 MIT 许可证，详见 [LICENSE](../LICENSE) 文件。

## 技术支持

- 问题反馈：[GitHub Issues](https://github.com/modelscope/InferMultiX/issues)
- 技术讨论：[Discussions](https://github.com/modelscope/InferMultiX/discussions)
- 邮件列表：[Google Groups](https://groups.google.com/g/InferMultiX)
