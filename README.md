# InferMultiX · Single-Code Multi-Instance Inference

InferMultiX 帮你用**同一份推理代码**实现多 GPU、多副本的多实例部署。框架基于 FastAPI + asyncio，内置实例池调度、批处理、监控与统一数据契约，让模型从实验到线上只需轻量配置。

## Highlights

- **One-Code Multi-Replica**：`ModelInstancePool` 自动把模型扩展到多 GPU、多副本，内置负载均衡与批处理。
- **统一服务层**：`ServiceApp`/`ModelService` 提供 HTTP/WebSocket 端点、限流、缓存、监控和健康检查。
- **异步高吞吐**：全链路 asyncio + worker 池，支持直接、批量、并行、流式推理模式。
- **标准化 Schema**：请求/响应、错误码、结果结构全面 Pydantic 化，易于接入。
- **开发者友好**：示例完备，可直接复用现有模型；`pip install infermultix` 即可启动。

## Installation

```bash
pip install infermultix            # PyPI 版本
# or
git clone https://github.com/Jasmine66Bloom/InferMultiX.git
cd InferMultiX
pip install -e ".[dev]"
```

> 依赖：Python ≥3.8，PyTorch ≥1.12，FastAPI ≥0.95，aiohttp ≥3.8。

## Quick Start

```python
from infermultix.deployment.pool import ModelInstancePool
from infermultix.server.config.settings import ModelConfig, ResourceConfig, ServiceConfig
from infermultix.server.service.model import ModelService

pool = ModelInstancePool(
    model_cls=MyModel,
    model_kwargs={"model_path": "weights/model.pt"},
    devices=["cuda:0", "cuda:1"],
    num_instances=2,                # 每卡 2 副本
)
await pool.initialize()
results = await pool.parallel_predict(image_bytes, batch_size=4)

service = ModelService(
    model_class=MyModel,
    model_config=ModelConfig(name="demo", version="1.0.0"),
    service_config=ServiceConfig(
        resource=ResourceConfig(devices=["cuda:0", "cuda:1"], num_replicas=2)
    ),
)
```

## 性能验证

基于 YOLOv8 的多实例推理测试（2×GPU，每卡 2 副本）：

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

> **测试结论**：在 2×GPU / 每卡 2 副本配置下，InferMultiX 并行推理方案相较单 GPU 直接推理实现 **3.11× 加速**，吞吐量提升至 122 img/s；单实例模式也能在无需编写多套代码的前提下获得 1.67× 提升。。

完整示例见 [`examples/detection`](examples/detection) 和 [`examples/api_server`](examples/api_server)。
其他实验结果


## Key Capabilities

| 模块 | 说明 |
|------|------|
| `infermultix/deployment` | 实例池、任务调度、worker 管理、并行/流式推理 |
| `infermultix/server` | FastAPI 封装、配置管理、中间件、监控 |
| `infermultix/schemas` | 请求/响应、结果、错误码、类型定义 |
| `examples/` | detection、api_server、classification、segmentation 等最佳实践 |

目录结构：

```
infermultix/
├─ infermultix/            # 核心库
│  ├─ deployment/          # 多实例调度
│  ├─ server/              # 服务层
│  ├─ schemas/             # 数据模型
│  └─ utils/               # 工具
├─ examples/               # 示例（detection、api_server 等）
├─ docs/                   # 架构/部署/API 文档
├─ tests/                  # 计划中的测试
└─ setup.py
```

## Documentation & Resources

- 架构说明：[docs/architecture](docs/architecture)
- 部署方案：[docs/deployment](docs/deployment)
- 深度教程（多实例推理）：[docs/blog_how_to_build_ai_service_framework.md](docs/blog_how_to_build_ai_service_framework.md)

## Contributing

1. Fork & clone 仓库
2. 创建分支：`git checkout -b feature/awesome`
3. 安装依赖：`pip install -e ".[dev]"`
4. 通过 `pytest` / `ruff`（可选）或其他检查
5. 提交 PR

## License & Support

- 许可证：MIT（见 [LICENSE](LICENSE)）
- Issues / Discussions / 邮件列表：详见仓库主页链接
