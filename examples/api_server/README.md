# API Server 示例：标准化 HTTP 服务

演示如何用 InferMultiX `ServiceApp` + `ModelService` 将 YOLOv8 封装为生产级 HTTP API，并通过配置切换多 GPU、多副本部署。

## 核心能力

- **统一服务层**：`ServiceApp` 自动挂载 `/health`、`/metadata`、`/docs`，配合中间件（CORS、限流、缓存）
- **多推理模式**：同一模型代码支持直接、单实例、并行、流式四种调用方式，无需重写逻辑
- **多实例调度**：`ModelService` 内部创建 `ModelInstancePool`，按 `devices` 和 `num_replicas` 自动分配 GPU 与副本
- **观测与监控**：Prometheus 指标（请求量、延迟、批大小）+ 结构化日志，便于生产运维

## 快速开始

```bash
# 1. 安装
pip install infermultix[gpu]

# 2. 下载模型
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt -O weights/yolov8n.pt

# 3. 启动服务（开发模式）
python server.py --reload
# 或生产模式
uvicorn server:app --host 0.0.0.0 --port 8000

# 4. 测试 API
curl -X POST http://localhost:8000/detect \
  -F "file=@image.jpg"

# 5. 查看文档
open http://localhost:8000/docs
```

## 核心代码片段

**server.py**（简化版）
```python
from infermultix.server import create_model_service
from yolo_model import YOLOModel

service = create_model_service(
    model_class=YOLOModel,
    model_config={"model_path": "weights/yolov8n.pt"},
    devices=["cuda:0", "cuda:1"],
    num_replicas=2,
    enable_monitor=True,
)
app = service.app  # FastAPI 实例
```

**client.py**（调用示例）
```python
import requests

with open("image.jpg", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/detect",
        files={"file": f},
    )
print(resp.json())
```

## 多实例配置示例

通过 `ServiceConfig` 调整资源与副本策略：

```python
from infermultix.server.config.settings import ServiceConfig, ResourceConfig

service_config = ServiceConfig(
    resource=ResourceConfig(
        devices=["cuda:0", "cuda:1"],
        num_replicas=2,
        batch_size=8,
    ),
    monitor=MonitorConfig(enable=True, port=9000),
)
```

## 监控与调试

- **Prometheus 指标**：访问 `:9000/metrics` 查看 `model_request_total`、`model_request_latency_seconds`
- **健康检查**：`GET /health` 返回服务状态
- **元数据**：`GET /metadata` 查看模型名称、版本、设备、实例数
- **OpenAPI 文档**：`/docs` 提供交互式 API 调试界面

## 文件结构

```
api_server/
├── server.py          # 主服务入口
├── client.py          # 调用示例
├── yolo_model.py      # YOLOModel 实现（继承 BaseModel）
└── README.md          # 本文档
```

## 扩展到其他模型

只需替换 `YOLOModel` 为自定义模型类（继承 `BaseModel`），其余代码无需改动：

```python
from infermultix.server.model.base import BaseModel

class MyCustomModel(BaseModel):
    async def _initialize(self):
        self.model = load_your_model()
    
    async def _predict(self, data: bytes):
        return await self.model.infer(data)
```

---

本示例展示 InferMultiX 如何将"一套推理代码"快速封装为标准化 HTTP 服务，并通过配置实现多 GPU、多副本部署。更多架构细节见 [docs/architecture](../../docs/architecture)，部署策略见 [docs/deployment](../../docs/deployment)。
