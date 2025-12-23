# InferMultiX Framework Essentials

这一节聚焦“框架由哪些模块组成、各自做什么、如何组合使用”。整体思路：**构建服务 → 部署多实例 → 观测稳定性**。

## 1. 模块蓝图

```
infermultix/
├─ deployment/      # 实例池、调度、worker
├─ server/          # FastAPI 服务、配置、中间件
├─ schemas/         # 请求/响应/结果模型 & 错误码
├─ utils/           # 日志、工具
└─ examples/        # detection / api_server 等示例
```

| 模块 | 关键文件 | 职责 |
|------|----------|------|
| `deployment/` | `pool.py`, `worker.py`, `scheduler.py` | 多 GPU/多副本实例池、批处理、流式推理 |
| `server/` | `service/app.py`, `service/model.py`, `config/` | FastAPI 封装、生命周期管理、监控、中间件 |
| `schemas/` | `request.py`, `response.py`, `results.py`, `enums.py` | Pydantic 模型、错误码、类型校验 |
| `utils/` | `logger.py` 等 | 结构化日志、辅助工具 |

## 2. 核心能力

### 2.1 多实例部署

- **实例池 (`ModelInstancePool`)**：按设备/副本数初始化模型实例；提供 `get_available_instance`、`parallel_predict`、`stream_predict`。
- **调度 (`TaskScheduler`, worker)**：异步任务 + 批处理队列 + 流式回传，确保 GPU 负载均衡。
- **扩展方式**：自定义模型只需继承 `BaseModel`，实现 `_initialize` / `_predict` / `predict_batch`（可选）。

### 2.2 服务编排

- **`ServiceApp`**：FastAPI 封装，挂载全局路由 (`/`, `/health`, `/metadata`)、CORS、限流、缓存。
- **`ModelService`**：创建实例池、接管 FastAPI 应用生命周期、暴露 REST/WebSocket、记录指标。
- **配置 (Pydantic)**：`ModelConfig`, `ServiceConfig`, `ResourceConfig` 描述模型元数据、设备、副本、批次、监控等。

### 2.3 数据契约

- **请求/响应**：`schemas.request` + `schemas.response.Response` 提供统一字段（状态、错误码、数据）。
- **结果结构 (`schemas.results`)**：如 `DetectionResult`，供 API、示例和日志统一使用。
- **错误枚举**：`schemas.enums.ErrorCode`，配合中间件返回一致错误语义。

## 3. 常用代码片段

**模型定义**
```python
from infermultix.server.model.base import BaseModel

class MyModel(BaseModel):
    async def _initialize(self):
        self.model = load_model(self.model_config.model_path)

    async def _predict(self, data: bytes):
        return await self.model.predict(data)
```

**服务启动**
```python
service = ModelService(
    model_class=MyModel,
    model_config=ModelConfig(name="demo", version="1.0.0"),
    service_config=ServiceConfig(
        resource=ResourceConfig(
            devices=["cuda:0", "cuda:1"],
            num_replicas=2,
            batch_size=8,
        )
    ),
)
app = service.app  # FastAPI 实例，可挂载到 ServiceApp 或其他框架
```

**并行推理**
```python
pool = ModelInstancePool(
    model_cls=MyModel,
    model_kwargs={"model_path": "weights/model.pt"},
    devices=["cuda:0", "cuda:1"],
    num_instances=2,
)
await pool.initialize()
results = await pool.parallel_predict(image_bytes, batch_size=4)
await pool.cleanup()
```

## 4. 性能 & 稳定性 Tips

| 场景 | 建议 |
|------|------|
| **提升吞吐** | 增大 `batch_size`、实现 `predict_batch`、启用 TensorRT/AMP |
| **低延迟** | 减少批量、增加 `num_instances`、优先 Replica 策略 |
| **显存紧张** | 控制副本数、使用 FP16/INT8、定期释放缓存 |
| **监控** | 设置 `ServiceConfig.monitor.enable=True`，关注 Prometheus 指标 |
| **故障恢复** | 使用 `RequestFormatAdapterMiddleware` + 错误中间件，确保统一响应；配合容器编排自动重启 |

## 5. 快速定位更多示例

- 端到端 YOLO 多实例：`examples/detection`
- HTTP API + 中间件：`examples/api_server`
- 架构 & 策略：`docs/architecture/system-architecture.md`、`docs/deployment/deployment-strategies.md`

---

通过上述模块理解，可以直接在 README 指向的代码中扩展自己的模型、配置多 GPU/多副本部署，并以统一的 Schema 与监控手段对外提供推理服务。更多细节请结合示例与 docs 中的分步教程。*** End Patch !*** End Patch
