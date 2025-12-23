# Server 模块：服务层封装

将 InferMultiX 模型实例池封装为标准化 HTTP API，提供统一的服务创建、配置管理、中间件处理和监控能力。

## 核心组件

| 组件 | 职责 | 关键接口 |
|------|------|----------|
| **ModelService** | 模型生命周期管理、请求调度到 `ModelInstancePool` | `predict()`, `batch_predict()`, `stream_predict()` |
| **ServiceApp** | FastAPI 应用封装、路由挂载、中间件注册 | `create_app()`, `add_middleware()`, `mount_routes()` |
| **ServiceConfig** | 分层配置（资源、缓存、监控、限流） | `ResourceConfig`, `CacheConfig`, `MonitorConfig` |
| **Middleware** | 请求拦截（错误处理、CORS、限流、缓存） | `error_handler`, `rate_limiter`, `cache_middleware` |

## 核心能力

- **标准化 API**：自动挂载 `/health`、`/metadata`、`/docs`，统一响应格式（`BaseResponse`）
- **多实例调度**：`ModelService` 内部创建 `ModelInstancePool`，按配置分配 GPU 与副本
- **中间件生态**：CORS、限流、缓存、错误处理，可插拔式配置
- **可观测性**：Prometheus 指标（请求量、延迟、批大小）+ 结构化日志

## 快速开始

**最小化示例**（自动创建服务）
```python
from infermultix.server import create_model_service
from your_model import YOLOModel

service = create_model_service(
    model_class=YOLOModel,
    model_config={"model_path": "weights/yolov8n.pt"},
    devices=["cuda:0", "cuda:1"],
    num_replicas=2,
)
app = service.app  # FastAPI 实例，可直接用 uvicorn 启动
```

**完整配置示例**
```python
from infermultix.server import ModelService, ServiceConfig
from infermultix.server.config.settings import ResourceConfig, MonitorConfig

service_config = ServiceConfig(
    resource=ResourceConfig(
        devices=["cuda:0", "cuda:1"],
        num_replicas=2,
        batch_size=8,
    ),
    monitor=MonitorConfig(enable=True, port=9000),
    cache=CacheConfig(enable=True, ttl=300),
    rate_limit=RateLimitConfig(enable=True, max_requests=100),
)

service = ModelService(
    model_class=YOLOModel,
    model_config={"model_path": "weights/yolov8n.pt"},
    service_config=service_config,
)
```

## 配置项说明

| 配置类 | 关键参数 | 说明 |
|--------|----------|------|
| `ResourceConfig` | `devices`, `num_replicas`, `batch_size` | 控制 GPU 分配与副本数 |
| `MonitorConfig` | `enable`, `port` | Prometheus 指标端口 |
| `CacheConfig` | `enable`, `ttl`, `max_size` | 响应缓存策略 |
| `RateLimitConfig` | `enable`, `max_requests`, `window_seconds` | 限流窗口与阈值 |

## 中间件执行顺序

```
请求 → CORS → 限流 → 缓存 → 错误处理 → 业务逻辑 → 响应
```

## 监控指标

访问 `:9000/metrics` 查看：
- `model_request_total`：总请求数（按状态码分组）
- `model_request_latency_seconds`：请求延迟分布（P50/P95/P99）
- `model_batch_size`：批处理大小统计
- `model_instance_count`：当前活跃实例数

---

本模块与 `deployment` 模块协同工作：`ModelService` 创建 `ModelInstancePool`，后者负责多实例调度与负载均衡。详见 [deployment/README.md](../deployment/README.md)。
