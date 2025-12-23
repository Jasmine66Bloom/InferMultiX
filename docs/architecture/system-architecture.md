# InferMultiX 系统架构（一份代码，多实例服务）

本文聚焦 InferMultiX 的核心分层、请求流及观测手段，帮助你在 GitHub README 之外快速理解体系设计。

## 1. 逻辑分层

| 层级 | 核心组件 | 关键职责 |
|------|----------|----------|
| 接入层 | FastAPI、WebSocket、RequestFormatAdapter | 路由、验证、OpenAPI/WS、CORS、限流/缓存中间件 |
| 服务编排层 | `ServiceApp`、`ModelService`、配置 (Pydantic) | 生命周期管理、健康检查、监控启动、路由挂载、资源描述（设备/副本/批次） |
| 推理引擎层 | `ModelInstancePool`、`TaskScheduler`、`worker_loop` | 实例创建/复用、异步任务调度、批处理/流式输出、GPU 负载均衡 |
| 数据契约层 | `schemas.request/response/results` | 请求/响应标准化、错误码、类型校验、结果结构化 |

> 记住一句话：**FastAPI 收请求 → Service 管控生命周期 → Pool 做多实例调度 → Schemas 保证契约。**

### 1.1 请求/响应流（摘要）
```
Client  → FastAPI(Route/Middleware) → ModelService (preprocess)
        → ModelInstancePool (acquire instance / schedule batch)
        → ModelInstance(BaseModel 子类执行推理)
        → Pool 聚合结果 → ModelService 格式化 → 返回响应
```

## 2. 典型部署形态

InferMultiX “一套推理代码” 可以通过配置切换三种模式，常见实践如下。

| 策略 | 适用场景 | 配置重点 | 推理能力 |
|------|----------|----------|----------|
| 数据并行 (Data Parallel) | 高吞吐批处理、显存充足 | `devices=["cuda:0","cuda:1"]`, `batch_size=32` | 多 GPU 同步处理批次，pool 负责结果合并 |
| 模型副本 (Replica) | 高并发小请求、低延迟 | `num_instances=2`, `max_instances_per_device=2` | 同一 GPU 起多个实例，快速调度、均衡负载 |
| 混合模式 (Hybrid) | 线上离线并存、任务形态复杂 | 数据并行 + 副本配置同时开启 | Dispatcher 根据请求类型路由到不同实例池 |

示例配置（精简版）：
```yaml
deployment:
  devices: ["cuda:0", "cuda:1"]
  data_parallel:
    enabled: true
    batch_size: 32
  replica:
    enabled: true
    replicas_per_device: 2
service:
  monitor:
    enable: true
    port: 9000
```

## 3. 调度与批处理

1. **任务入口**：`ModelService._predict_*` 根据调用模式选择直接、并行或流式。
2. **实例分配**：`ModelInstancePool.get_available_instance()` 根据设备活跃任务数挑选最空闲实例。
3. **批处理策略**：
   - 支持 `batch_size` 参数，自动将输入拆分为多 batch (`parallel_predict`)。
   - 若模型实现 `predict_batch`，Pool 会直接调用；否则在批内逐条执行。
4. **流式模式**：`stream_predict` 使用 buffer + async tasks，保证结果按顺序回传并实时释放实例。

关键伪代码：
```python
instance = await pool.get_available_instance()
try:
    if hasattr(instance.model, "predict_batch"):
        results = await instance.model.predict_batch(batch)
    else:
        results = [await instance.model.predict(x) for x in batch]
finally:
    await pool.release_instance(instance, process_time)
```

## 4. 观测与稳定性

- **指标**：Prometheus Counter/Histogram（请求量、耗时、批大小、成功/失败）。开启方式：`ServiceConfig.monitor.enable = True`。
- **健康检查**：FastAPI 自动挂载 `/health` 与 `/metadata`，CI/CD 可直接探活。
- **日志**：`infermultix.utils.logger` 输出结构化日志，配合 JSON sink。
- **限流/缓存**：中间件层可按 path + method 做 Response 缓存，另有限流配置防止突发流量。

## 5. 实施要点（Cheat Sheet）

1. **开发阶段**
   - 继承 `BaseModel`，实现 `_initialize` / `_predict` / `get_metadata`。
   - 使用 `examples/detection` 的脚手架验证多 GPU、多副本策略。

2. **部署阶段**
   - 通过 `ServiceConfig.resource` 定义设备、实例数、批大小。
   - 按需选择 `parallel_predict`（高吞吐）或 `stream_predict`（实时流）入口。
   - 打开监控端口 + 中间件，确保观测与限流。

3. **运维阶段**
   - 关注 Prometheus 指标：`model_request_total`, `model_request_latency_seconds`, `model_batch_size`。
   - 遇到显存瓶颈时，优先调低 `batch_size` 或 `num_instances`，其次考虑模型量化/TensorRT。

---

借助上述分层和策略，InferMultiX 可以从单机开发迅速切换到多 GPU 多副本生产部署，同时保持统一代码和数据契约。继续深入可参阅：

- [docs/deployment/deployment-strategies.md](../deployment/deployment-strategies.md)：上线配置与运维指南  
- [docs/framework.md](../framework.md)：模块划分与最佳实践详述
