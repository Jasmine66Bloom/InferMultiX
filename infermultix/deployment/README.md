# Deployment 模块：多实例调度核心

**InferMultiX 的核心能力**：一套推理代码实现多 GPU、多副本的多实例部署，通过 `ModelInstancePool` 统一管理实例生命周期、任务调度和负载均衡。

## 核心组件

| 组件 | 职责 | 关键接口 |
|------|------|----------|
| **ModelInstancePool** | 实例池管理、负载均衡、并行/流式调度 | `parallel_predict()`, `stream_predict()`, `acquire_instance()` |
| **ModelInstance** | 单实例封装、状态管理、资源监控 | `predict()`, `get_status()`, `cleanup()` |
| **TaskScheduler** | 任务队列管理、动态分配、结果收集 | `initialize()`, `schedule_task()`, `collect_results()` |
| **Worker** | 异步任务处理、批处理优化、错误重试 | `worker_loop()`, `batch_process()` |

## 核心能力

- **多实例管理**：按 `devices` 和 `num_replicas` 自动创建实例，支持 `cuda:0,cuda:1` 或 `[0,1]` 格式
- **负载均衡**：基于实例负载动态选择最优设备，避免单卡过载
- **异步调度**：`asyncio` + 任务队列实现非阻塞并行处理，充分利用多 GPU
- **批处理优化**：自动聚合小批次请求，提升吞吐量
- **流式处理**：`async for` 支持实时结果返回，适合长序列或大批量场景

## 快速开始

**创建实例池**（2 GPU × 2 副本 = 4 实例）
```python
from infermultix.deployment import ModelInstancePool
from your_model import YOLOModel

pool = ModelInstancePool(
    model_cls=YOLOModel,
    model_kwargs={"model_path": "weights/yolov8n.pt"},
    devices=["cuda:0", "cuda:1"],
    num_instances=4,  # 总实例数
)
```

**并行推理**（自动分配到 4 个实例）
```python
import asyncio

async def main():
    data_list = [img1, img2, img3, ..., img100]
    results = await pool.parallel_predict(
        data_list=data_list,
        batch_size=8,  # 每个实例批大小
    )
    return results

results = asyncio.run(main())
```

**流式推理**（实时返回结果）
```python
async def stream_inference():
    async for result in pool.stream_predict(data_stream):
        print(f"Got result: {result}")
        yield result
```

## 配置参数说明

| 参数 | 类型 | 说明 | 示例 |
|------|------|------|------|
| `model_cls` | `Type[BaseModel]` | 模型类（需继承 `BaseModel`） | `YOLOModel` |
| `model_kwargs` | `Dict` | 模型初始化参数 | `{"model_path": "yolov8n.pt"}` |
| `devices` | `List[str]` | GPU 设备列表 | `["cuda:0", "cuda:1"]` 或 `[0, 1]` |
| `num_instances` | `int` | 总实例数（默认 = GPU 数 × 2） | `4` |
| `batch_size` | `int` | 批处理大小 | `8` |

## 负载均衡策略

`ModelInstancePool` 在 `acquire_instance()` 时按以下规则选择设备：
1. 统计每个设备当前实例数
2. 选择实例数最少的设备
3. 在该设备上创建新实例或复用空闲实例

## 性能调优

| 场景 | 推荐配置 | 说明 |
|------|----------|------|
| **高吞吐** | `num_instances=4`, `batch_size=32` | 大批量处理，牺牲延迟换吞吐 |
| **低延迟** | `num_instances=2`, `batch_size=1` | 单请求快速响应 |
| **显存受限** | 减少 `num_instances` 或 `batch_size` | 避免 OOM |
| **多 GPU** | `devices=["cuda:0", "cuda:1", ...]` | 充分利用多卡资源 |

---

本模块被 `server.ModelService` 调用，后者负责 HTTP 层封装。详见 [server/README.md](../server/README.md)。
