# InferMultiX 部署策略指南（精要版）

发布 InferMultiX 时，只需围绕「策略选择 → 配置 → 启动 → 观测」四个步骤思考。以下内容帮助你快速对齐最佳实践并复制成功的多实例部署。

## 1. 策略对比

| 策略 | 适用场景 | 推荐配置 | 优势 |
|------|----------|----------|------|
| 数据并行 Data Parallel | 大批量 / 高吞吐、显存充足 | `devices=["cuda:0","cuda:1"]`, `batch_size=32` | 批次切片到多个 GPU，同步合并结果，吞吐最高 |
| 模型副本 Model Replica | 高并发小请求、低延迟 | `num_instances=2`, `max_instances_per_device=2` | 同卡多副本，调度开销低，延迟稳定 |
| 混合 Hybrid | 线上 + 离线并存、负载多样 | 同时启用 data_parallel + replica，编排器按请求类型路由 | 动态平衡吞吐与延迟，资源利用最佳 |

> 经验法则：先评估请求模式（批/流）、显存余量，再决定策略。大批量优先数据并行，低延迟优先副本，混合场景可用集中式 Dispatcher。

## 2. 最小可行配置

```yaml
# deployment.yaml
deployment:
  devices: ["cuda:0", "cuda:1"]
  data_parallel:
    enabled: true
    batch_size: 32
  replica:
    enabled: true
    replicas_per_device: 2
service:
  host: 0.0.0.0
  port: 8000
  monitor:
    enable: true
    port: 9000
```

环境变量（可选）：
```bash
export IFX_DEPLOYMENT_STRATEGY=hybrid
export IFX_DEVICES=cuda:0,cuda:1
export IFX_BATCH_SIZE=32
export IFX_REPLICAS_PER_DEVICE=2
```

## 3. 部署流程速览

1. **准备硬件 & 环境**
   ```bash
   nvidia-smi         # GPU 状态
   python -m venv venv && source venv/bin/activate
   pip install infermultix[gpu]
   ```

2. **模型准备**
   - 使用原生 PyTorch 权重或提前通过 TensorRT/ONNX 优化。
   - 大模型建议开启 FP16/INT8（结合 `trtexec` 或 `torch.compile`）。

3. **服务启动**
   ```bash
   python -m infermultix.server \
     --config deployment.yaml \
     --model weights/model.pt
   # 或使用 docker
   docker run --gpus all -p 8000:8000 \
     -v $PWD:/workspace infermultix:latest \
     --config /workspace/deployment.yaml
   ```

4. **观测与回归**
   - visit `http://<host>:8000/docs` 验证 API。
   - 如果 `monitor.enable=true`，在 `:9000/metrics` 查看 Prometheus 指标。
   - 压测可用 `examples/detection/infer.py` 或自定义 Benchmark。

## 4. 性能与资源调优

| 目标 | 建议操作 |
|------|----------|
| 提升吞吐 | 增大 `batch_size`、启用 TensorRT/AMP、增加 GPU 数量 |
| 降低延迟 | 减少副本的 `batch_size`、增加 `num_instances`、使用 Replica 策略 |
| 控制显存 | 减少副本数量、使用 FP16/INT8、定期 `torch.cuda.empty_cache()` |
| 稳定性 | 打开限流/缓存中间件、配置 `request_timeout`、启用健康检查 |

## 5. 运维 Checklist

- **监控**：采集 `model_request_total`、`model_request_latency_seconds`、GPU 利用率。指标异常时自动告警。
- **日志**：启用 JSON 日志（`infermultix.utils.logger`），接入 ELK/Grafana Loki。
- **故障恢复**：守护进程或容器编排（K8s、Docker Compose）负责自动重启；为模型与 config 做版本化。
- **扩缩容**：Hybrid 模式下优先水平扩展 GPU；离线批任务可按需启动/停止数据并行实例池。

---

通过上述精简步骤，你可以在数分钟内完成从单卡实验到多 GPU、多副本 InferMultiX 服务的上线，并在 GitHub 公开发布时向用户完整展示策略、配置与运维要点。更多架构细节请结合：

- [docs/architecture/system-architecture.md](../architecture/system-architecture.md) – 分层设计与调度细节  
- [docs/framework.md](../framework.md) – 模块组成与最佳实践
