# InferMultiX API 指南

面向公开用户的一站式 API 文档，聚焦“如何通过统一接口调用由 InferMultiX 驱动的多实例服务”。其余历史文档（如 `api-guide.md`、`llm.md`、`vlm.md`）内容已合并至此。

## 1. 快速导航

| 模块 | 说明 |
|------|------|
| `/docs` | 自动生成的 OpenAPI/Swagger（默认开启） |
| `/health` | 健康检查，返回 `{"status": "healthy"}` |
| `/metadata` | 模型与实例元数据：模型名、版本、设备、实例数 |
| `/models` | 当前可用模型列表及任务类型 |
| `/detect`, `/batch_detect` | YOLOv8 目标检测（详见 [detection.md](detection.md)） |

> 约定：InferMultiX 服务遵循同一请求/响应方案，所有自定义任务只需复用这些契约即可享受多 GPU + 多副本调度。

## 2. 基础信息

```text
Base URL: http://localhost:8000
Content-Type: multipart/form-data (文件) / application/json (结构体)
```

### 2.1 统一响应格式
```json
{
  "status": true,
  "errcode": "success",
  "errmsg": "success",
  "data": {...}
}
```

| errcode | 说明 | 建议 |
|---------|------|------|
| success | 成功 | - |
| invalid_input | 参数/文件不合法 | 校验输入、重试 |
| not_found | 资源不存在 | 检查路由/模型名 |
| internal_error | 服务异常 | 查看日志或联系维护者 |
| model_error / inference_error | 模型加载或推理失败 | 检查模型权重、设备状态 |

### 2.2 请求示例（Python）

```python
import requests

def detect(image_path: str):
    with open(image_path, "rb") as f:
        resp = requests.post(
            "http://localhost:8000/detect",
            files={"file": f},
            params={"conf_thres": 0.4, "iou_thres": 0.5},
            timeout=30,
        )
    resp.raise_for_status()
    return resp.json()
```

### 2.3 请求示例（curl）
```bash
curl -X POST http://localhost:8000/detect \
     -F "file=@image.jpg" \
     -F "conf_thres=0.35"
```

## 3. 统一接口列表

| Method & Path | 描述 | 关键参数 |
|---------------|------|----------|
| `GET /models` | 返回已挂载模型的元数据（名称、版本、task_type、设备） | - |
| `GET /health` | 健康检查 | - |
| `GET /metadata` | Service / ModelService 元信息（实例数、资源配置、监控端口） | - |
| `POST /detect` | 单张图片目标检测 | `file`, `conf_thres`, `iou_thres` |
| `POST /batch_detect` | 批量目标检测（多张图片，内部自动批处理 & 多实例调度） | `images[]`, 同上 |

> 其他任务（LLM、VLM 等）可仿照 detection 示例，通过 `ModelService` 挂载自定义路由，契约保持一致即可。

## 4. 性能与多实例特性

- **多 GPU + 多副本**：InferMultiX `ModelInstancePool` 会自动把 `/detect` 等接口映射到多个实例，并记录 `model_request_total`、`model_batch_size` 等指标。
- **批处理**：`batch_detect` 默认根据 `ServiceConfig.resource.batch_size` 分批，可通过 Query 参数覆盖。
- **流式**：若模型实现流式接口，可通过 `/stream_detect`（自定义路由）返回 chunked/WS 结果。

## 5. 调用最佳实践

1. **错误处理**：检查 `status` 与 `errcode`，必要时根据 4xx/5xx 实现重试或回退策略。
2. **连接复用**：使用 HTTP keep-alive/连接池（如 `requests.Session` 或 `httpx.AsyncClient`）降低延迟。
3. **超时**：前端请求建议 30s 内；长耗时任务可改为流式或异步回调模式。
4. **安全**：生产环境务必开启 HTTPS、Auth 中间件及速率限制，避免滥用。

## 6. 关联文档

- [detection.md](detection.md)：YOLOv8 API 细节及示例
- [../architecture/system-architecture.md](../architecture/system-architecture.md)：整体分层与路由流程
- [../deployment/deployment-strategies.md](../deployment/deployment-strategies.md)：如何配置多 GPU/副本部署
