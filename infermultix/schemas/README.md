# Schemas 模块：数据契约与类型安全

定义 InferMultiX 的统一数据模型、错误码、类型别名，确保 API 响应格式一致、类型安全、易于文档生成。

## 核心组件

| 组件 | 职责 | 关键定义 |
|------|------|----------|
| **BaseResponse** | 统一 API 响应格式 | `status`, `error_code`, `error_msg`, `data` |
| **ErrorCode** | 错误码枚举 | `SUCCESS`, `INVALID_INPUT`, `INTERNAL_ERROR`, `MODEL_ERROR` |
| **Types** | 类型别名与验证 | `DeviceType`, `ModelInput`, `ModelOutput` |
| **Results** | 推理结果数据模型 | 特定任务的结果结构（如 `DetectionResult`） |

## 核心能力

- **统一响应格式**：所有 API 返回 `BaseResponse`，包含 `status`、`error_code`、`error_msg`、`data` 四字段
- **类型安全**：基于 Pydantic，运行时自动验证、类型转换、生成 JSON Schema
- **错误码标准化**：预定义错误码枚举，便于客户端统一处理
- **OpenAPI 集成**：自动生成 `/docs` 文档，包含请求/响应示例

## 快速开始

**统一响应格式**
```python
from infermultix.schemas import BaseResponse, ErrorCode

# 成功响应
response = BaseResponse(
    status=True,
    error_code=ErrorCode.SUCCESS,
    error_msg="success",
    data={"detections": [...]}
)

# 错误响应
error_response = BaseResponse(
    status=False,
    error_code=ErrorCode.INVALID_INPUT,
    error_msg="Missing required field: image",
    data=None
)
```

**自定义结果模型**
```python
from pydantic import BaseModel
from typing import List

class DetectionResult(BaseModel):
    bbox: List[float]
    confidence: float
    class_id: int
    class_name: str

# 在 API 中使用
data = [DetectionResult(bbox=[...], confidence=0.95, ...)]
response = BaseResponse(status=True, data=data)
```

## 预定义错误码

| 错误码 | 说明 | HTTP 状态码 |
|--------|------|-------------|
| `SUCCESS` | 请求成功 | 200 |
| `INVALID_INPUT` | 输入参数无效 | 400 |
| `MODEL_ERROR` | 模型推理错误 | 500 |
| `INTERNAL_ERROR` | 内部服务错误 | 500 |
| `TIMEOUT` | 请求超时 | 504 |

## 类型别名

```python
from infermultix.schemas.types import DeviceType, BatchData

DeviceType = Union[str, int, torch.device]  # "cuda:0", 0, torch.device("cuda:0")
BatchData = List[Union[np.ndarray, torch.Tensor, bytes]]
```

## 最佳实践

1. **始终使用 `BaseResponse`**：确保所有 API 返回统一格式
2. **预定义错误码**：避免硬编码字符串，使用 `ErrorCode` 枚举
3. **Pydantic 模型**：自定义结果类型时继承 `BaseModel`，自动获得验证与序列化能力

---

本模块被 `server` 和 `deployment` 模块引用，提供统一的数据契约。详见 [server/README.md](../server/README.md)。
