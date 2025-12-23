"""
统一数据类型定义
"""

from enum import Enum
from typing import Any, Dict, List, Optional, TypeVar, Generic, Union
from pydantic import BaseModel, Field

from .enums import ModelStatus, DataType

# 基础数据类型
class Image(BaseModel):
    """图像数据"""
    data: bytes = Field(..., description="图像数据")
    format: str = Field(..., description="图像格式，如 jpg, png")
    width: Optional[int] = Field(None, description="图像宽度")
    height: Optional[int] = Field(None, description="图像高度")
    channels: Optional[int] = Field(None, description="图像通道数")

class Audio(BaseModel):
    """音频数据"""
    data: bytes = Field(..., description="音频数据")
    format: str = Field(..., description="音频格式，如 wav, mp3")
    sample_rate: Optional[int] = Field(None, description="采样率")
    duration: Optional[float] = Field(None, description="时长（秒）")

class Text(BaseModel):
    """文本数据"""
    content: str = Field(..., description="文本内容")
    language: Optional[str] = Field(None, description="语言")
    encoding: Optional[str] = Field("utf-8", description="编码")

class JSON(BaseModel):
    """JSON数据"""
    data: Dict[str, Any] = Field(..., description="JSON数据")

# 响应类型
class BaseResponse(BaseModel):
    """基础响应"""
    code: int = Field(200, description="状态码")
    message: str = Field("success", description="状态信息")

class ErrorResponse(BaseResponse):
    """错误响应"""
    code: int = Field(500, description="错误码")
    message: str = Field("error", description="错误信息")
    details: Optional[str] = Field(None, description="详细信息")

# 泛型类型变量
T = TypeVar('T')

class TaskResult(BaseModel, Generic[T]):
    """任务结果"""
    task_id: str = Field(..., description="任务ID")
    status: str = Field(..., description="任务状态")
    result: Optional[T] = Field(None, description="任务结果")
    error: Optional[str] = Field(None, description="错误信息")
    created_at: float = Field(..., description="创建时间")
    started_at: Optional[float] = Field(None, description="开始时间")
    finished_at: Optional[float] = Field(None, description="完成时间")

class ModelInfo(BaseModel):
    """模型信息"""
    name: str = Field(..., description="模型名称")
    status: ModelStatus = Field(..., description="模型状态")
    device: str = Field(..., description="设备信息")
    memory_usage: Optional[int] = Field(None, description="内存使用")
    load_time: Optional[float] = Field(None, description="加载时间")
    last_inference_time: Optional[float] = Field(None, description="最近推理时间")

class ServiceInfo(BaseModel):
    """服务信息"""
    name: str = Field(..., description="服务名称")
    version: str = Field(..., description="服务版本")
    models: List[ModelInfo] = Field(default_factory=list, description="模型列表")
    metrics: Dict[str, Any] = Field(default_factory=dict, description="监控指标")
