"""Request schemas for InferMultiX.

This module defines the standard request format for different types of algorithms.
"""

from typing import Any, Dict, Optional, Union
from pydantic import BaseModel, Field


class DataContent(BaseModel):
    """Data content model.
    
    This model represents the content of data in a request, which can be
    either binary data (bytes) or a string (e.g., URL or text).
    """
    content: Union[bytes, str] = Field(..., description="数据内容，可以是二进制数据或字符串")
    content_type: str = Field(..., description="数据类型，如 'image/jpeg', 'text/plain' 等")


class TaskConfig(BaseModel):
    """Task configuration model.
    
    This model represents the configuration for a specific task, including
    parameters and other settings.
    """
    task_type: str = Field(..., description="任务类型")
    params: Optional[Dict[str, Any]] = Field(default=None, description="任务参数")


class Request(BaseModel):
    """Standard request model for InferMultiX.
    
    Example:
        >>> request = Request(
        ...     task_id="123",
        ...     data=b"image_bytes",
        ...     params={"conf_thres": 0.25, "iou_thres": 0.45}
        ... )
    """
    task_id: str = Field(..., description="任务ID")
    data: bytes = Field(..., description="输入数据")
    params: Optional[Dict[str, Any]] = Field(default=None, description="算法参数")
