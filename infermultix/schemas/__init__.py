"""
数据模型定义
"""

from .enums import (
    TaskType,
    DataType,
    ModelStatus,
    ErrorCode,
    ServiceStatus
)
from .request import (
    Request,
    DataContent,
    TaskConfig
)
from .response import Response
from .results import (
    DetectionResult,
    BoundingBox,
    SegmentationResult,
    ClassificationResult,
    GenerationResult,
    ChatResult,
    VQAResult,
    OCRResult,
    ASRResult,
    TTSResult
)
from .types import (
    Image,
    Audio,
    Text,
    JSON
)

__all__ = [
    # Enums
    "TaskType",
    "DataType",
    "ModelStatus",
    "ErrorCode",
    "ServiceStatus",
    
    # Request
    "Request",
    "DataContent",
    "TaskConfig",
    
    # Response
    "Response",
    
    # Results
    "DetectionResult",
    "BoundingBox",
    "SegmentationResult",
    "ClassificationResult",
    "GenerationResult",
    "ChatResult",
    "VQAResult",
    "OCRResult",
    "ASRResult",
    "TTSResult",
    
    # Types
    "Image",
    "Audio",
    "Text",
    "JSON"
]