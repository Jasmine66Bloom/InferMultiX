"""
InferMultiX: 通用AI服务框架
"""

from .server.config.settings import ServiceConfig, ModelConfig
from .server.model.base import BaseModel
from .server.service import ModelService
from .schemas.enums import TaskType, DataType, ModelStatus, ErrorCode
from .schemas.response import Response
from .schemas.results import DetectionResult, BoundingBox
from .utils.logger import setup_logger

__version__ = "0.1.0"

__all__ = [
    # Core
    "ServiceConfig",
    "ModelConfig",
    "BaseModel",
    "ModelService",
    
    # Schemas
    "TaskType",
    "DataType",
    "ModelStatus",
    "ErrorCode",
    "Response",
    "DetectionResult",
    "BoundingBox",
    
    # Utils
    "setup_logger"
]