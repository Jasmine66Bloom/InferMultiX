"""
枚举定义
"""

from enum import Enum, auto

class TaskType(str, Enum):
    """任务类型"""
    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    CLASSIFICATION = "classification"
    GENERATION = "generation"
    CHAT = "chat"
    VQA = "vqa"
    OCR = "ocr"
    ASR = "asr"
    TTS = "tts"

class DataType(str, Enum):
    """数据类型"""
    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"

class ErrorCode(str, Enum):
    """错误码"""
    SUCCESS = "0"
    INVALID_REQUEST = "400"
    UNAUTHORIZED = "401"
    FORBIDDEN = "403"
    NOT_FOUND = "404"
    TIMEOUT = "408"
    SERVER_ERROR = "500"
    SERVICE_UNAVAILABLE = "503"

class ModelStatus(str, Enum):
    """模型状态"""
    INITIALIZING = "initializing"
    READY = "ready"
    BUSY = "busy"
    ERROR = "error"
    STOPPED = "stopped"

class ServiceStatus(str, Enum):
    """服务状态"""
    STARTING = "starting"
    RUNNING = "running"
    ERROR = "error"
    STOPPED = "stopped"

class ResourceType(str, Enum):
    """资源类型"""
    CPU = "cpu"
    MEMORY = "memory"
    GPU = "gpu"
    DISK = "disk"
    NETWORK = "network"
