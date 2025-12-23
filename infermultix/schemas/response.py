"""
统一的响应格式定义
"""

from typing import TypeVar, Generic, Optional, Dict, Any, Union, List
from pydantic import BaseModel, Field
from pydantic.generics import GenericModel

from .enums import ErrorCode
from .results import (
    DetectionResult, SegmentationResult, ClassificationResult,
    GenerationResult, ChatResult, VQAResult, OCRResult,
    ASRResult, TTSResult
)

# 定义泛型类型变量
DataT = TypeVar('DataT')

class Response(GenericModel, Generic[DataT]):
    """统一响应格式
    
    字段说明:
        status: 请求状态，True 表示成功，False 表示失败
        error_code: 错误码，0 表示成功，非 0 表示失败
        error_msg: 错误信息
        data: 响应数据，存放算法返回结果
    """
    status: bool = Field(default=True, description="请求状态")
    error_code: int = Field(default=0, description="错误码")
    error_msg: str = Field(default="success", description="错误信息")
    data: Optional[DataT] = Field(default=None, description="响应数据")

    @classmethod
    def success(cls, data: Optional[DataT] = None) -> 'Response[DataT]':
        """成功响应"""
        return cls(
            status=True,
            error_code=0,
            error_msg="success",
            data=data
        )
    
    @classmethod
    def error(
        cls,
        error_code: int,
        error_msg: str,
        data: Optional[DataT] = None
    ) -> 'Response[DataT]':
        """错误响应"""
        return cls(
            status=False,
            error_code=error_code,
            error_msg=error_msg,
            data=data
        )

    def dict(self, *args, **kwargs) -> Dict[str, Any]:
        """转换为字典格式
        
        Returns:
            Dict[str, Any]: 字典格式的响应数据
        """
        result = super().dict(*args, **kwargs)
        
        # 处理 data 字段，如果 data 是 BaseModel 类型，调用其 dict() 方法
        if isinstance(result["data"], BaseModel):
            result["data"] = result["data"].dict()
        elif isinstance(result["data"], list):
            # 处理列表中的 BaseModel 对象
            result["data"] = [
                item.dict() if isinstance(item, BaseModel) else item 
                for item in result["data"]
            ]
            
        return result

    def json(self, *args, **kwargs) -> str:
        """转换为 JSON 字符串
        
        Returns:
            str: JSON 字符串
        """
        return super().json(*args, **kwargs)

    def to_json(self, *args, **kwargs) -> str:
        """转换为 JSON 字符串
        
        Returns:
            str: JSON 字符串
        """
        return self.json(*args, **kwargs)

# 基础响应类型
class ServiceStatusData(BaseModel):
    """服务状态数据"""
    name: str = Field(..., description="服务名称")
    version: str = Field(..., description="服务版本")
    status: str = Field(..., description="服务状态")
    gpu_memory: Dict[str, int] = Field(default_factory=dict, description="GPU内存使用")
    total_requests: int = Field(default=0, description="总请求数")
    failed_requests: int = Field(default=0, description="失败请求数")
    avg_latency: float = Field(default=0.0, description="平均延迟")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="其他元数据")

class HealthCheckData(BaseModel):
    """健康检查数据"""
    status: str = Field(..., description="健康状态")
    checks: Dict[str, bool] = Field(..., description="检查项状态")
    message: Optional[str] = Field(None, description="状态信息")

# 任务响应类型
DetectionResponse = Response[DetectionResult]
SegmentationResponse = Response[SegmentationResult]
ClassificationResponse = Response[ClassificationResult]
GenerationResponse = Response[GenerationResult]
ChatResponse = Response[ChatResult]
VQAResponse = Response[VQAResult]
OCRResponse = Response[OCRResult]
ASRResponse = Response[ASRResult]
TTSResponse = Response[TTSResult]

# 批量任务响应类型
BatchDetectionResponse = Response[List[DetectionResult]]
BatchSegmentationResponse = Response[List[SegmentationResult]]
BatchClassificationResponse = Response[List[ClassificationResult]]
BatchGenerationResponse = Response[List[GenerationResult]]
BatchChatResponse = Response[List[ChatResult]]
BatchVQAResponse = Response[List[VQAResult]]
BatchOCRResponse = Response[List[OCRResult]]
BatchASRResponse = Response[List[ASRResult]]
BatchTTSResponse = Response[List[TTSResult]]

# 服务状态响应类型
ServiceStatusResponse = Response[ServiceStatusData]
HealthCheckResponse = Response[HealthCheckData]
