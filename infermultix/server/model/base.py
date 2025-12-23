"""
基础模型接口定义
"""

import time
import logging
import uuid
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Union, TypeVar, Generic
from pydantic import BaseModel, Field

from infermultix.schemas.enums import TaskType, DataType, ModelStatus, ErrorCode

logger = logging.getLogger(__name__)

# 定义输入输出类型变量
InputT = TypeVar('InputT')
OutputT = TypeVar('OutputT')

class ModelError(Exception):
    """模型错误基类"""
    def __init__(self, code: ErrorCode, message: str, details: dict = None):
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(message)

class ModelMetadata(BaseModel):
    """模型元数据"""
    name: str = Field(..., description="模型名称")
    version: str = Field(..., description="模型版本")
    task_type: TaskType = Field(..., description="任务类型")
    input_type: Union[DataType, List[DataType]] = Field(..., description="输入数据类型")
    output_type: Union[DataType, List[DataType]] = Field(..., description="输出数据类型")
    batch_support: bool = Field(default=False, description="是否支持批处理")
    device: str = Field(default="cpu", description="运行设备")
    description: Optional[str] = Field(default=None, description="模型描述")

class ModelHealth(BaseModel):
    """模型健康状态"""
    status: ModelStatus = Field(..., description="模型状态")
    memory_usage: int = Field(..., description="内存使用(MB)")
    gpu_memory_usage: Optional[int] = Field(default=None, description="GPU内存使用(MB)")
    total_inferences: int = Field(default=0, description="总推理次数")
    average_latency: float = Field(default=0.0, description="平均推理延迟(秒)")
    error_message: Optional[str] = Field(default=None, description="错误信息")

class BaseModel(Generic[InputT, OutputT], ABC):
    """基础模型类"""
    
    def __init__(self, model_config: Dict[str, Any]):
        """初始化
        
        Args:
            model_config: 模型配置
        """
        self.config = model_config
        self._id = str(uuid.uuid4())
        self._status = ModelStatus.INITIALIZING
        self._total_inferences = 0
        self._total_latency = 0.0
        self._error_message = None
        
    async def initialize(self) -> bool:
        """初始化模型"""
        try:
            self._status = ModelStatus.INITIALIZING
            success = await self._initialize()
            self._status = ModelStatus.READY if success else ModelStatus.ERROR
            return success
        except Exception as e:
            self._status = ModelStatus.ERROR
            self._error_message = str(e)
            logger.exception("Model initialization failed")
            return False
    
    async def predict(self, data: InputT, **kwargs) -> OutputT:
        """执行推理
        
        Args:
            data: 输入数据
            **kwargs: 额外的推理参数
            
        Returns:
            OutputT: 推理结果
        """
        if self._status != ModelStatus.READY:
            raise ModelError(
                ErrorCode.MODEL_NOT_READY,
                f"Model is not ready, current status: {self._status}"
            )
        
        start_time = time.time()
        try:
            result = await self._predict(data, **kwargs)
            self._update_metrics(time.time() - start_time)
            return result
        except Exception as e:
            logger.exception("Prediction failed")
            raise ModelError(ErrorCode.PREDICTION_ERROR, str(e))
    
    async def batch_predict(self, batch_data: List[InputT], **kwargs) -> List[OutputT]:
        """批量推理
        
        Args:
            batch_data: 批量输入数据
            **kwargs: 额外的推理参数
            
        Returns:
            List[OutputT]: 批量推理结果
        """
        if not self.get_metadata().batch_support:
            raise ModelError(
                ErrorCode.BATCH_NOT_SUPPORTED,
                "Model does not support batch prediction"
            )
        
        start_time = time.time()
        try:
            results = await self._batch_predict(batch_data, **kwargs)
            self._update_metrics(time.time() - start_time, len(batch_data))
            return results
        except Exception as e:
            logger.exception("Batch prediction failed")
            raise ModelError(ErrorCode.PREDICTION_ERROR, str(e))
    
    async def cleanup(self) -> None:
        """清理资源"""
        try:
            await self._cleanup()
        except Exception as e:
            logger.exception("Cleanup failed")
            raise ModelError(ErrorCode.CLEANUP_ERROR, str(e))
    
    def get_metadata(self) -> ModelMetadata:
        """获取模型元数据"""
        return self._get_metadata()
    
    def check_health(self) -> ModelHealth:
        """检查模型健康状态"""
        return ModelHealth(
            status=self._status,
            memory_usage=self._get_memory_usage(),
            gpu_memory_usage=self._get_gpu_memory_usage(),
            total_inferences=self._total_inferences,
            average_latency=self._total_latency / max(1, self._total_inferences),
            error_message=self._error_message
        )
    
    def _update_metrics(self, latency: float, batch_size: int = 1) -> None:
        """更新指标"""
        self._total_inferences += batch_size
        self._total_latency += latency
    
    @abstractmethod
    async def _initialize(self) -> bool:
        """实际的初始化逻辑"""
        pass
    
    @abstractmethod
    async def _predict(self, data: InputT, **kwargs) -> OutputT:
        """实际的推理逻辑"""
        pass
    
    async def _batch_predict(self, batch_data: List[InputT], **kwargs) -> List[OutputT]:
        """默认的批量推理实现，通过串行调用 _predict 实现。
        子类可以覆盖此方法以提供更高效的批量处理实现。
        
        Args:
            batch_data: 批量输入数据
            **kwargs: 额外的推理参数
            
        Returns:
            List[OutputT]: 批量推理结果
        """
        results = []
        for data in batch_data:
            try:
                result = await self._predict(data, **kwargs)
                results.append(result)
            except Exception as e:
                logger.error(f"Batch prediction failed for one item: {e}")
                results.append(None)
        return results
    
    @abstractmethod
    async def _cleanup(self) -> None:
        """实际的清理逻辑"""
        pass
    
    @abstractmethod
    def _get_metadata(self) -> ModelMetadata:
        """获取模型元数据"""
        pass
    
    def _get_memory_usage(self) -> int:
        """获取内存使用"""
        return 0
    
    def _get_gpu_memory_usage(self) -> Optional[int]:
        """获取GPU内存使用"""
        return None
