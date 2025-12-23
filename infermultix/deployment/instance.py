"""模型实例管理模块。"""

import asyncio
import logging
import time
from typing import Any, Optional, List

from infermultix.server.model.base import BaseModel
from infermultix.deployment.types import MetricsDict, DeviceType

logger = logging.getLogger(__name__)

class ModelInstance:
    """模型实例封装类，管理单个模型实例的生命周期和状态。"""
    
    def __init__(self, model: BaseModel, instance_id: int, device: DeviceType):
        """初始化模型实例。
        
        Args:
            model: 基础模型实例
            instance_id: 实例ID
            device: 运行设备
        """
        self.model = model
        self.instance_id = instance_id
        self.device = device
        self._lock = asyncio.Lock()
        self._last_active = time.time()
        self._metrics: MetricsDict = {
            "total_requests": 0,
            "total_time": 0.0,
            "error_count": 0,
            "last_error": None,
            "avg_process_time": 0.0,
            "last_active": self._last_active
        }
        
        # 确保模型已初始化
        if hasattr(model, '_initialize') and not getattr(model, '_initialized', False):
            model._initialize()
            
        logger.info(f"创建模型实例: instance_id={instance_id}, device={device}")
            
    @property
    def metrics(self) -> MetricsDict:
        """获取实例指标。"""
        return self._metrics
        
    @property
    def is_busy(self) -> bool:
        """是否正忙。"""
        return self._lock.locked()
        
    @property
    def last_active(self) -> float:
        """最后活跃时间。"""
        return self._last_active
        
    async def acquire(self) -> bool:
        """尝试获取实例使用权。"""
        if self._lock.locked():
            return False
            
        try:
            await self._lock.acquire()
            self._last_active = time.time()
            return True
        except:
            if self._lock.locked():
                self._lock.release()
            raise
            
    async def release(self, process_time: float = 0.0) -> None:
        """释放实例。"""
        try:
            self.update_metrics(process_time)
        finally:
            if self._lock.locked():
                self._lock.release()
            
    async def predict(self, data: Any, **kwargs) -> Any:
        """执行预测。"""
        try:
            result = await self.model.predict(data, **kwargs)
            return result
        except Exception as e:
            logger.error(
                f"预测失败: instance_id={self.instance_id}, device={self.device}, error={e}",
                exc_info=True
            )
            raise
            
    async def predict_batch(self, batch: List[Any], **kwargs) -> List[Any]:
        """批量执行预测。"""
        try:
            results = []
            for data in batch:
                result = await self.predict(data, **kwargs)
                results.append(result)
            return results
        except Exception as e:
            logger.error(
                f"批量预测失败: instance_id={self.instance_id}, device={self.device}, error={e}",
                exc_info=True
            )
            raise
            
    def update_metrics(self, process_time: float, error: Optional[Exception] = None) -> None:
        """更新实例指标。"""
        self._metrics["total_requests"] += 1
        self._metrics["total_time"] += process_time
        self._metrics["avg_process_time"] = (
            self._metrics["total_time"] / self._metrics["total_requests"]
        )
        self._last_active = time.time()
        self._metrics["last_active"] = self._last_active
        
        if error:
            self._metrics["error_count"] += 1
            self._metrics["last_error"] = str(error)
            
    def warmup(self, **kwargs):
        """预热模型。子类可以重写此方法。"""
        pass
        
    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"id={self.instance_id}, "
            f"device={self.device}, "
            f"busy={self.is_busy}"
            f")"
        )
