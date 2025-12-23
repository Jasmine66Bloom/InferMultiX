"""
配置管理
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class ModelConfig(BaseModel):
    """模型配置"""
    
    name: str = Field(..., description="模型名称")
    version: str = Field(..., description="模型版本")
    device: str = Field("cpu", description="默认设备")
    batch_support: bool = Field(True, description="是否支持批处理")
    model_kwargs: Dict[str, Any] = Field(default_factory=dict, description="模型参数")

class ResourceConfig(BaseModel):
    """资源配置"""
    
    devices: List[str] = Field(default_factory=lambda: ["cpu"], description="设备列表")
    num_replicas: int = Field(1, description="每个设备的实例数量")
    max_replicas_per_device: int = Field(2, description="每个设备的最大实例数量")
    batch_size: int = Field(4, description="批处理大小，用于并行推理时的批量处理")
    warmup_samples: Optional[List[Dict[str, Any]]] = Field(None, description="预热样本")

class CacheConfig(BaseModel):
    """缓存配置"""
    
    enable: bool = Field(True, description="是否启用缓存")
    max_size: int = Field(1000, description="最大缓存条目数")
    ttl: int = Field(3600, description="缓存过期时间(秒)")

class MonitorConfig(BaseModel):
    """监控配置"""
    
    enable: bool = Field(True, description="是否启用监控")
    metrics_path: str = Field("/metrics", description="指标路径")
    collect_model_metrics: bool = Field(True, description="是否收集模型指标")
    collect_system_metrics: bool = Field(True, description="是否收集系统指标")

class RateLimitConfig(BaseModel):
    """限流配置"""
    
    enable: bool = Field(False, description="是否启用限流")
    window: int = Field(60, description="时间窗口(秒)")
    max_requests: int = Field(100, description="时间窗口内最大请求数")

class ServiceConfig(BaseModel):
    """服务配置"""
    
    # 资源配置
    resource: ResourceConfig = Field(default_factory=ResourceConfig, description="资源配置")
    cache: CacheConfig = Field(default_factory=CacheConfig, description="缓存配置")
    monitor: MonitorConfig = Field(default_factory=MonitorConfig, description="监控配置")
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig, description="限流配置")
    
    # API 配置
    api_prefix: str = Field("", description="API前缀")
    cors_origins: List[str] = Field(default_factory=list, description="CORS origins")
    request_timeout: int = Field(120, description="请求超时时间(秒)")
    max_request_size: int = Field(100 * 1024 * 1024, description="最大请求大小(字节)")
    
    # 性能配置
    enable_uvloop: bool = Field(True, description="是否启用uvloop")
    worker_class: str = Field("uvicorn.workers.UvicornWorker", description="Worker类")
    workers: int = Field(1, description="Worker数量")
    backlog: int = Field(2048, description="请求队列大小")
    keepalive: int = Field(65, description="保持连接时间(秒)")
    
    # 日志配置
    log_level: str = Field("INFO", description="日志级别")
    log_format: str = Field("%(asctime)s - %(name)s - %(levelname)s - %(message)s", description="日志格式")
    access_log: bool = Field(True, description="是否启用访问日志")
    
    class Config:
        """Pydantic配置"""
        json_encoders = {
            # 自定义JSON编码器
        }
        
    @property
    def devices(self) -> List[str]:
        """获取设备列表"""
        return self.resource.devices
    
    @property
    def num_replicas(self) -> int:
        """获取实例数量"""
        return self.resource.num_replicas
    
    @property
    def batch_size(self) -> int:
        """获取批处理大小"""
        return self.resource.batch_size
    
    @property
    def max_replicas_per_device(self) -> int:
        """获取每个设备的最大实例数量"""
        return self.resource.max_replicas_per_device
