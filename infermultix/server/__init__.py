"""
InferMultiX Server
快速将模型封装为 HTTP API 服务
"""

from typing import Type, Dict, Any, Optional, Union, List
import uvicorn
from fastapi import FastAPI

from infermultix.server.model.base import BaseModel
from infermultix.server.service.model import ModelService
from infermultix.server.service.app import ServiceApp
from infermultix.server.config.settings import ServiceConfig, ModelConfig

def create_model_service(
    model_class: Type[BaseModel],
    model_config: Union[Dict[str, Any], ModelConfig],
    service_config: Optional[Union[Dict[str, Any], ServiceConfig]] = None,
    api_prefix: str = "",
    devices: Optional[List[str]] = None,
    num_replicas: int = 1,
    max_batch_size: int = 4,
    max_replicas_per_device: int = 2
) -> FastAPI:
    """快速创建模型服务
    
    Args:
        model_class: 模型类
        model_config: 模型配置，可以是字典或 ModelConfig 对象
        service_config: 服务配置，可以是字典或 ServiceConfig 对象
        api_prefix: API 前缀
        devices: 设备列表，例如 ["cuda:0", "cuda:1"]
        num_replicas: 每个设备的模型副本数
        max_batch_size: 最大批处理大小
        max_replicas_per_device: 每个设备的最大实例数
        
    Returns:
        FastAPI: FastAPI 应用实例
        
    Example:
        ```python
        from infermultix.server import create_model_service
        from my_model import MyModel
        
        # 创建服务
        app = create_model_service(
            model_class=MyModel,
            model_config={
                "name": "my-model",
                "version": "1.0.0",
                "device": "cuda:0"
            },
            devices=["cuda:0", "cuda:1"],
            num_replicas=2
        )
        
        # 启动服务
        if __name__ == "__main__":
            uvicorn.run(app, host="0.0.0.0", port=8000)
        ```
    """
    # 处理配置
    if isinstance(model_config, dict):
        model_config = ModelConfig(**model_config)
    
    if service_config is None:
        service_config = ServiceConfig(
            devices=devices or ["cpu"],
            num_replicas=num_replicas,
            max_batch_size=max_batch_size,
            max_replicas_per_device=max_replicas_per_device
        )
    elif isinstance(service_config, dict):
        service_config = ServiceConfig(**service_config)
    
    # 创建服务应用
    app = ServiceApp(
        config=service_config,
        title=f"{model_class.__name__} Service",
        description=f"Model service for {model_class.__name__}",
        prefix=api_prefix
    )
    
    # 创建模型服务
    model_service = ModelService(
        model_class=model_class,
        model_config=model_config,
        service_config=service_config,
        api_prefix=api_prefix
    )
    
    # 启动服务
    import asyncio
    loop = asyncio.get_event_loop()
    loop.run_until_complete(model_service.start())
    
    # 挂载模型服务
    app.mount_service("/model", model_service.app)
    
    return app.get_app()

def run_model_service(
    app: FastAPI,
    host: str = "0.0.0.0",
    port: int = 8000,
    **kwargs
) -> None:
    """运行模型服务
    
    Args:
        app: FastAPI 应用实例
        host: 服务主机
        port: 服务端口
        **kwargs: 其他 uvicorn 参数
    """
    uvicorn.run(app, host=host, port=port, **kwargs)
