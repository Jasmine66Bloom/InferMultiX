"""
FastAPI 应用和路由定义
"""

import logging
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from infermultix.server.config.settings import ServiceConfig
from infermultix.server.middleware.handlers import setup_middlewares
from infermultix.schemas.enums import ErrorCode
from infermultix.schemas.response import Response

logger = logging.getLogger(__name__)

class ServiceApp:
    """服务应用类"""
    
    def __init__(
        self,
        config: ServiceConfig,
        title: str = "InferMultiX API",
        description: str = "InferMultiX Service API",
        version: str = "1.0.0",
        prefix: str = "",
        routes: List[Dict[str, Any]] = None
    ):
        """初始化服务应用
        
        Args:
            config: 服务配置
            title: API 标题
            description: API 描述
            version: API 版本
            prefix: API 前缀
            routes: 自定义路由列表，每个路由是一个字典，包含：
                - path: 路由路径
                - method: HTTP 方法
                - handler: 处理函数
                - response_model: 响应模型（可选）
                - summary: 接口描述（可选）
                - tags: 标签列表（可选）
        """
        self.config = config
        
        # 创建 FastAPI 应用
        self.app = FastAPI(
            title=title,
            description=description,
            version=version,
            docs_url=f"{prefix}/docs",
            redoc_url=f"{prefix}/redoc",
            openapi_url=f"{prefix}/openapi.json",
            # 添加重要的服务器配置
            max_request_size=config.max_request_size,
            request_timeout=config.request_timeout,
            default_response_class=JSONResponse
        )
        
        # 设置中间件
        setup_middlewares(self.app, config)
        
        # 注册全局路由
        self._register_global_routes()
        
        # 注册基础路由
        self._register_base_routes(prefix)
        
        # 注册自定义路由
        if routes:
            self._register_custom_routes(routes)
            
    def _register_base_routes(self, prefix: str = "") -> None:
        """注册基础路由"""
        
        @self.app.get(f"{prefix}/")
        async def root():
            """根路由"""
            return Response(data={
                "service": self.app.title,
                "version": self.app.version,
                "status": "running"
            })
        
        @self.app.get(f"{prefix}/health")
        async def health():
            """健康检查"""
            return Response(data={"status": "healthy"})
        
        @self.app.exception_handler(Exception)
        async def global_exception_handler(request: Request, exc: Exception):
            """全局异常处理"""
            logger.exception("Unhandled exception")
            return JSONResponse(
                status_code=500,
                content=Response(
                    code=ErrorCode.INTERNAL_ERROR,
                    message=str(exc)
                ).dict()
            )
    
    def _register_global_routes(self):
        """注册全局路由"""
        # 健康检查
        @self.app.get("/health")
        async def check_health():
            """检查服务健康状态"""
            return Response(
                code=ErrorCode.SUCCESS,
                message="Service is healthy",
                data={"status": "ok"}
            )
            
        # 服务元数据
        @self.app.get("/metadata")
        async def get_metadata():
            """获取服务元数据"""
            return Response(
                code=ErrorCode.SUCCESS,
                message="Get service metadata successfully",
                data={
                    "version": self.app.version,
                    "title": self.app.title,
                    "description": self.app.description,
                    "config": {
                        k: v for k, v in self.config.dict().items()
                        if k not in ["cors_origins", "monitor"]
                    }
                }
            )
    
    def _register_custom_routes(self, routes: List[Dict[str, Any]]):
        """注册自定义路由
        
        Args:
            routes: 路由列表
        """
        for route in routes:
            path = route["path"]
            method = route["method"].lower()
            handler = route["handler"]
            
            # 获取可选参数
            kwargs = {
                k: v for k, v in route.items()
                if k not in ["path", "method", "handler"]
            }
            
            # 注册路由
            endpoint = getattr(self.app, method)
            endpoint(path, **kwargs)(handler)
    
    def mount_service(self, prefix: str, service_app: FastAPI) -> None:
        """挂载服务
        
        Args:
            prefix: 服务前缀
            service_app: 服务应用
        """
        self.app.mount(prefix, service_app)
    
    def get_app(self) -> FastAPI:
        """获取 FastAPI 应用实例"""
        return self.app
    
    def run(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        log_level: str = "info",
        **kwargs
    ) -> None:
        """启动服务器
        
        Args:
            host: 服务器地址
            port: 服务器端口
            log_level: 日志级别
            **kwargs: 其他 uvicorn 参数
        """
        import uvicorn
        
        # 设置默认参数
        default_kwargs = {
            "loop": "auto",
            "http": "auto",
            "timeout_keep_alive": 65,
            "backlog": 2048,
            "limit_concurrency": 1000
        }
        
        # 合并参数
        kwargs = {**default_kwargs, **kwargs}
        
        # 启动服务器
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            log_level=log_level,
            **kwargs
        )
