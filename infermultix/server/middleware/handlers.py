"""
统一中间件处理
"""

import time
import logging
from typing import Dict, Callable, List
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response as StarletteResponse
from infermultix.server.config.settings import ServiceConfig
from infermultix.schemas.response import Response
from infermultix.schemas.enums import ErrorCode

logger = logging.getLogger(__name__)


class ErrorHandlerMiddleware(BaseHTTPMiddleware):
    """错误处理中间件"""
    
    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint
    ) -> StarletteResponse:
        """处理请求"""
        try:
            response = await call_next(request)
            return response
        except Exception as e:
            logger.error(f"Request failed: {e}", exc_info=True)
            return Response(
                status=False,
                error_code=ErrorCode.INTERNAL_ERROR,
                error_msg=str(e),
                data=None
            ).dict()


class CacheMiddleware(BaseHTTPMiddleware):
    """缓存中间件"""
    
    def __init__(self, app: FastAPI, config: ServiceConfig):
        """初始化
        
        Args:
            app: FastAPI 应用
            config: 服务配置
        """
        super().__init__(app)
        self.config = config
        self._cache: Dict[str, tuple] = {}  # (value, expire_time)
    
    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint
    ) -> StarletteResponse:
        """处理请求"""
        if not self.config.cache.enable:
            return await call_next(request)
        
        # 生成缓存键
        cache_key = f"{request.method}:{request.url.path}"
        
        # 检查缓存
        if cache_key in self._cache:
            value, expire_time = self._cache[cache_key]
            if time.time() < expire_time:
                return value
            else:
                del self._cache[cache_key]
        
        # 执行请求
        response = await call_next(request)
        
        # 更新缓存
        if response.status_code == 200:
            self._cache[cache_key] = (
                response,
                time.time() + self.config.cache.ttl
            )
        
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """限流中间件"""
    
    def __init__(self, app: FastAPI, config: ServiceConfig):
        """初始化
        
        Args:
            app: FastAPI 应用
            config: 服务配置
        """
        super().__init__(app)
        self.config = config
        self._requests: Dict[str, List[float]] = {}  # client_ip: [timestamp, ...]
    
    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint
    ) -> StarletteResponse:
        """处理请求"""
        if not self.config.rate_limit.enable:
            return await call_next(request)
        
        # 获取客户端 IP
        client_ip = request.client.host if request.client else "unknown"
        
        # 清理过期记录
        now = time.time()
        if client_ip in self._requests:
            self._requests[client_ip] = [
                ts for ts in self._requests[client_ip]
                if now - ts < self.config.rate_limit.window
            ]
        
        # 检查是否超过限制
        if client_ip in self._requests:
            if len(self._requests[client_ip]) >= self.config.rate_limit.max_requests:
                return Response(
                    status=False,
                    error_code=ErrorCode.RATE_LIMIT_EXCEEDED,
                    error_msg="请求过于频繁，请稍后再试",
                    data=None
                ).dict()
        
        # 记录请求
        if client_ip not in self._requests:
            self._requests[client_ip] = []
        self._requests[client_ip].append(now)
        
        return await call_next(request)


def setup_middlewares(app: FastAPI, config: ServiceConfig) -> None:
    """设置中间件
    
    Args:
        app: FastAPI 应用
        config: 服务配置
    """
    # 添加 CORS 中间件（放在最前面处理跨域）
    if config.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    # 添加错误处理中间件（第二个处理错误）
    app.add_middleware(ErrorHandlerMiddleware)
    
    # 添加限流中间件
    if config.rate_limit.enable:
        app.add_middleware(
            RateLimitMiddleware,
            config=config
        )
    
    # 添加缓存中间件
    if config.cache.enable:
        app.add_middleware(
            CacheMiddleware,
            config=config
        )
    
    # 添加请求格式转换中间件（放在最后，确保其他中间件已处理）
    from infermultix.server.middleware.request_format_adapter import RequestFormatAdapterMiddleware
    app.add_middleware(RequestFormatAdapterMiddleware)
