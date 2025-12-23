"""
模型服务实现
"""

import logging
import time
import socket
from typing import Dict, Any, Optional, List, Type, Tuple
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, JSONResponse
import asyncio
from collections import defaultdict
from prometheus_client import Counter, Histogram, start_http_server
import json
import base64

from infermultix.server.model.base import BaseModel
from infermultix.server.service.app import ServiceApp
from infermultix.server.config.settings import ServiceConfig, ModelConfig
from infermultix.deployment.pool import ModelInstancePool
from infermultix.schemas.response import Response
from infermultix.schemas.request import Request as RequestSchema
from infermultix.schemas.enums import ErrorCode, ModelStatus
from infermultix.server.middleware import RequestFormatAdapterMiddleware
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger(__name__)

# 指标定义
REQUEST_COUNT = Counter('model_request_total', 'Total model requests', ['model', 'endpoint'])
REQUEST_LATENCY = Histogram('model_request_latency_seconds', 'Request latency', ['model', 'endpoint'])
BATCH_SIZE = Histogram('model_batch_size', 'Batch size distribution', ['model'])
REQUEST_SUCCESS = Counter('model_request_success_total', 'Total model request success', ['model', 'endpoint'])
REQUEST_FAILURE = Counter('model_request_failure_total', 'Total model request failure', ['model', 'endpoint'])

# 监控服务器状态
_MONITOR_SERVER_STARTED = False
_MONITOR_SERVER_PORT = None


def _find_free_port(start_port: int = 8001, max_attempts: int = 100) -> Optional[int]:
    """查找可用的端口
    
    Args:
        start_port: 起始端口号
        max_attempts: 最大尝试次数
    
    Returns:
        找到的可用端口号，如果没找到则返回 None
    """
    for port in range(start_port, start_port + max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('', port))
                return port
        except OSError:
            continue
    return None


class ModelService:
    """模型服务"""
    
    def __init__(
        self,
        model_class: Type[BaseModel],
        model_config: ModelConfig,
        service_config: ServiceConfig
    ):
        """初始化
        
        Args:
            model_class: 模型类
            model_config: 模型配置
            service_config: 服务配置
        """
        self.model_class = model_class
        self.model_config = model_config
        self.service_config = service_config
        
        # 创建模型实例池
        self.pool = ModelInstancePool(
            model_cls=model_class,
            model_kwargs=model_config.model_kwargs,
            devices=service_config.resource.devices,
            num_instances=service_config.resource.num_replicas,
            max_instances_per_device=service_config.resource.max_replicas_per_device
        )
        
        # 创建生命周期管理器
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            # 启动服务
            logger.info(f"Initializing {model_class.__name__} service...")
            await self.start()
            logger.info(f"{model_class.__name__} service initialized successfully")
            yield
            # 停止服务
            logger.info(f"Stopping {model_class.__name__} service...")
            await self.stop()
            logger.info(f"{model_class.__name__} service stopped successfully")
        
        # 创建 FastAPI 应用
        self.app = FastAPI(
            title=f"{model_class.__name__} Service",
            description=f"Model service for {model_class.__name__}",
            version=model_config.version,
            lifespan=lifespan
        )
        
        # 添加请求格式转换中间件
        self.app.add_middleware(RequestFormatAdapterMiddleware)
        
        # 设置 CORS
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # 启动监控服务器
        if service_config.monitor.enable:
            self._setup_monitoring()
        
        # 存储 WebSocket 连接
        self.active_connections = defaultdict(set)
        # 存储任务结果
        self.task_results = {}
        
        # 注册路由
        self._register_routes()
    
    def _setup_monitoring(self) -> None:
        """设置监控"""
        global _MONITOR_SERVER_STARTED, _MONITOR_SERVER_PORT
        
        if not _MONITOR_SERVER_STARTED:
            # 查找可用端口
            port = _find_free_port()
            if port is None:
                logger.warning("Failed to find a free port for Prometheus metrics server")
                return
                
            try:
                # 在可用端口启动 Prometheus 指标服务器
                start_http_server(port)
                _MONITOR_SERVER_STARTED = True
                _MONITOR_SERVER_PORT = port
                logger.info(f"Started Prometheus metrics server on port {port}")
            except Exception as e:
                logger.warning(f"Failed to start Prometheus metrics server: {e}")
                # 即使启动失败也继续运行，因为指标收集仍然可以工作
                pass
        else:
            logger.info(f"Using existing Prometheus metrics server on port {_MONITOR_SERVER_PORT}")

    def _register_routes(self) -> None:
        """注册路由"""
        # 获取模型元数据
        @self.app.get("/metadata")
        async def get_metadata():
            """获取模型元数据"""
            return Response(
                code=ErrorCode.SUCCESS,
                message="Get model metadata successfully",
                data=self.model_class.get_metadata()
            )
            
        # 健康检查
        @self.app.get("/health")
        async def check_health():
            """检查服务健康状态"""
            return Response(
                code=ErrorCode.SUCCESS,
                message="Model service is healthy",
                data={
                    "status": "ok",
                    "model": {
                        "name": self.model_config.name,
                        "version": self.model_config.version,
                        "devices": self.service_config.resource.devices,
                        "num_replicas": self.service_config.resource.num_replicas,
                        "batch_size": self.service_config.resource.batch_size
                    }
                }
            )
            
        # WebSocket 连接路由
        @self.app.websocket("/ws/{client_id}")
        async def websocket_endpoint(websocket: WebSocket, client_id: str):
            await websocket.accept()
            self.active_connections[client_id].add(websocket)
            try:
                while True:
                    await websocket.receive_text()  # 保持连接活跃
            except WebSocketDisconnect:
                self.active_connections[client_id].remove(websocket)
                if not self.active_connections[client_id]:
                    del self.active_connections[client_id]

        # 单个推理路由
        @self.app.post("/predict")
        async def predict(
            request: RequestSchema,
            background_tasks: BackgroundTasks,
            raw_request: Request
        ) -> Response:
            """单个推理"""
            return await self._handle_prediction(request, background_tasks, raw_request)

        # 并发推理路由
        @self.app.post("/parallel_predict")
        async def parallel_predict(
            requests: List[RequestSchema],
            background_tasks: BackgroundTasks,
            raw_request: Request
        ) -> Response:
            """并发推理"""
            try:
                request_data = raw_request.state.standard_request
                if not request_data:
                    raise RuntimeError("No request data found")

                # 创建任务并立即返回
                task_id = request_data["task_id"]
                client_id = request_data.get("client_id")
                batch_data = request_data["data"]
                params = request_data.get("params", {})

                # 启动并发任务
                background_tasks.add_task(
                    self._process_parallel_prediction,
                    batch_data=batch_data,
                    task_id=task_id,
                    client_id=client_id,
                    params=params
                )

                return JSONResponse({
                    "status": True,
                    "task_id": task_id,
                    "message": "Batch task accepted"
                })

            except Exception as e:
                logger.error(f"并发预测失败: {e}")
                REQUEST_FAILURE.labels(self.model_config.name, "parallel_predict").inc()
                return JSONResponse({
                    "status": False,
                    "error_code": -1,
                    "error_msg": str(e)
                }, status_code=500)

        # 流式推理路由
        @self.app.websocket("/stream_predict/{client_id}")
        async def stream_predict(websocket: WebSocket, client_id: str):
            """流式推理"""
            await websocket.accept()
            try:
                while True:
                    # 接收请求数据
                    data = await websocket.receive_json()
                    task_id = data.get("task_id")
                    image_data = base64.b64decode(data["data"])
                    params = data.get("params", {})

                    try:
                        # 获取可用实例
                        instance_tuple = await self.pool.get_available_instance()
                        if not instance_tuple:
                            await websocket.send_json({
                                "task_id": task_id,
                                "status": "error",
                                "error": "No available instance"
                            })
                            continue

                        try:
                            # 执行预测
                            result = await instance_tuple.instance.predict(
                                data=image_data,
                                task_id=task_id,
                                **params
                            )

                            # 发送结果
                            await websocket.send_json({
                                "task_id": task_id,
                                "status": "completed",
                                "result": result
                            })

                        finally:
                            # 释放实例
                            await self.pool.release_instance(instance_tuple)

                    except Exception as e:
                        logger.error(f"流式预测失败: task_id={task_id}, error={e}")
                        await websocket.send_json({
                            "task_id": task_id,
                            "status": "error",
                            "error": str(e)
                        })

            except WebSocketDisconnect:
                logger.info(f"Client {client_id} disconnected from stream")

    async def _handle_prediction(
        self,
        request: RequestSchema,
        background_tasks: BackgroundTasks,
        raw_request: Request
    ) -> Response:
        """处理单个预测请求"""
        start_time = time.time()
        REQUEST_COUNT.labels(self.model_config.name, "predict").inc()
        
        try:
            # 从原始请求对象获取标准请求数据
            request_data = raw_request.state.standard_request
            if not request_data:
                logger.error("请求中没有找到标准请求数据")
                raise RuntimeError("No request data found")
            
            # 使用标准请求数据
            params = request_data.get("params", {})
            if isinstance(params, dict):
                params = {k: v for k, v in params.items() if v is not None}
            
            # 创建任务并立即返回
            task_id = request_data["task_id"]
            client_id = request_data.get("client_id")
            
            # 启动异步任务
            background_tasks.add_task(
                self._process_prediction,
                data=request_data["data"],
                task_id=task_id,
                client_id=client_id,
                params=params
            )
            
            return JSONResponse({
                "status": True,
                "task_id": task_id,
                "message": "Task accepted"
            })
            
        except Exception as e:
            logger.error(f"预测失败: {e}")
            REQUEST_FAILURE.labels(self.model_config.name, "predict").inc()
            return JSONResponse({
                "status": False,
                "error_code": -1,
                "error_msg": str(e)
            }, status_code=500)

    async def _process_prediction(self, data: bytes, task_id: str, client_id: str, params: dict) -> None:
        """处理预测任务"""
        try:
            # 获取可用实例
            instance_tuple = await self.pool.get_available_instance()
            if not instance_tuple:
                error_msg = "没有可用的模型实例"
                await self._notify_client(client_id, {
                    "task_id": task_id,
                    "status": "error",
                    "error": error_msg
                })
                return
                
            try:
                # 执行预测
                result = await instance_tuple.instance.predict(
                    data=data,
                    task_id=task_id,
                    **params
                )
                
                # 存储结果
                self.task_results[task_id] = result
                
                # 通知客户端
                await self._notify_client(client_id, {
                    "task_id": task_id,
                    "status": "completed",
                    "result": result
                })
                
            finally:
                # 释放实例
                await self.pool.release_instance(instance_tuple)
                
            # 记录指标
            process_time = time.time() - time.time()
            REQUEST_LATENCY.labels(self.model_config.name, "predict").observe(process_time)
            REQUEST_SUCCESS.labels(self.model_config.name, "predict").inc()
            
        except Exception as e:
            logger.error(f"处理预测任务失败: task_id={task_id}, error={e}")
            REQUEST_FAILURE.labels(self.model_config.name, "predict").inc()
            await self._notify_client(client_id, {
                "task_id": task_id,
                "status": "error",
                "error": str(e)
            })

    async def _process_parallel_prediction(
        self,
        batch_data: List[bytes],
        task_id: str,
        client_id: str,
        params: dict
    ) -> None:
        """处理并发预测任务"""
        try:
            # 获取多个可用实例
            instances = []
            results = []
            
            # 尝试获取足够的实例
            for _ in range(len(batch_data)):
                instance_tuple = await self.pool.get_available_instance()
                if instance_tuple:
                    instances.append(instance_tuple)
                
            if not instances:
                await self._notify_client(client_id, {
                    "task_id": task_id,
                    "status": "error",
                    "error": "No available instances"
                })
                return
                
            try:
                # 创建预测任务
                tasks = []
                for i, data in enumerate(batch_data):
                    if i < len(instances):
                        # 如果有足够的实例，使用不同实例
                        instance = instances[i].instance
                    else:
                        # 如果实例不够，复用已有实例
                        instance = instances[i % len(instances)].instance
                        
                    task = instance.predict(
                        data=data,
                        task_id=f"{task_id}_{i}",
                        **params
                    )
                    tasks.append(task)
                
                # 并发执行所有任务
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                # 处理结果
                processed_results = []
                for i, result in enumerate(results):
                    if isinstance(result, Exception):
                        processed_results.append({
                            "status": "error",
                            "error": str(result),
                            "index": i
                        })
                    else:
                        processed_results.append({
                            "status": "completed",
                            "result": result,
                            "index": i
                        })
                
                # 存储结果
                self.task_results[task_id] = processed_results
                
                # 通知客户端
                await self._notify_client(client_id, {
                    "task_id": task_id,
                    "status": "completed",
                    "results": processed_results
                })
                
            finally:
                # 释放所有实例
                for instance_tuple in instances:
                    await self.pool.release_instance(instance_tuple)
                    
        except Exception as e:
            logger.error(f"处理并发预测任务失败: task_id={task_id}, error={e}")
            await self._notify_client(client_id, {
                "task_id": task_id,
                "status": "error",
                "error": str(e)
            })

    async def _notify_client(self, client_id: str, message: dict) -> None:
        """通知客户端任务状态"""
        if not client_id:
            return
            
        connections = self.active_connections.get(client_id, set())
        if not connections:
            return
            
        for websocket in connections:
            try:
                await websocket.send_json(message)
            except Exception as e:
                logger.error(f"发送消息到客户端失败: {e}")
                try:
                    connections.remove(websocket)
                except KeyError:
                    pass

    def _get_metrics(self) -> Dict[str, Any]:
        """获取指标数据"""
        return {
            "request_count": {
                "predict": REQUEST_COUNT.labels(self.model_config.name, "predict")._value.get(),
                "parallel_predict": REQUEST_COUNT.labels(self.model_config.name, "parallel_predict")._value.get(),
                "stream_predict": REQUEST_COUNT.labels(self.model_config.name, "stream_predict")._value.get()
            },
            "average_latency": {
                "predict": REQUEST_LATENCY.labels(self.model_config.name, "predict")._sum.get() / 
                          max(REQUEST_LATENCY.labels(self.model_config.name, "predict")._count.get(), 1),
                "parallel_predict": REQUEST_LATENCY.labels(self.model_config.name, "parallel_predict")._sum.get() /
                                max(REQUEST_LATENCY.labels(self.model_config.name, "parallel_predict")._count.get(), 1),
                "stream_predict": REQUEST_LATENCY.labels(self.model_config.name, "stream_predict")._sum.get() /
                                max(REQUEST_LATENCY.labels(self.model_config.name, "stream_predict")._count.get(), 1)
            },
            "average_batch_size": BATCH_SIZE.labels(self.model_config.name)._sum.get() /
                                max(BATCH_SIZE.labels(self.model_config.name)._count.get(), 1)
        }
    
    async def _cleanup_cache(self) -> None:
        """清理过期缓存"""
        # TODO: 实现缓存清理逻辑
        pass
    
    async def start(self) -> None:
        """启动服务"""
        logger.info(f"Starting {self.model_class.__name__} service...")
        await self.pool.initialize()
        logger.info(f"{self.model_class.__name__} service started successfully")
        
        # 预热模型
        if self.service_config.resource.warmup_samples:
            await self._warmup()
    
    async def _warmup(self) -> None:
        """预热模型"""
        logger.info("Warming up model...")
        try:
            for sample in self.service_config.resource.warmup_samples:
                await self.pool.parallel_predict([sample])
            logger.info("Model warmup completed")
        except Exception as e:
            logger.error(f"Model warmup failed: {e}", exc_info=True)
    
    async def stop(self) -> None:
        """停止服务"""
        logger.info(f"Stopping {self.model_class.__name__} service...")
        await self.pool.cleanup()
        logger.info(f"{self.model_class.__name__} service stopped successfully")
