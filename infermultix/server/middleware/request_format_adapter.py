"""请求格式转换中间件。

此中间件用于将简化的请求格式转换为框架标准格式。
简化格式:
{
    "task_id": "123",
    "data": <binary_data>,  # 二进制图像数据
    "params": {
        "conf_thres": 0.25,
        "iou_thres": 0.45
    }
}
"""

import json
import time
import base64
import logging
from typing import Dict, Any
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response, JSONResponse
from starlette.datastructures import UploadFile
from infermultix.schemas.request import Request as StandardRequest

logger = logging.getLogger(__name__)

class RequestFormatAdapterMiddleware(BaseHTTPMiddleware):
    """请求格式转换中间件"""
    
    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """处理请求
        
        Args:
            request: 原始请求
            call_next: 下一个处理函数
            
        Returns:
            Response: 响应
        """
        task_id = None
        
        if not request.url.path.endswith("/predict"):
            return await call_next(request)
            
        try:
            # 检查内容类型
            content_type = request.headers.get("content-type", "").lower()
            logger.info(f"收到请求: content_type={content_type}, path={request.url.path}")
            
            # 对于 multipart/form-data 请求，使用表单处理
            if "multipart/form-data" in content_type:
                try:
                    # 预先读取表单数据
                    form = await request.form()
                    
                    # 获取请求参数
                    request_data = form.get('request')
                    if not request_data:
                        raise ValueError("Missing 'request' field in form data")
                        
                    # 解析 JSON 数据
                    try:
                        data = json.loads(request_data)
                    except json.JSONDecodeError as e:
                        raise ValueError(f"Invalid JSON in request field: {e}")
                    
                    task_id = data.get("task_id", str(int(time.time() * 1000)))
                    
                    # 获取图片数据
                    image_data = []
                    for key, value in form.items():
                        if key.startswith('data'):  
                            if isinstance(value, bytes):
                                image_data.append(value)
                            elif hasattr(value, 'file'):
                                content = await value.read()
                                # 验证图片格式
                                if not content.startswith((b'\xff\xd8\xff', b'\x89PNG\r\n\x1a\n')):
                                    raise ValueError("Invalid image format. Only JPEG and PNG are supported.")
                                image_data.append(content)
                            else:
                                raise ValueError(f"Unsupported image data type: {type(value)}")
                    
                    if not image_data:
                        raise ValueError("No image data found in form")
                        
                    # 设置标准请求数据
                    standard_request = {
                        "task_id": task_id,
                        "data": image_data[0] if len(image_data) == 1 else image_data,
                        "params": data.get("params", {})
                    }
                    
                    request.state.standard_request = standard_request
                    
                except Exception as e:
                    logger.error(f"处理 multipart/form-data 失败: {e}", exc_info=True)
                    raise ValueError(f"Failed to process multipart/form-data: {str(e)}")
            
            # 处理 JSON 请求
            elif "application/json" in content_type:
                try:
                    body = await request.body()
                    if not body:
                        raise ValueError("Empty request body")
                        
                    data = json.loads(body)
                    task_id = data.get("task_id", str(int(time.time() * 1000)))
                    request.state.standard_request = {
                        "task_id": task_id,
                        "data": data.get("data"),
                        "params": data.get("params", {})
                    }
                except Exception as e:
                    logger.error(f"处理 JSON 失败: {e}", exc_info=True)
                    raise ValueError(f"Failed to process JSON: {str(e)}")
            
            # 不支持的内容类型
            else:
                raise ValueError(f"Unsupported content type: {content_type}")
            
            # 继续处理请求
            response = await call_next(request)
            
            # 如果是JSON响应，添加task_id
            if isinstance(response, JSONResponse) and task_id:
                try:
                    response_data = json.loads(response.body)
                    if isinstance(response_data, dict):
                        response_data["task_id"] = task_id
                        return JSONResponse(
                            content=response_data,
                            status_code=response.status_code,
                            headers=dict(response.headers)
                        )
                except Exception as e:
                    logger.error(f"处理响应失败: {e}", exc_info=True)
            
            return response
            
        except Exception as e:
            logger.error(f"请求处理失败: {e}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content={
                    "status": False,
                    "error_code": 500,
                    "error_msg": str(e),
                    "data": None
                }
            )
