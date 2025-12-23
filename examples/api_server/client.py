"""客户端实现"""

import aiohttp
import asyncio
import json
from typing import Dict, Any, List, Union, Optional
import logging
from pathlib import Path
import uuid

logger = logging.getLogger(__name__)

class Client:
    """客户端"""
    
    def __init__(self, host: str = "localhost", port: int = 3453, mode: str = "direct"):
        """初始化
        
        Args:
            host: 服务器地址
            port: 服务器端口
        """
        self.base_url = f"http://{host}:{port}/detect/{mode}"
        self.session = None
        
    async def __aenter__(self):
        """异步上下文管理器入口"""
        self.session = aiohttp.ClientSession()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器退出"""
        if self.session:
            await self.session.close()
            
    async def predict(
        self,
        image_paths: Union[str, List[str]],
        **kwargs
    ) -> Dict[str, Any]:
        """单图预测
        
        Args:
            image_paths: 图片路径
            **kwargs: 其他参数
            
        Returns:
            Dict[str, Any]: 预测结果
        """
        if isinstance(image_paths, list):
            raise ValueError("predict 只支持单张图片，多张图片请使用 parallel_predict")
        
        # 准备文件
        data = aiohttp.FormData()
        # 添加请求数据
        data.add_field(
            'request',
            json.dumps({
                'task_id': kwargs.get('task_id', str(uuid.uuid4())),
                'params': kwargs
            }),
            content_type='application/json'
        )
        # 添加图片数据
        data.add_field(
            'data',
            open(image_paths, 'rb'),
            filename=Path(image_paths).name,
            content_type='application/octet-stream'
        )
        
        # 发送请求
        async with self.session.post(
            f"{self.base_url}/predict",
            data=data
        ) as response:
            if response.status != 200:
                raise Exception(f"请求失败，状态码：{response.status}")
            return await response.json()
            
    async def parallel_predict(
        self,
        image_paths: List[str],
        **kwargs
    ) -> Dict[str, Any]:
        """并行预测
        
        Args:
            image_paths: 图片路径列表
            **kwargs: 其他参数
            
        Returns:
            Dict[str, Any]: 预测结果
        """
        # 准备文件
        data = aiohttp.FormData()
        # 添加请求数据
        data.add_field(
            'request',
            json.dumps({
                'task_id': kwargs.get('task_id', str(uuid.uuid4())),
                'params': kwargs
            }),
            content_type='application/json'
        )
        # 添加图片数据
        for i, path in enumerate(image_paths):
            data.add_field(
                f'data_{i}',
                open(path, 'rb'),
                filename=Path(path).name,
                content_type='application/octet-stream'
            )
            
        # 发送请求
        async with self.session.post(
            f"{self.base_url}/parallel_predict",
            data=data
        ) as response:
            if response.status != 200:
                raise Exception(f"请求失败，状态码：{response.status}")
            return await response.json()
            
    async def stream_predict(
        self,
        image_path: str,
        callback: Optional[callable] = None,
        **kwargs
    ) -> None:
        """流式预测
        
        Args:
            image_path: 图片路径
            callback: 回调函数，接收预测结果
            **kwargs: 其他参数
        """
        ws_url = f"ws://{self.base_url.split('://')[-1]}/stream_predict"
        
        # 准备请求数据
        request_data = {
            'task_id': kwargs.get('task_id', str(uuid.uuid4())),
            'params': kwargs
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(ws_url) as ws:
                # 发送请求数据
                await ws.send_json(request_data)
                
                # 发送图片
                with open(image_path, 'rb') as f:
                    await ws.send_bytes(f.read())
                
                # 接收结果
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        result = json.loads(msg.data)
                        if callback:
                            callback(result)
                    elif msg.type == aiohttp.WSMsgType.ERROR:
                        raise Exception(f"WebSocket 错误: {ws.exception()}")
                    elif msg.type == aiohttp.WSMsgType.CLOSED:
                        break
                        
    async def get_metadata(self) -> Dict[str, Any]:
        """获取模型元数据"""
        # 确保移除最后的斜杠，然后分割
        base = self.base_url.rstrip('/').rsplit('/detect/', 1)[0]
        async with self.session.get(f"{base}/metadata") as response:
            if response.status != 200:
                raise Exception(f"请求失败，状态码：{response.status}")
            return await response.json()

    async def check_health(self) -> Dict[str, Any]:
        """检查服务健康状态"""
        base = self.base_url.rstrip('/').rsplit('/detect/', 1)[0]
        async with self.session.get(f"{base}/health") as response:
            if response.status != 200:
                raise Exception(f"请求失败，状态码：{response.status}")
            return await response.json()
            
async def main():
    """示例用法"""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, default=3453)
    parser.add_argument('--mode', choices=['single', 'parallel', 'stream'], default='single')
    parser.add_argument('--images', nargs='+', required=True)
    args = parser.parse_args()
    
    async with Client(args.host, args.port, args.mode) as client:
        # 获取服务信息
        metadata = await client.get_metadata()
        print("模型信息:", metadata)
        
        health = await client.check_health()
        print("服务状态:", health)
        
        # 根据模式选择接口
        if args.mode == 'single':
            result = await client.predict(args.images[0])
        elif args.mode == 'parallel':
            result = await client.parallel_predict(args.images)
        else:  # stream
            def print_result(result):
                print("实时结果:", result)
            await client.stream_predict(args.images[0], callback=print_result)
            return
            
        print("预测结果:", result)

if __name__ == '__main__':
    asyncio.run(main())
