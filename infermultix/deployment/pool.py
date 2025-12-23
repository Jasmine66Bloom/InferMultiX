"""模型实例池模块。"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Union, AsyncGenerator, Tuple
import time
import threading
import torch

from infermultix.server.model.base import BaseModel
from infermultix.deployment.instance import ModelInstance
from infermultix.deployment.types import InstanceTuple, DeviceType
from infermultix.deployment.worker import create_worker_pool

logger = logging.getLogger(__name__)

class ModelInstancePool:
    """模型实例池，用于管理多个模型实例。"""
    
    def __init__(
        self,
        model_cls: type,
        model_kwargs: Dict[str, Any],
        devices: List[DeviceType],
        num_instances: Optional[int] = None,
        max_instances_per_device: int = 2,
        **kwargs
    ):
        """初始化模型实例池。
        
        Args:
            model_cls: 模型类
            model_kwargs: 模型参数
            devices: 设备列表
            num_instances: 每个设备的实例数量，默认为1
            max_instances_per_device: 每个设备的最大实例数量，默认为2
            **kwargs: 额外参数
        """
        self.model_cls = model_cls
        self.model_kwargs = model_kwargs
        self.devices = devices
        self.num_instances = num_instances or 1
        self.kwargs = kwargs
        self._max_instances_per_device = max_instances_per_device
        
        # 初始化设备状态
        self._device_states = {
            device: {
                'instances': [],  # 该设备上的实例列表
                'active_tasks': 0,  # 当前活跃任务数
                'total_processed': 0,  # 总处理任务数
                'total_time': 0.0,  # 总处理时间
            }
            for device in devices
        }
        self._instance_id = 0
        self._lock = asyncio.Lock()
        
        # Initialize additional required attributes
        self._device_instance_count = {}  # Track instance count per device
        self._instances = []  # List of all instances
        self._cuda_streams = {}  # CUDA streams
        self._model_cache = {}  # Model cache
        
        logger.info(
            f"Created ModelInstancePool: "
            f"devices={devices}, "
            f"num_instances={self.num_instances}, "
            f"max_instances_per_device={max_instances_per_device}"
        )
    
    def _select_device(self) -> Optional[DeviceType]:
        """选择负载最小的设备，确保实例均匀分布"""
        min_load = float('inf')
        min_instances = float('inf')
        selected_device = None
        
        for device, state in self._device_states.items():
            # 首先检查设备上的实例数量
            num_instances = len(state['instances'])
            if num_instances < min_instances:
                min_instances = num_instances
                min_load = state['active_tasks']
                selected_device = device
            # 如果实例数量相同，选择负载最小的设备
            elif num_instances == min_instances and state['active_tasks'] < min_load:
                min_load = state['active_tasks']
                selected_device = device
                
        return selected_device
        
    async def initialize(self) -> None:
        """初始化实例池，确保实例均匀分布在所有设备上。"""
        logger.info(f"正在初始化模型实例池: devices={self.devices}, num_instances={self.num_instances}")
        
        async with self._lock:
            # 计算每个设备应该分配的实例数量
            total_instances = self.num_instances * len(self.devices)
            instances_per_device = total_instances // len(self.devices)
            remaining_instances = total_instances % len(self.devices)
            
            # 均匀分配实例到每个设备
            for i, device in enumerate(self.devices):
                # 如果有剩余实例，多分配一个
                device_instances = instances_per_device + (1 if i < remaining_instances else 0)
                for _ in range(device_instances):
                    if len(self._device_states[device]['instances']) < self._max_instances_per_device:
                        instance = await self._create_instance(device)
                        self._device_states[device]['instances'].append(instance)
                        logger.debug(f"在设备 {device} 上创建实例")
                    
        # 打印每个设备上的实例数量
        for device, state in self._device_states.items():
            logger.info(f"设备 {device} 上的实例数量: {len(state['instances'])}")
    
    async def get_available_instance(self, timeout: Optional[float] = None) -> Optional[InstanceTuple]:
        """获取可用实例，优先选择负载较低的设备上的实例。"""
        start_time = time.time()
        
        while True:
            # 检查超时
            if timeout and time.time() - start_time > timeout:
                logger.warning("获取可用实例超时")
                return None
                
            device = self._select_device()
            if not device:
                logger.error("无可用设备")
                return None
                
            # 尝试获取该设备上的可用实例
            for instance in self._device_states[device]['instances']:
                if await instance.acquire():
                    async with self._lock:
                        self._device_states[device]['active_tasks'] += 1
                        self._instance_id += 1
                        return InstanceTuple(instance=instance, index=self._instance_id)
                    
            # 如果没有可用实例，等待一段时间后重试
            await asyncio.sleep(0.1)
            
    async def release_instance(self, instance: ModelInstance, process_time: float = 0.0) -> None:
        """释放实例并更新统计信息"""
        async with self._lock:
            await instance.release(process_time)
            # 更新设备统计信息
            for device, state in self._device_states.items():
                if instance in state['instances']:
                    state['active_tasks'] = max(0, state['active_tasks'] - 1)
                    state['total_processed'] += 1
                    state['total_time'] += process_time
                    break
                    
    async def parallel_predict(
        self,
        data_list: List[bytes],
        task_id: Optional[str] = None,
        batch_size: int = 4,
        **kwargs
    ) -> List[Any]:
        """并行预测多个数据。"""
        total = len(data_list)
        logger.info(f"开始并行处理 {total} 个数据，batch_size={batch_size}")
        
        results = [None] * total
        tasks = []
        
        # 按批次处理数据
        for batch_start in range(0, total, batch_size):
            batch_end = min(batch_start + batch_size, total)
            batch_indices = list(range(batch_start, batch_end))
            batch_data = [data_list[i] for i in batch_indices]
            
            # 为每个批次创建预测任务
            task = asyncio.create_task(
                self._predict_batch(batch_indices, batch_data, results, task_id=task_id, **kwargs)
            )
            tasks.append(task)
            
            # 每处理20%打印一次进度
            if batch_end % max(1, total // 5) == 0:
                logger.info(f"并行处理进度: {batch_end / total:.1%}")
        
        # 等待所有任务完成
        await asyncio.gather(*tasks)
        logger.info("并行处理完成")
        return results
        
    async def _predict_batch(
        self,
        indices: List[int],
        batch_data: List[bytes],
        results: List[Any],
        task_id: Optional[str] = None,
        **kwargs
    ) -> None:
        """批量预测数据"""
        # 获取可用实例
        instance_tuple = await self.get_available_instance()
        if instance_tuple is None:
            raise RuntimeError("无法获取可用实例")
        
        start_time = time.time()
        process_time = 0.0
        
        try:
            # 使用模型的批处理能力
            if hasattr(instance_tuple.instance.model, 'predict_batch'):
                batch_results = await instance_tuple.instance.model.predict_batch(batch_data, task_id=task_id, **kwargs)
                for idx, result in zip(indices, batch_results):
                    results[idx] = result
            else:
                # 如果模型不支持批处理，则串行处理批次内的数据
                for idx, data in zip(indices, batch_data):
                    results[idx] = await instance_tuple.instance.model.predict(data, task_id=task_id, **kwargs)
            
            process_time = time.time() - start_time
            
        except asyncio.CancelledError:
            logger.debug(f"批处理任务已取消: indices={indices}")
            raise
            
        except Exception as e:
            logger.error(f"批处理预测失败: {e}", exc_info=True)
            raise
            
        finally:
            await self.release_instance(instance_tuple.instance, process_time)
            
    async def stream_predict(
        self,
        data_stream: AsyncGenerator[bytes, None],
        task_id: Optional[str] = None,
        **kwargs
    ) -> AsyncGenerator[Tuple[int, Any], None]:
        """流式预测。确保在多个GPU上均衡分配任务。"""
        buffer_size = kwargs.pop('buffer_size', 4)
        results_buffer: Dict[int, Any] = {}
        next_yield_index = 0
        current_index = 0
        tasks: Dict[int, asyncio.Task] = {}
        processed_count = 0
        
        try:
            logger.info("开始流式处理")
            async for data in data_stream:
                processed_count += 1
                if processed_count % 100 == 0:  # 每处理100个打印一次进度
                    logger.info(f"已处理: {processed_count} 个数据")
                    
                task = asyncio.create_task(
                    self._predict_single_with_index(current_index, data, task_id=task_id, **kwargs)
                )
                tasks[current_index] = task
                current_index += 1
                
                while next_yield_index in results_buffer:
                    yield next_yield_index, results_buffer.pop(next_yield_index)
                    next_yield_index += 1
                
                if len(tasks) >= buffer_size:
                    done, _ = await asyncio.wait(
                        tasks.values(),
                        return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        try:
                            idx, result = await task
                            results_buffer[idx] = result
                            del tasks[idx]
                        except asyncio.CancelledError:
                            logger.debug("任务已取消")
                            continue
                        except Exception as e:
                            logger.error(f"流式处理任务失败: {e}", exc_info=True)
                            continue
            
            if tasks:
                logger.info("等待剩余任务完成")
                for task in asyncio.as_completed(tasks.values()):
                    try:
                        idx, result = await task
                        results_buffer[idx] = result
                    except asyncio.CancelledError:
                        logger.debug("任务已取消")
                        continue
                    except Exception as e:
                        logger.error(f"流式处理任务失败: {e}", exc_info=True)
                        continue
            
            while results_buffer:
                if next_yield_index in results_buffer:
                    yield next_yield_index, results_buffer.pop(next_yield_index)
                    next_yield_index += 1
                else:
                    break
                    
            logger.info(f"流式处理完成，共处理 {processed_count} 个数据")
                    
        except asyncio.CancelledError:
            logger.warning("流式处理被取消")
            raise
            
        except Exception as e:
            logger.error(f"流式处理失败: {e}", exc_info=True)
            raise
            
        finally:
            for task in tasks.values():
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass
                        
    async def cleanup(self) -> None:
        """清理所有实例。"""
        logger.info("开始清理模型实例池")
        async with self._lock:
            for device, state in self._device_states.items():
                for instance in state['instances']:
                    if instance._lock.locked():
                        logger.warning(f"实例仍在使用中: device={device}, instance_id={instance.instance_id}")
                    await instance.release()
            
            # 清理资源
            self._instances.clear()
            self._cuda_streams.clear()
            self._model_cache.clear()
            self._device_instance_count.clear()
            
        logger.info("模型实例池清理完成")
        
    async def __aenter__(self):
        """异步上下文管理器入口。"""
        await self.initialize()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口。"""
        await self.cleanup()
        
    def __len__(self) -> int:
        return len(self._instances)

    async def get_available_instances(self) -> List[InstanceTuple]:
        """获取可用实例列表。"""
        # 按设备分组实例
        device_instances = {}
        for instance in self._instances:
            device = instance.device  # 直接使用 instance.device
            if device not in device_instances:
                device_instances[device] = []
            device_instances[device].append(instance)
            
        # 获取每个设备的可用实例
        available = []
        for device, instances in device_instances.items():
            for instance in instances:
                if not instance.is_busy:
                    available.append(InstanceTuple(
                        instance=instance,
                        index=instance.instance_id  # 使用 index 而不是 instance_id
                    ))
                    
        return available
    
    async def _predict_single(self, index: int, data: bytes, results: List[Any], task_id: Optional[str] = None, **kwargs) -> None:
        """预测单个数据，包含性能统计"""
        instance_tuple = await self.get_available_instance()
        if instance_tuple is None:
            raise RuntimeError("无法获取可用实例")
        
        start_time = time.time()
        process_time = 0.0
        
        try:
            result = await instance_tuple.instance.model.predict(data, task_id=task_id, **kwargs)
            process_time = time.time() - start_time
            results[index] = result
            
        except asyncio.CancelledError:
            logger.debug(f"任务已取消: index={index}")
            raise
            
        except Exception as e:
            logger.error(f"预测失败: {e}")
            raise
        
        finally:
            await self.release_instance(instance_tuple.instance, process_time)
            
    async def _predict_single_with_index(self, index: int, data: bytes, task_id: Optional[str] = None, **kwargs) -> Tuple[int, Any]:
        """预测单个数据，并返回索引和结果。"""
        instance_tuple = await self.get_available_instance()
        if instance_tuple is None:
            raise RuntimeError("无法获取可用实例")
        
        start_time = time.time()
        process_time = 0.0
        
        try:
            result = await instance_tuple.instance.model.predict(data, task_id=task_id, **kwargs)
            process_time = time.time() - start_time
            return index, result
            
        except asyncio.CancelledError:
            logger.debug(f"任务已取消: index={index}")
            raise
            
        except Exception as e:
            logger.error(f"预测失败: {e}")
            raise
            
        finally:
            await self.release_instance(instance_tuple.instance, process_time)
    
    async def _create_instance(self, device: DeviceType) -> ModelInstance:
        """创建新的模型实例。
        
        Args:
            device: 运行设备
            
        Returns:
            ModelInstance: 新创建的实例
        """
        # 检查设备限制
        self._check_device_limit(device)
        
        try:
            # 创建模型
            model = self.model_cls(**self.model_kwargs)
            
            # 如果使用CUDA，分配流
            if device.startswith('cuda'):
                device_id = int(device.split(':')[1]) if ':' in device else 0
                model.stream = self._get_or_create_stream(device_id)
            
            # 创建实例
            instance = ModelInstance(
                model=model,
                instance_id=self._instance_id,
                device=device
            )
            self._instance_id += 1
            
            return instance
            
        except Exception as e:
            # 如果创建失败，减少设备计数
            self._decrease_device_count(device)
            raise
        
    def _get_or_create_stream(self, device_id: int) -> torch.cuda.Stream:
        """获取或创建CUDA流"""
        if device_id not in self._cuda_streams:
            self._cuda_streams[device_id] = torch.cuda.Stream(device=device_id)
        return self._cuda_streams[device_id]
    
    def _get_cached_model(self, model_path: str, device: str) -> Optional[Any]:
        """从缓存获取模型"""
        key = f"{model_path}_{device}"
        return self._model_cache.get(key)
    
    def _cache_model(self, model_path: str, device: str, model: Any) -> None:
        """缓存模型"""
        key = f"{model_path}_{device}"
        self._model_cache[key] = model
    
    def _check_device_limit(self, device: str) -> None:
        """检查设备实例数限制"""
        if device.startswith('cuda'):
            device_id = int(device.split(':')[1]) if ':' in device else 0
            current_count = self._device_instance_count.get(device_id, 0)
            if current_count >= self._max_instances_per_device:
                raise RuntimeError(f"设备 {device} 已达到最大实例数限制 {self._max_instances_per_device}")
            self._device_instance_count[device_id] = current_count + 1
    
    def _decrease_device_count(self, device: str) -> None:
        """减少设备实例计数"""
        if device.startswith('cuda'):
            device_id = int(device.split(':')[1]) if ':' in device else 0
            self._device_instance_count[device_id] = max(0, self._device_instance_count.get(device_id, 0) - 1)
