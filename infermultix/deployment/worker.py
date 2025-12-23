"""工作器模块。"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from infermultix.deployment.types import InstanceTuple

logger = logging.getLogger(__name__)

async def create_worker_pool(
    available_instances: List[InstanceTuple],
    data_list: List[Any],
    batch_size: Optional[int] = None,
    **kwargs
) -> Tuple[asyncio.Queue, asyncio.Queue, List[asyncio.Task]]:
    """创建工作器池。
    
    Args:
        available_instances: 可用实例列表
        data_list: 输入数据列表
        batch_size: 批处理大小，如果指定则进行批处理
        **kwargs: 额外参数
        
    Returns:
        Tuple[asyncio.Queue, asyncio.Queue, List[asyncio.Task]]: 
            (任务队列, 结果队列, 工作器任务列表)
            
    Raises:
        RuntimeError: 如果没有可用实例
    """
    if not available_instances:
        raise RuntimeError("没有可用的模型实例")
        
    task_queue = asyncio.Queue()
    result_queue = asyncio.Queue()
    
    # 如果指定了批处理大小，则进行批处理
    if batch_size and batch_size > 1:
        for i in range(0, len(data_list), batch_size):
            batch = data_list[i:i + batch_size]
            await task_queue.put((i, batch))
    else:
        for i, data in enumerate(data_list):
            await task_queue.put((i, data))
            
    # 创建工作器任务
    workers = []
    for instance_tuple in available_instances:
        worker = asyncio.create_task(
            worker_loop(
                instance_tuple=instance_tuple,
                task_queue=task_queue,
                result_queue=result_queue,
                batch_size=batch_size,
                **kwargs
            )
        )
        workers.append(worker)
        
    return task_queue, result_queue, workers
    
async def worker_loop(
    instance_tuple: InstanceTuple,
    task_queue: asyncio.Queue,
    result_queue: asyncio.Queue,
    batch_size: Optional[int] = None,
    **kwargs
) -> None:
    """工作器循环。
    
    Args:
        instance_tuple: 实例元组
        task_queue: 任务队列
        result_queue: 结果队列
        batch_size: 批处理大小
        **kwargs: 额外参数
    """
    instance = instance_tuple.instance
    start_time = time.time()
    tasks_processed = 0
    
    try:
        while True:
            try:
                # 获取任务
                task_id, data = await task_queue.get()
                if task_id is None and data is None:
                    break
                    
                # 获取实例使用权
                if not await instance.acquire():
                    # 如果获取失败，重新放入队列
                    await task_queue.put((task_id, data))
                    await asyncio.sleep(0.1)
                    continue
                    
                try:
                    # 处理任务
                    process_start = time.time()
                    if batch_size and batch_size > 1:
                        result = await process_batch(instance, data, **kwargs)
                    else:
                        result = await process_single(instance, data, **kwargs)
                    process_time = time.time() - process_start
                    
                    # 提交结果
                    await result_queue.put((task_id, result))
                    
                    # 更新统计信息
                    tasks_processed += 1
                    if tasks_processed % 10 == 0:
                        avg_time = (time.time() - start_time) / tasks_processed
                        logger.info(
                            f"Worker stats: "
                            f"instance={instance.instance_id}, "
                            f"processed={tasks_processed}, "
                            f"avg_time={avg_time:.3f}s"
                        )
                finally:
                    # 确保释放实例
                    await instance.release(process_time)
                    
            except asyncio.CancelledError:
                logger.warning(f"Worker cancelled: instance={instance.instance_id}")
                raise
                
            except Exception as e:
                logger.error(
                    f"Worker error: "
                    f"instance={instance.instance_id}, "
                    f"error={e}"
                )
                # 出错时也要确保释放实例
                await instance.release()
                continue
                
            finally:
                task_queue.task_done()
                
    except Exception as e:
        logger.error(f"Worker loop error: instance={instance.instance_id}, error={e}")
        raise
        
    finally:
        # 打印统计信息
        total_time = time.time() - start_time
        if tasks_processed > 0:
            logger.info(
                f"Worker finished: "
                f"instance={instance.instance_id}, "
                f"processed={tasks_processed}, "
                f"avg_time={total_time/tasks_processed:.3f}s"
            )
        else:
            logger.info(
                f"Worker finished: "
                f"instance={instance.instance_id}, "
                f"no tasks processed"
            )
            
async def process_single(instance: Any, data: Any, **kwargs) -> Any:
    """处理单个任务。
    
    Args:
        instance: 模型实例
        data: 输入数据
        **kwargs: 额外参数
        
    Returns:
        Any: 处理结果
    """
    return await instance.predict(data, **kwargs)
    
async def process_batch(instance: Any, batch: List[Any], **kwargs) -> List[Any]:
    """处理批量任务。
    
    Args:
        instance: 模型实例
        batch: 输入数据批次
        **kwargs: 额外参数
        
    Returns:
        List[Any]: 处理结果列表
    """
    if hasattr(instance, 'predict_batch'):
        return await instance.predict_batch(batch, **kwargs)
    else:
        # 使用 asyncio.gather 并行处理
        tasks = []
        for data in batch:
            task = asyncio.create_task(instance.predict(data, **kwargs))
            tasks.append(task)
        return await asyncio.gather(*tasks)
