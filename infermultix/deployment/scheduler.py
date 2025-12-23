"""
任务调度模块，负责多实例推理任务的分配和管理。
"""
import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

from .types import InstanceTuple

logger = logging.getLogger(__name__)

class TaskScheduler:
    """任务调度器，负责多实例推理任务的分配和管理。"""
    
    def __init__(self):
        self.instance_queues: Dict[int, asyncio.Queue] = {}
        self.result_queue: Optional[asyncio.Queue] = None
        self.start_event: Optional[asyncio.Event] = None
    
    async def initialize(
        self,
        available_instances: List[InstanceTuple],
        total_tasks: int
    ) -> None:
        """初始化调度器。
        
        Args:
            available_instances: 可用的实例列表
            total_tasks: 总任务数
        """
        self.result_queue = asyncio.Queue()
        self.start_event = asyncio.Event()
        
        # 创建实例队列
        for i, _ in enumerate(available_instances):
            self.instance_queues[i] = asyncio.Queue()
    
    def get_tasks_per_instance(
        self,
        total_tasks: int,
        total_instances: int,
        instance_id: int
    ) -> int:
        """计算每个实例应处理的任务数。
        
        Args:
            total_tasks: 总任务数
            total_instances: 总实例数
            instance_id: 实例ID
            
        Returns:
            int: 该实例应处理的任务数
        """
        base_tasks = total_tasks // total_instances
        return base_tasks + (1 if instance_id < total_tasks % total_instances else 0)
    
    async def distribute_tasks(
        self,
        data_list: List[Any],
        available_instances: List[InstanceTuple]
    ) -> None:
        """分配任务给各个实例。
        
        Args:
            data_list: 待处理的数据列表
            available_instances: 可用的实例列表
        """
        total_tasks = len(data_list)
        total_instances = len(available_instances)
        
        task_index = 0
        for i in range(total_instances):
            # 计算这个实例的任务数
            tasks_for_instance = self.get_tasks_per_instance(
                total_tasks,
                total_instances,
                i
            )
            
            # 分配任务给这个实例
            for _ in range(tasks_for_instance):
                if task_index < total_tasks:
                    await self.instance_queues[i].put(
                        (task_index, data_list[task_index])
                    )
                    task_index += 1
            
            # 添加结束标记
            await self.instance_queues[i].put((None, None))
            
            logger.info(
                f"为实例 {i} 分配了 {tasks_for_instance} 个任务"
            )
    
    def calculate_timeout(
        self,
        remaining_tasks: int,
        base_timeout: float = 30.0,
        min_per_task: float = 2.0,
        max_timeout: float = 300.0
    ) -> float:
        """计算动态超时时间。
        
        Args:
            remaining_tasks: 剩余任务数
            base_timeout: 基础超时时间
            min_per_task: 每个任务的最小时间
            max_timeout: 最大超时时间
            
        Returns:
            float: 计算得到的超时时间
        """
        return min(
            max(base_timeout, remaining_tasks * min_per_task),
            max_timeout
        )
    
    async def get_next_task(
        self,
        worker_id: int,
        tasks_processed: int,
        tasks_per_instance: int
    ) -> Tuple[Optional[int], Optional[Any]]:
        """获取下一个任务。
        
        Args:
            worker_id: 工作器ID
            tasks_processed: 已处理的任务数
            tasks_per_instance: 每个实例的总任务数
            
        Returns:
            Tuple[Optional[int], Optional[Any]]: (任务ID, 任务数据)
        """
        remaining_tasks = tasks_per_instance - tasks_processed
        if remaining_tasks <= 0:
            return None, None
            
        # 计算动态超时时间
        timeout = self.calculate_timeout(remaining_tasks)
        
        try:
            return await asyncio.wait_for(
                self.instance_queues[worker_id].get(),
                timeout=timeout
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"工作器 {worker_id} 等待任务超时, "
                f"已处理 {tasks_processed}/{tasks_per_instance} 个任务, "
                f"超时时间={timeout}秒"
            )
            return None, None
    
    async def put_result(
        self,
        task_id: Optional[int],
        result: Any
    ) -> None:
        """提交任务结果。
        
        Args:
            task_id: 任务ID
            result: 任务结果
        """
        if task_id is not None:
            await self.result_queue.put((task_id, result))
    
    def start(self) -> None:
        """开始处理任务。"""
        if self.start_event:
            self.start_event.set()
    
    @property
    def is_started(self) -> bool:
        """是否已开始处理任务。"""
        return self.start_event.is_set() if self.start_event else False
