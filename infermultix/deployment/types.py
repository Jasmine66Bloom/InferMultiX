"""基础类型定义。"""

from dataclasses import dataclass
from typing import Any, Dict, TypeVar, Union, Optional

# 类型变量
T = TypeVar('T')

@dataclass
class InstanceTuple:
    """模型实例元组，用于表示一个实例及其在池中的索引。"""
    instance: Any  # ModelInstance，使用Any避免循环导入
    index: int    # 实例在池中的索引

# 常用类型别名
MetricsDict = Dict[str, Union[int, float, str, None]]
DeviceType = str
ModelConfig = Dict[str, Any]
OptionalInt = Optional[int]
