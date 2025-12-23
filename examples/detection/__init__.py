"""YOLOv8 目标检测示例。

此模块展示了如何使用 infermultix 框架部署 YOLOv8 目标检测模型。
"""

from .yolo_model import YOLOModel
from .visualizer import DetectionVisualizer

__all__ = ['YOLOModel', 'DetectionVisualizer']
