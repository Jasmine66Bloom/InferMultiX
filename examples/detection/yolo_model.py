"""YOLOv8 目标检测模型封装。"""

# 标准库导入
import io
import time
import logging
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
import threading
import cv2

# 第三方库导入
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO

# 项目内导入
from infermultix.server.model.base import BaseModel as BaseServerModel, ModelMetadata
from infermultix.schemas.enums import TaskType, DataType, ModelStatus
from infermultix.schemas.results import DetectionResult, BoundingBox

logger = logging.getLogger(__name__)


@dataclass
class YOLOConfig:
    """YOLO模型配置。
    
    Args:
        model_path: 模型路径
        conf_thres: 置信度阈值，默认 0.25
        iou_thres: NMS IOU阈值，默认 0.45
        device: 设备，默认 'cuda:0'
    """
    model_path: Union[str, Path]
    conf_thres: float = 0.25
    iou_thres: float = 0.45
    device: str = 'cuda:0'
    
    def __post_init__(self):
        """验证配置参数。"""
        if not isinstance(self.model_path, (str, Path)):
            raise TypeError(f"模型路径必须是字符串或Path对象: {self.model_path}")
            
        if not (0 <= self.conf_thres <= 1):
            raise ValueError(f"置信度阈值必须在 [0,1] 范围内: {self.conf_thres}")
            
        if not (0 <= self.iou_thres <= 1):
            raise ValueError(f"IOU阈值必须在 [0,1] 范围内: {self.iou_thres}")


class YOLOModel(BaseServerModel):
    """YOLOv8 目标检测模型封装。"""
    
    # COCO数据集的80个类别名称（中文）
    CLASS_NAMES: Dict[int, str] = {
        0: "人", 1: "自行车", 2: "汽车", 3: "摩托车", 4: "飞机",
        5: "公交车", 6: "火车", 7: "卡车", 8: "船", 9: "红绿灯",
        10: "消防栓", 11: "停止标志", 12: "停车计时器", 13: "长凳",
        14: "鸟", 15: "猫", 16: "狗", 17: "马", 18: "羊", 19: "牛",
        20: "大象", 21: "熊", 22: "斑马", 23: "长颈鹿", 24: "背包",
        25: "雨伞", 26: "手提包", 27: "领带", 28: "手提箱", 29: "飞盘",
        30: "滑雪板", 31: "滑雪板", 32: "运动球", 33: "风筝", 34: "棒球棒",
        35: "棒球手套", 36: "滑板", 37: "冲浪板", 38: "网球拍", 39: "瓶子",
        40: "红酒杯", 41: "杯子", 42: "叉子", 43: "刀", 44: "勺子",
        45: "碗", 46: "香蕉", 47: "苹果", 48: "三明治", 49: "橙子",
        50: "西兰花", 51: "胡萝卜", 52: "热狗", 53: "披萨", 54: "甜甜圈",
        55: "蛋糕", 56: "椅子", 57: "沙发", 58: "盆栽", 59: "床",
        60: "餐桌", 61: "厕所", 62: "显示器", 63: "笔记本", 64: "鼠标",
        65: "遥控器", 66: "键盘", 67: "手机", 68: "微波炉", 69: "烤箱",
        70: "烤面包机", 71: "水槽", 72: "冰箱", 73: "书", 74: "时钟",
        75: "花瓶", 76: "剪刀", 77: "泰迪熊", 78: "吹风机", 79: "牙刷"
    }
    
    def __init__(
        self,
        model_path: Union[str, Path],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        device: str = 'cuda:0',
        instance_id: Optional[int] = None,
        **kwargs
    ):
        """初始化 YOLOv8 模型。
        
        Args:
            model_path: 模型路径
            conf_thres: 置信度阈值，默认 0.25
            iou_thres: NMS IOU阈值，默认 0.45
            device: 设备，默认 'cuda:0'
            instance_id: 实例ID，用于标识不同的模型实例
            **kwargs: 其他参数
        """
        # 创建模型配置
        model_config = {
            'model_path': model_path,
            'conf_thres': conf_thres,
            'iou_thres': iou_thres,
            'device': device,
            **kwargs
        }
        
        # 调用父类初始化
        super().__init__(model_config=model_config)
        
        # 保存配置
        self.config = YOLOConfig(
            model_path=model_path,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            device=device
        )
        self._instance_id = instance_id if instance_id is not None else id(self)
        
        # 设置日志
        logger.info(
            f"创建YOLOModel实例: "
            f"instance_id={self._instance_id}, "
            f"device={device}, "
            f"model_path={model_path}, "
            f"conf_thres={conf_thres}, "
            f"iou_thres={iou_thres}"
        )
    
    # 实现抽象方法
    def _initialize(self) -> None:
        """初始化模型。"""
        try:
            # 加载模型
            self.model = YOLO(str(self.config.model_path), task='detect')  # 明确指定任务类型
            self.model.conf = self.config.conf_thres
            self.model.iou = self.config.iou_thres
            
            # 移动到指定设备
            self.model.to(self.config.device)
            
            # 确保模型在正确的设备上
            device_type = self.config.device.split(':')[0]
            if hasattr(self.model, 'model'):
                model_device = next(self.model.model.parameters()).device.type
                if model_device != device_type:
                    raise RuntimeError(f"模型未正确加载到设备 {self.config.device}")
            
            # 设置 CUDA 相关配置
            if self.config.device.startswith('cuda'):
                self.use_fp16 = True  # 使用半精度加速
            else:
                self.use_fp16 = False
            
            # 验证模型
            dummy_input = torch.randn(1, 3, 64, 64).to(self.config.device)
            with torch.no_grad():
                _ = self.model(dummy_input)
            
            self._initialized = True
            logger.info(f"模型初始化成功: instance_id={self._instance_id}")
            
        except Exception as e:
            self._error_message = str(e)
            logger.error(f"模型初始化失败: instance_id={self._instance_id}, error={e}")
            raise
    
    async def _cleanup(self) -> None:
        """清理资源"""
        if hasattr(self, 'model'):
            del self.model
            
    def _predict(self, data: bytes, **kwargs) -> List[Dict]:
        """实际的推理逻辑。
        
        Args:
            data: 图片二进制数据
            **kwargs: 额外参数
            
        Returns:
            List[Dict]: YOLO格式的预测结果
            
        Raises:
            RuntimeError: 如果预测失败
        """
        try:
            # 预处理
            image, orig_size = self._preprocess_image(data)
            
            # 推理
            with torch.no_grad():
                result = self.model(image)[0]  # 只取第一个结果
            
            # 后处理
            boxes = self._postprocess_boxes(result, orig_size)
            return boxes
            
        except Exception as e:
            logger.error(
                f"预测失败: instance_id={self._instance_id}\n"
                f"- Error: {str(e)}\n"
                f"- Model initialized: {self._initialized}\n"
                f"- Has model: {hasattr(self, 'model')}\n"
                f"- Device: {self.config.device}"
            )
            raise RuntimeError(f"预测失败: {e}")

    async def predict(self, data: bytes, **kwargs) -> DetectionResult:
        """预测单张图片。
        
        Args:
            data: 图片二进制数据
            **kwargs: 额外参数
            
        Returns:
            DetectionResult: 标准格式的预测结果
            
        Raises:
            RuntimeError: 如果预测失败
        """
        # 确保模型已初始化
        if not self._initialized:
            raise RuntimeError("模型未初始化，请先调用 initialize()")
            
        try:
            # 记录开始时间
            start_time = time.perf_counter()
            
            # 执行预测（已经包含了后处理）
            boxes = await asyncio.to_thread(self._predict, data, **kwargs)
            
            # 计算处理时间
            processing_time = time.perf_counter() - start_time
            
            # 返回标准格式结果
            return DetectionResult(
                boxes=boxes,
                processing_time=processing_time,
                image_id=kwargs.get('image_id'),
                task_id=kwargs.get('task_id')  # 从请求参数中获取 task_id
            )
            
        except Exception as e:
            logger.error(f"预测失败: instance_id={self._instance_id}, error={e}")
            raise RuntimeError(f"预测失败: {e}")

    def _postprocess_boxes(
        self,
        result: Any,
        orig_size: Tuple[int, int]
    ) -> List[BoundingBox]:
        """后处理检测框。
        
        Args:
            result: 模型输出结果
            orig_size: 原始图片尺寸
            
        Returns:
            List[BoundingBox]: 检测框列表
        """
        boxes = []
        for box in result.boxes:
            # 获取坐标
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            # 计算宽高
            width = x2 - x1
            height = y2 - y1
            
            # 获取类别和置信度
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            
            # 创建检测框对象
            boxes.append(
                BoundingBox(
                    x=float(x1),
                    y=float(y1),
                    width=float(width),
                    height=float(height),
                    label_id=cls_id,
                    label=result.names[cls_id],
                    score=conf
                )
            )
            
        return boxes
        
    def _preprocess_image(self, image_bytes: bytes) -> Tuple[Image.Image, Tuple[int, int]]:
        """预处理图片。
        
        Args:
            image_bytes: 图片二进制数据
            
        Returns:
            Tuple[Image.Image, Tuple[int, int]]: (预处理后的图片, 原始图片尺寸)
            
        Raises:
            RuntimeError: 如果预处理失败
        """
        try:
            # 解码图片
            image = Image.open(io.BytesIO(image_bytes))
            image = image.convert('RGB')
            orig_size = image.size
            
            # 直接返回 PIL Image，让模型自己处理预处理
            return image, orig_size
                
        except Exception as e:
            raise RuntimeError(f"图片预处理失败: {e}")
            
    def _get_metadata(self) -> ModelMetadata:
        """获取模型元数据"""
        return self.get_metadata()

    def get_metadata(self) -> ModelMetadata:
        """获取模型元数据"""
        return ModelMetadata(
            name="YOLOv8",
            version="1.0",
            task_type=TaskType.DETECTION,
            input_type=DataType.IMAGE,
            output_type=DataType.IMAGE,  # 目标检测的输出是带有标注框的图片
            batch_support=False,
            device=self.config.device,
            description="YOLOv8 目标检测模型",
            parameters={
                "conf_thres": self.config.conf_thres,
                "iou_thres": self.config.iou_thres
            }
        )
