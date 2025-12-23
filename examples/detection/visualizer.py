"""检测结果可视化工具。

本模块提供了目标检测结果的可视化功能，包括：
1. 在图像上绘制检测框
2. 显示类别标签和置信度
3. 使用不同颜色区分不同类别
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Dict, Any, List, Tuple, Union
import logging
import os

logger = logging.getLogger(__name__)

from infermultix.schemas.results import DetectionResult, BoundingBox

class DetectionVisualizer:
    """检测结果可视化器"""
    
    def __init__(self):
        """初始化可视化器"""
        # 为每个类别生成不同的颜色
        self._colors = {}
        
        # 加载中文字体
        try:
            # Ubuntu 常见中文字体路径
            font_paths = [
                "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",    # 文泉驿微米黑
                "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",      # 文泉驿正黑
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Noto Sans CJK
                "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",  # Droid Sans
                "/usr/share/fonts/truetype/arphic/uming.ttc",        # AR PL UMing
                "/usr/share/fonts/truetype/arphic/ukai.ttc"          # AR PL UKai
            ]
            
            font_found = False
            for font_path in font_paths:
                try:
                    self.font = ImageFont.truetype(font_path, 20)
                    logger.warning(f"使用字体: {font_path}")
                    font_found = True
                    break
                except Exception as e:
                    continue
            
            if not font_found:
                # 如果找不到中文字体，尝试安装
                logger.warning("未找到中文字体，尝试安装文泉驿微米黑...")
                os.system("apt-get update && apt-get install -y fonts-wqy-microhei")
                
                # 再次尝试加载字体
                try:
                    self.font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 20)
                    logger.warning("已安装并加载文泉驿微米黑")
                except:
                    logger.warning("安装字体失败，使用默认字体")
                    self.font = ImageFont.load_default()
                
        except Exception as e:
            logger.warning(f"加载字体失败：{e}")
            self.font = ImageFont.load_default()
    
    def _get_color(self, class_id: int) -> Tuple[int, int, int]:
        """获取类别对应的颜色
        
        Args:
            class_id: 类别ID
            
        Returns:
            Tuple[int, int, int]: RGB颜色
        """
        if class_id not in self._colors:
            # 使用固定的种子以保持颜色一致
            # 确保种子在合理范围内 (0 到 2^32-1)
            seed = abs(hash(str(class_id))) % (2**32 - 1)
            np.random.seed(seed)
            self._colors[class_id] = tuple(map(int, np.random.randint(0, 255, size=3)))
        return self._colors[class_id]
    
    @staticmethod
    def convert_yolo_result(yolo_result: List[Dict], image_id: str = None) -> DetectionResult:
        """将YOLO格式的结果转换为DetectionResult。
        
        Args:
            yolo_result: YOLO格式的检测结果列表
            image_id: 图像ID
            
        Returns:
            DetectionResult: 标准格式的检测结果
        """
        boxes = []
        for box in yolo_result:
            boxes.append(BoundingBox(
                x=box['xyxy'][0],
                y=box['xyxy'][1],
                width=box['xyxy'][2] - box['xyxy'][0],
                height=box['xyxy'][3] - box['xyxy'][1],
                score=box['conf'],
                label=box['name'],
                label_id=box['cls']
            ))
            
        return DetectionResult(
            boxes=boxes,
            image_id=image_id,
            processing_time=0.0  # 注意：这里没有处理时间信息
        )
        
    def draw_boxes(
        self,
        image: np.ndarray,
        result: Union[DetectionResult, List[Dict]],
        min_score: float = 0.3,
        show_label: bool = True,
        show_score: bool = True
    ) -> np.ndarray:
        """在图像上绘制检测框。
        
        Args:
            image: 输入图像，numpy数组格式 (H, W, C)
            result: 检测结果，可以是DetectionResult或YOLO格式的结果列表
            min_score: 最小置信度阈值，低于此值的检测框不显示
            show_label: 是否显示类别标签
            show_score: 是否显示置信度
            
        Returns:
            np.ndarray: 绘制了检测框的图像
        """
        # 如果输入是YOLO格式的结果，先转换
        if isinstance(result, list):
            result = self.convert_yolo_result(result)
        
        # 转换为 PIL Image
        img = Image.fromarray(image)
        draw = ImageDraw.Draw(img)
        
        # 获取图像尺寸
        img_w, img_h = img.size
        # logger.info(f"图像尺寸: width={img_w}, height={img_h}")
        
        # 绘制每个检测框
        for box in result.boxes:
            # 坐标已经是绝对像素坐标
            x1 = box.x
            y1 = box.y
            x2 = box.x + box.width
            y2 = box.y + box.height
            
            logger.info(
                f"绘制检测框: "
                f"x1={x1:.1f}, y1={y1:.1f}, x2={x2:.1f}, y2={y2:.1f}, "
                f"score={box.score:.2f}, label={box.label}"
            )
            
            # 获取颜色，使用 label_id 或 label 的哈希作为类别 ID
            color_id = box.label_id if box.label_id is not None else abs(hash(box.label))
            color = self._get_color(color_id)
            
            # 绘制框
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            
            # 绘制标签
            if show_label or show_score:
                label_text = f"{box.label}" if show_label else ""
                if show_score:
                    label_text += f" {box.score:.2f}"
                # 计算文本大小
                text_bbox = draw.textbbox((0, 0), label_text, font=self.font)
                text_width = text_bbox[2] - text_bbox[0]
                text_height = text_bbox[3] - text_bbox[1]
                
                # 绘制文本背景
                text_bg = [x1, y1 - text_height - 4, x1 + text_width, y1]
                draw.rectangle(text_bg, fill=color)
                
                # 绘制文本
                draw.text((x1, y1 - text_height - 2), label_text, fill=(255, 255, 255), font=self.font)
        
        return np.array(img)
