"""
任务结果模型定义
"""

from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field
import base64

class BoundingBox(BaseModel):
    """边界框"""
    x: float
    y: float
    width: float
    height: float
    score: float
    label: str
    label_id: Optional[int]

class Mask(BaseModel):
    """分割掩码"""
    rle: str  # Run-Length Encoding
    score: float
    label: str
    label_id: Optional[int]

class DetectionResult(BaseModel):
    """目标检测结果"""
    boxes: List[BoundingBox]
    image_id: Optional[str]
    processing_time: float
    task_id: Optional[str] = Field(None, description="任务ID")

class SegmentationResult(BaseModel):
    """图像分割结果"""
    masks: List[Mask]
    image_id: Optional[str]
    processing_time: float

class ClassificationResult(BaseModel):
    """分类结果"""
    label: str
    label_id: Optional[int]
    score: float
    top_k: Optional[List[Dict[str, Any]]]
    processing_time: float

class GeneratedContent(BaseModel):
    """生成的内容"""
    content_type: str = Field(..., description="内容类型: text/image/video/audio")
    content: Union[str, bytes] = Field(..., description="内容数据")
    format: Optional[str] = Field(None, description="文件格式，如png/jpg/mp4/wav")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据")
    
    def encode_content(self) -> Dict[str, Any]:
        """编码内容为可序列化格式"""
        if isinstance(self.content, bytes):
            return {
                "content_type": self.content_type,
                "content": base64.b64encode(self.content).decode('utf-8'),
                "format": self.format,
                "metadata": self.metadata,
                "encoding": "base64"
            }
        return {
            "content_type": self.content_type,
            "content": self.content,
            "format": self.format,
            "metadata": self.metadata,
            "encoding": "utf8"
        }
    
    @classmethod
    def from_text(cls, text: str, metadata: Optional[Dict[str, Any]] = None) -> 'GeneratedContent':
        """从文本创建"""
        return cls(
            content_type="text",
            content=text,
            format="txt",
            metadata=metadata or {}
        )
    
    @classmethod
    def from_image(cls, image_data: bytes, format: str = "png", metadata: Optional[Dict[str, Any]] = None) -> 'GeneratedContent':
        """从图像创建"""
        return cls(
            content_type="image",
            content=image_data,
            format=format,
            metadata=metadata or {}
        )
    
    @classmethod
    def from_video(cls, video_data: bytes, format: str = "mp4", metadata: Optional[Dict[str, Any]] = None) -> 'GeneratedContent':
        """从视频创建"""
        return cls(
            content_type="video",
            content=video_data,
            format=format,
            metadata=metadata or {}
        )
    
    @classmethod
    def from_audio(cls, audio_data: bytes, format: str = "wav", metadata: Optional[Dict[str, Any]] = None) -> 'GeneratedContent':
        """从音频创建"""
        return cls(
            content_type="audio",
            content=audio_data,
            format=format,
            metadata=metadata or {}
        )

class GenerationResult(BaseModel):
    """生成结果"""
    content: List[GeneratedContent] = Field(..., description="生成的内容列表")
    prompt: Optional[str] = Field(None, description="生成提示词")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="生成参数")
    processing_time: float = Field(..., description="处理时间")
    
    def encode(self) -> Dict[str, Any]:
        """编码为可序列化格式"""
        return {
            "content": [c.encode_content() for c in self.content],
            "prompt": self.prompt,
            "parameters": self.parameters,
            "processing_time": self.processing_time
        }

class ChatMessage(BaseModel):
    """聊天消息"""
    role: str
    content: str
    name: Optional[str]

class ChatResult(BaseModel):
    """聊天结果"""
    messages: List[ChatMessage]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    processing_time: float

class VQAResult(BaseModel):
    """视觉问答结果"""
    answer: str
    confidence: float
    alternatives: Optional[List[Dict[str, float]]]
    processing_time: float

class OCRResult(BaseModel):
    """OCR结果"""
    text: str
    boxes: List[Dict[str, Any]]
    confidence: float
    processing_time: float

class ASRResult(BaseModel):
    """语音识别结果"""
    text: str
    segments: List[Dict[str, Any]]
    language: str
    confidence: float
    processing_time: float

class TTSResult(BaseModel):
    """语音合成结果"""
    audio_format: str
    sample_rate: int
    duration: float
    processing_time: float
