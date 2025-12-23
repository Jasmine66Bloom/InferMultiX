"""
日志配置模块
"""

import os
import json
import logging
import sys
import time
from typing import Optional, Dict, Any
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from pythonjsonlogger import jsonlogger

class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """自定义JSON格式化器"""
    
    def add_fields(self, log_record: Dict[str, Any], record: logging.LogRecord, message_dict: Dict[str, Any]):
        """添加额外字段"""
        super().add_fields(log_record, record, message_dict)
        
        # 添加时间戳
        log_record['timestamp'] = time.strftime(
            '%Y-%m-%d %H:%M:%S', time.localtime(record.created)
        )
        
        # 添加日志级别
        log_record['level'] = record.levelname
        
        # 添加进程和线程信息
        log_record['process'] = record.process
        log_record['thread'] = record.thread
        
        # 添加代码位置
        log_record['location'] = {
            'file': record.filename,
            'line': record.lineno,
            'function': record.funcName
        }
        
        # 如果有异常信息，添加异常详情
        if record.exc_info:
            log_record['exception'] = {
                'type': record.exc_info[0].__name__,
                'message': str(record.exc_info[1]),
                'traceback': self.formatException(record.exc_info)
            }

def setup_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
    log_format: str = "json",  # "json" or "text"
    rotate_when: str = "midnight"  # 日志轮转时间
) -> logging.Logger:
    """
    配置日志记录器
    
    Args:
        name: 日志记录器名称
        level: 日志级别
        log_file: 日志文件路径，如果不指定则只输出到控制台
        max_bytes: 单个日志文件的最大大小
        backup_count: 保留的日志文件数量
        log_format: 日志格式，支持json和text
        rotate_when: 日志轮转时间，支持S/M/H/D/W0-W6/midnight
    
    Returns:
        logging.Logger: 配置好的日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 清除现有的处理器
    logger.handlers = []
    
    # 创建格式化器
    if log_format == "json":
        formatter = CustomJsonFormatter(
            '%(timestamp)s %(level)s %(name)s %(message)s'
        )
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    # 添加控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 如果指定了日志文件，添加文件处理器
    if log_file:
        # 确保日志目录存在
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        # 根据大小轮转的处理器
        size_handler = RotatingFileHandler(
            f"{log_file}.log",
            maxBytes=max_bytes,
            backupCount=backup_count
        )
        size_handler.setFormatter(formatter)
        logger.addHandler(size_handler)
        
        # 根据时间轮转的处理器
        time_handler = TimedRotatingFileHandler(
            f"{log_file}.daily.log",
            when=rotate_when,
            backupCount=backup_count
        )
        time_handler.setFormatter(formatter)
        logger.addHandler(time_handler)
    
    return logger
