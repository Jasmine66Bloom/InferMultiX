"""
路由配置管理模块
"""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class RouteConfig:
    """路由配置类
    
    用于管理服务的路由配置，包括基础路径、服务路径和API前缀等。
    
    Example:
        ```python
        # 创建路由配置
        route_config = RouteConfig(base_path="/detect")
        
        # 添加服务
        route_config.add_service("direct")
        route_config.add_service("parallel")
        
        # 获取服务路径
        direct_path = route_config.get_service_path("direct")  # "/detect/direct"
        
        # 获取API前缀
        direct_prefix = route_config.get_api_prefix("direct")  # "/direct"
        
        # 获取服务端点
        direct_endpoints = route_config.get_endpoints("direct")
        ```
    """
    
    base_path: str
    """基础路径，例如 "/detect" """
    
    def __post_init__(self):
        """初始化路由映射"""
        self._services = {}  # 服务名称到路径的映射
    
    def add_service(self, service_name: str) -> None:
        """添加服务路由
        
        Args:
            service_name: 服务名称
        """
        if service_name in self._services:
            raise ValueError(f"服务已存在: {service_name}")
        self._services[service_name] = True
    
    def get_service_path(self, service_name: str) -> str:
        """获取服务完整路径
        
        Args:
            service_name: 服务名称
            
        Returns:
            str: 服务完整路径，例如 "/detect/direct"
            
        Raises:
            ValueError: 如果服务不存在
        """
        if service_name not in self._services:
            raise ValueError(f"服务不存在: {service_name}")
        return f"{self.base_path}/{service_name}"
    
    def get_api_prefix(self, service_name: str) -> str:
        """获取服务API前缀
        
        Args:
            service_name: 服务名称
            
        Returns:
            str: 服务API前缀，例如 "/direct"
            
        Raises:
            ValueError: 如果服务不存在
        """
        if service_name not in self._services:
            raise ValueError(f"服务不存在: {service_name}")
        return f"/{service_name}"
    
    def get_endpoints(self, service_name: str) -> Dict[str, str]:
        """获取服务所有端点
        
        Args:
            service_name: 服务名称
            
        Returns:
            Dict[str, str]: 端点字典，包含 predict、health、metrics 等
            
        Raises:
            ValueError: 如果服务不存在
        """
        service_path = self.get_service_path(service_name)
        return {
            "predict": f"{service_path}/predict",
            "health": f"{service_path}/health",
            "metrics": f"{service_path}/metrics"
        }
    
    def get_all_services(self) -> Dict[str, Dict[str, str]]:
        """获取所有服务的端点信息
        
        Returns:
            Dict[str, Dict[str, str]]: 服务名称到端点的映射
        """
        return {
            name: self.get_endpoints(name)
            for name in self._services
        }
