"""YOLOv8 HTTP API 服务"""

import os
import logging
from pathlib import Path
from infermultix.server.config.settings import ServiceConfig, ModelConfig, ResourceConfig
from infermultix.server.service.model import ModelService
from infermultix.server.service.app import ServiceApp
from infermultix.utils.logger import setup_logger
from examples.detection.yolo_model import YOLOModel

# 配置日志
logger = logging.getLogger("yolo_server")
setup_logger("yolo_server", level=logging.INFO)

def create_app():
    """创建服务应用"""
    # 查找模型文件
    model_path = "yolov8n.pt"
    if not os.path.exists(model_path):
        model_path = str(Path(__file__).parent / model_path)
    if not os.path.exists(model_path):
        model_path = str(Path(__file__).parent.parent / model_path)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: yolov8n.pt")
        
    logger.info(f"加载模型: {model_path}")
    
    # 创建服务应用
    app = ServiceApp(
        config=ServiceConfig(cors_origins=["*"]),
        title="YOLOv8 Detection API",
        description="""YOLOv8目标检测API服务，支持多种推理方式：
        
        1. 直接推理：单个实例处理请求，适合低延迟场景
        2. 单实例推理：自动负载均衡，适合一般场景
        3. 并行推理：多实例并行处理，适合大批量场景
        4. 流式推理：实时返回结果，适合视频流场景""",
        version="1.0.0",
        routes=[]
    )
    
    # 创建模型配置
    model_config = ModelConfig(
        name="yolov8n",
        version="1.0.0",
        model_kwargs={"model_path": model_path}
    )
    
    # 1. 直接推理服务 - 单实例，无批处理，适合低延迟场景
    try:
        direct_service = ModelService(
            model_class=YOLOModel,
            model_config=model_config,
            service_config=ServiceConfig(
                resource=ResourceConfig(
                    devices=["cuda:0"],
                    num_replicas=1,
                    batch_size=1
                )
            )
        )
        app.mount_service("/detect/direct", direct_service.app)
        logger.info("创建直接推理服务成功")
    except Exception as e:
        logger.error(f"创建直接推理服务失败: {e}", exc_info=True)
    
    # 2. 单实例服务 - 单实例，小批量处理，适合一般场景
    try:
        single_service = ModelService(
            model_class=YOLOModel,
            model_config=model_config,
            service_config=ServiceConfig(
                resource=ResourceConfig(
                    devices=["cuda:0"],
                    num_replicas=1,
                    batch_size=4
                )
            )
        )
        app.mount_service("/detect/single", single_service.app)
        logger.info("创建单实例服务成功")
    except Exception as e:
        logger.error(f"创建单实例服务失败: {e}", exc_info=True)
    
    # 3. 并行服务 - 多实例，大批量处理，适合高吞吐量场景
    try:
        parallel_service = ModelService(
            model_class=YOLOModel,
            model_config=model_config,
            service_config=ServiceConfig(
                resource=ResourceConfig(
                    devices=["cuda:0"],
                    num_replicas=2,
                    batch_size=32
                )
            )
        )
        app.mount_service("/detect/parallel", parallel_service.app)
        logger.info("创建并行服务成功")
    except Exception as e:
        logger.error(f"创建并行服务失败: {e}", exc_info=True)
    
    # 4. 流式服务 - 多实例，无批处理，适合实时流处理
    try:
        stream_service = ModelService(
            model_class=YOLOModel,
            model_config=model_config,
            service_config=ServiceConfig(
                resource=ResourceConfig(
                    devices=["cuda:0"],
                    num_replicas=2,
                    batch_size=1
                )
            )
        )
        app.mount_service("/detect/stream", stream_service.app)
        logger.info("创建流式服务成功")
    except Exception as e:
        logger.error(f"创建流式服务失败: {e}", exc_info=True)
    
    return app

def main():
    """主函数"""
    import argparse
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="YOLOv8 HTTP API 服务")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="服务器地址")
    parser.add_argument("--port", type=int, default=3453, help="服务器端口")
    args = parser.parse_args()
    
    # 创建应用
    app = create_app()
    
    # 打印服务信息
    print("\n" + "=" * 60)
    print(" YOLOv8 HTTP API 服务")
    print("=" * 60)
    print("\n[可用服务]")
    for mode in ["direct", "single", "parallel", "stream"]:
        print(f"- {mode.title()}推理服务: http://{args.host}:{args.port}/detect/{mode}/predict")
    print("\n[其他地址]")
    print(f"- API文档: http://{args.host}:{args.port}/docs")
    print("=" * 60 + "\n")
    
    # 启动服务器
    app.run(host=args.host, port=args.port)

if __name__ == "__main__":
    main()
