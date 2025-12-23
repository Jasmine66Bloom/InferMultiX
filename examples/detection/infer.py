"""YOLOv8 多实例推理示例。

此脚本展示了如何使用多个 YOLOv8 模型实例进行本地推理。主要功能：
1. 支持多个模型实例并行推理
2. 自动负载均衡
3. 批量处理图片
4. 可视化检测结果

使用方法：
    python infer.py \\
        --model yolov8n.pt \\
        --input images \\
        --output results \\
        --devices cuda:0 cuda:1 \\
        --num-replicas 2 \\
        --batch-size 4 \\
        --save-viz
"""

import os
os.environ['YOLO_VERBOSE'] = 'False'

import asyncio
import logging
import sys
import argparse
from typing import List
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
import time
import io
from tqdm import tqdm

from yolo_model import YOLOModel, YOLOConfig
from visualizer import DetectionVisualizer
from infermultix.deployment.pool import ModelInstancePool
from infermultix.schemas.results import DetectionResult
from infermultix.utils.logger import setup_logger

# 配置根日志记录器
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。
    
    Returns:
        argparse.Namespace: 解析后的参数
    """
    parser = argparse.ArgumentParser(description="YOLOv8 多实例推理")
    
    parser.add_argument('--model', type=str, required=True,
                      help='YOLOv8 模型路径')
    parser.add_argument('--input', type=str, required=True,
                      help='输入图片目录')
    parser.add_argument('--output', type=str, required=True,
                      help='输出目录')
    parser.add_argument('--devices', type=str, nargs='+', default=['cpu'],
                      help='设备列表，例如：cuda:0 cuda:1')
    parser.add_argument('--num-replicas', type=int, default=1,
                      help='每个设备的模型实例数量')
    parser.add_argument('--batch-size', type=int, default=1,
                      help='批处理大小，默认为1')
    parser.add_argument('--save-viz', action='store_true',
                      help='是否保存可视化结果')
    parser.add_argument('--conf-thres', type=float, default=0.25,
                      help='置信度阈值，默认0.25')
    parser.add_argument('--iou-thres', type=float, default=0.45,
                      help='NMS IOU阈值，默认0.45')
    
    return parser.parse_args()


def get_gpu_info():
    """获取GPU信息"""
    gpu_utils = []
    gpu_mems = []
    gpu_names = []
    num_devices = 0
    
    try:
        import pynvml
        pynvml.nvmlInit()
        num_devices = pynvml.nvmlDeviceGetCount()
        for i in range(num_devices):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            gpu_utils.append(util.gpu)
            gpu_mems.append(mem.used / 1024 / 1024)  # 转换为MB
            gpu_names.append(name.decode('utf-8'))
    except:
        pass
        
    return {
        'num_devices': num_devices,
        'utils': gpu_utils,
        'mems': gpu_mems,
        'names': gpu_names
    }

def format_performance_data(results: dict, num_images: int, num_gpus: int, batch_size: int, current_time: str = None):
    """格式化性能数据"""
    if current_time is None:
        current_time = time.strftime("%Y-%m-%d_%H-%M-%S")
        
    lines = []
    
    # 基础配置信息
    config_info = [
        "测试配置:",
        f"测试时间: {current_time}",
        f"总图片数: {num_images:,}",
        f"GPU数量: {num_gpus}",
        f"批处理大小: {batch_size}",
        f"CUDA版本: {torch.version.cuda}",
        f"PyTorch版本: {torch.__version__}"
    ]
    
    # 获取GPU信息
    gpu_info = get_gpu_info()
    if gpu_info['names']:
        for i, name in enumerate(gpu_info['names']):
            config_info.append(f"GPU {i}: {name}")
    
    lines.extend(config_info)
    
    # 表格标题
    table_header = [
        "\n性能对比:",
        "| 推理方案 | 总时间(s) | 每张耗时(ms) | FPS | 吞吐量(img/s) | 加速比 | 并行效率 |",
        "|----------|-----------|--------------|-----|--------------|---------|-----------|"
    ]
    lines.extend(table_header)
    
    # 方法名称映射
    methods = {
        'direct': '直接推理',
        'single': '单实例推理 (infermultix)',
        'parallel': '并行推理 (infermultix)',
        'stream': '流式推理 (infermultix)'
    }
    
    # 计算基准性能
    base_time = results['direct']['time']
    base_fps = num_images / base_time
    
    for method, result in results.items():
        if result is None:
            continue
            
        time_val = result['time']
        per_image_time = (time_val / num_images) * 1000
        fps = num_images / time_val
        throughput = result['throughput']
        speedup = fps / base_fps
        efficiency = (speedup / num_gpus * 100) if method != 'direct' else 100.0
        
        method_name = f"{methods[method]}"
        
        row = (f"| {method_name:<30} | {time_val:>9.2f} | {per_image_time:>12.2f} | "
               f"{fps:>3.1f} | {throughput:>12.2f} | {speedup:>7.2f}x | {efficiency:>7.1f}% |")
        lines.append(row)
    
    # 添加总结信息
    lines.append("")
    best_method = min([(method, result['time']) for method, result in results.items() if result is not None],
                     key=lambda x: x[1])
    lines.append(f"最优方案: {methods[best_method[0]]} (耗时: {best_method[1]:.2f}s)")
    
    if results['direct'] is not None:
        direct_time = results['direct']['time']
        best_time = best_method[1]
        total_speedup = direct_time / best_time
        lines.append(f"总体优化效果: 从 {direct_time:.2f}s 优化到 {best_time:.2f}s，整体加速 {total_speedup:.2f}x")
    
    return lines

def save_performance_results(results: dict, num_images: int, num_gpus: int, batch_size: int, save_path: str):
    """保存性能测试结果到文件"""
    current_time = time.strftime("%Y-%m-%d_%H-%M-%S")
    lines = format_performance_data(results, num_images, num_gpus, batch_size, current_time)
    
    # 保存到文件
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    logger.info(f"性能测试结果已保存到: {save_path}")

def print_performance_comparison(results: dict, num_images: int, num_gpus: int, batch_size: int):
    """打印所有方法的性能对比表格"""
    lines = format_performance_data(results, num_images, num_gpus, batch_size)
    
    # 打印到控制台
    for line in lines:
        logger.info(line)
    logger.info("")


async def main():
    args = parse_args()
    
    # 获取所有图片路径
    if os.path.isdir(args.input):
        image_paths = [
            os.path.join(args.input, f)
            for f in os.listdir(args.input)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ]
    else:
        image_paths = [args.input]
        
    if not image_paths:
        logger.error("没有找到任何图片")
        return
        
    # 读取所有图片数据
    image_bytes = []
    for image_path in image_paths:
        try:
            with open(image_path, 'rb') as f:
                image_bytes.append(f.read())
        except Exception as e:
            logger.error(f"读取图片失败 {image_path}: {e}")
            continue
            
    if not image_bytes:
        logger.error("没有成功读取任何图片")
        return
        
    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    
    # 性能测试结果
    perf_results = {}
    
    # 1. 直接推理（单GPU，无框架）
    logger.warning("\n=== 直接推理性能测试 ===")
    try:
        # 加载模型
        model_load_start = time.perf_counter()
        model = YOLO(args.model)
        model.conf = args.conf_thres
        model.iou = args.iou_thres
        model.to(args.devices[0])
        model_load_time = time.perf_counter() - model_load_start
        
        # 推理
        infer_start = time.perf_counter()
        for image_data in tqdm(image_bytes, desc="直接推理"):
            result = model(Image.open(io.BytesIO(image_data)))
        infer_time = time.perf_counter() - infer_start
        
        perf_results['direct'] = {
            'time': infer_time,
            'throughput': len(image_bytes)/infer_time
        }
    except Exception as e:
        logger.error(f"直接推理失败: {e}")
        perf_results['direct'] = None
        
    # 2. 单实例推理（infermultix）
    logger.warning("\n=== 单实例推理性能测试 ===")
    try:
        # 加载模型
        model_load_start = time.perf_counter()
        config = YOLOConfig(
            model_path=args.model,
            conf_thres=args.conf_thres,
            iou_thres=args.iou_thres,
            device=args.devices[0]  # 第一个设备用于配置
        )
        pool = ModelInstancePool(
            model_cls=YOLOModel,
            model_kwargs=config.__dict__,
            devices=args.devices,  # 使用所有指定的设备
            num_instances=2,  # 每个设备创建2个实例
            max_instances_per_device=2  # 每个设备最多2个实例
        )
        await pool.initialize()
        model_load_time = time.perf_counter() - model_load_start
        
        # 推理
        infer_start = time.perf_counter()
        pbar = tqdm(total=len(image_bytes), desc="单实例推理")
        for image_data in image_bytes:
            instance_tuple = await pool.get_available_instance()
            if not instance_tuple:
                raise RuntimeError("No available instance")
                
            try:
                result = await instance_tuple.instance.predict(
                    image_data,
                    task_id=str(int(time.time() * 1000))  # 使用毫秒时间戳作为任务ID
                )
                pbar.update(1)
            finally:
                await instance_tuple.instance.release()
        pbar.close()
        infer_time = time.perf_counter() - infer_start
                
        perf_results['single'] = {
            'time': infer_time,
            'throughput': len(image_bytes)/infer_time
        }
        await pool.cleanup()
    except Exception as e:
        logger.error(f"单实例推理失败: {e}")
        perf_results['single'] = None
        
    # 3. 并行推理（infermultix）
    logger.warning("\n=== 并行推理性能测试 ===")
    try:
        # 加载模型
        model_load_start = time.perf_counter()
        config = YOLOConfig(
            model_path=args.model,
            conf_thres=args.conf_thres,
            iou_thres=args.iou_thres,
            device=args.devices[0]
        )
        pool = ModelInstancePool(
            model_cls=YOLOModel,
            model_kwargs=config.__dict__,
            devices=args.devices,
            num_instances=args.num_replicas
        )
        await pool.initialize()
        model_load_time = time.perf_counter() - model_load_start
        
        # 推理
        infer_start = time.perf_counter()
        results = await pool.parallel_predict(
            image_bytes,
            task_id=str(int(time.time() * 1000))  # 使用毫秒时间戳作为任务ID
        )
        infer_time = time.perf_counter() - infer_start
        
        perf_results['parallel'] = {
            'time': infer_time,
            'throughput': len(image_bytes)/infer_time,
            'results': results
        }
        await pool.cleanup()
        
    except Exception as e:
        logger.error(f"并行推理失败: {e}")
        perf_results['parallel'] = None
        
    # 4. 流式推理（infermultix）
    logger.warning("\n=== 流式推理性能测试 ===")
    try:
        # 加载模型
        model_load_start = time.perf_counter()
        config = YOLOConfig(
            model_path=args.model,
            conf_thres=args.conf_thres,
            iou_thres=args.iou_thres,
            device=args.devices[0]
        )
        pool = ModelInstancePool(
            model_cls=YOLOModel,
            model_kwargs=config.__dict__,
            devices=args.devices,
            num_instances=args.num_replicas
        )
        await pool.initialize()
        model_load_time = time.perf_counter() - model_load_start
        
        # 推理
        infer_start = time.perf_counter()
        
        # 创建异步生成器
        async def image_generator():
            for img in image_bytes:
                yield img
        
        # 保存结果用于可视化
        results = []
        async for _, result in pool.stream_predict(
            image_generator(),
            task_id=str(int(time.time() * 1000))  # 使用毫秒时间戳作为任务ID
        ):
            results.append(result)
        infer_time = time.perf_counter() - infer_start
        
        perf_results['stream'] = {
            'time': infer_time,
            'throughput': len(image_bytes)/infer_time,
            'results': results  # 保存结果
        }
        await pool.cleanup()
    except Exception as e:
        logger.error(f"流式推理失败: {e}")
        perf_results['stream'] = None
            
    # 保存性能结果到文件
    save_path = os.path.join(args.output, f'performance_results_{time.strftime("%Y%m%d_%H%M%S")}.md')
    save_performance_results(
        results=perf_results,
        num_images=len(image_bytes),
        num_gpus=len(args.devices),
        batch_size=args.batch_size,
        save_path=save_path
    )
    
    # 打印性能对比
    print_performance_comparison(
        results=perf_results,
        num_images=len(image_bytes),
        num_gpus=len(args.devices),
        batch_size=args.batch_size
    )
            
    # 保存可视化结果
    if args.save_viz and 'stream' in perf_results and perf_results['stream'] is not None:
        logger.warning("\n=== 生成可视化结果 ===")
        os.makedirs(args.output, exist_ok=True)
        visualizer = DetectionVisualizer()
        
        # 获取流式预测的结果
        stream_results = perf_results['stream']['results']
        
        pbar = tqdm(enumerate(image_bytes), desc="保存可视化结果", total=len(image_bytes))
        for idx, image_data in pbar:
            # 读取原始图片
            image = np.array(Image.open(io.BytesIO(image_data)))
            
            # 绘制检测框，visualizer会自动处理格式转换
            output_image = visualizer.draw_boxes(
                image,
                stream_results[idx],
                min_score=0.3,
                show_label=True,
                show_score=True
            )
            
            # 保存结果
            output_path = os.path.join(
                args.output,
                os.path.splitext(os.path.basename(image_paths[idx]))[0] + "_viz.jpg"
            )
            Image.fromarray(output_image).save(output_path)
        pbar.close()


if __name__ == "__main__":
    asyncio.run(main())
