"""
物体识别服务
使用轻量级YOLO模型进行物体检测
"""
import os
import logging
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import cv2
from PIL import Image

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logging.warning("❌ 未安装ultralytics库，物体识别功能将不可用")

logger = logging.getLogger(__name__)

class ObjectRecognitionService:
    def __init__(self, config: dict):
        """
        初始化物体识别服务
        :param config: 配置字典
        """
        self.config = config
        self.model = None
        self.model_path = None
        self.class_names = []
        
        # 初始化模型
        self._init_model()
    
    def _init_model(self):
        """初始化YOLO模型"""
        if not YOLO_AVAILABLE:
            logger.error("❌ 无法初始化物体识别服务：缺少ultralytics库")
            return
        
        try:
            # 获取模型目录
            model_dir = Path(self.config.get("cache_dir", "models"))
            model_name = self.config.get("model_name", "yolov8n.pt")
            self.model_path = model_dir / model_name
            
            # 检查模型是否存在于指定目录
            if not self.model_path.exists():
                # 检查模型是否存在于根目录
                root_model_path = Path(model_name)
                if root_model_path.exists():
                    logger.info(f"� 发现根目录模型，正在移动到指定目录...")
                    import shutil
                    shutil.move(str(root_model_path), str(self.model_path))
                    logger.info(f"📦 模型已移动到：{self.model_path}")
                else:
                    logger.info(f"�📥 下载轻量级YOLOv8模型：{model_name}")
                    # 下载轻量级模型（nano版本，适合CPU）
                    self.model = YOLO(model_name)
                    # 保存模型到指定目录
                    self.model.export(format="onnx", imgsz=320, save_dir=str(model_dir))
                    # 确保模型被保存到正确位置
                    if not self.model_path.exists():
                        # 查找导出的模型文件
                        for f in model_dir.iterdir():
                            if f.name.startswith("yolov8n") and f.name.endswith(".pt"):
                                import shutil
                                shutil.move(str(f), str(self.model_path))
                                logger.info(f"📦 已将导出的模型移动到：{self.model_path}")
                                break
                    logger.info(f"✅ 模型下载完成，保存到：{self.model_path}")
            
            # 加载模型（无论之前是移动还是下载）
            logger.info(f"📦 加载模型：{self.model_path}")
            self.model = YOLO(self.model_path)
            
            # 获取类别名称
            self.class_names = self.model.names
            logger.info(f"✅ 物体识别服务初始化完成，支持 {len(self.class_names)} 种物体")
            
        except Exception as e:
            logger.error(f"❌ 初始化物体识别服务失败：{e}")
            self.model = None
    
    def detect_objects(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        检测图片中的物体
        :param image: 输入图片（numpy数组）
        :return: 物体检测结果列表
        """
        if self.model is None:
            return []
        
        try:
            # 执行物体检测，使用适合CPU的参数
            results = self.model(
                image,
                imgsz=320,  # 缩小输入尺寸，提高速度
                conf=0.3,   # 降低置信度阈值，减少误检
                iou=0.45,   # IoU阈值
                device="cpu",  # 使用CPU
                half=False,   # 不使用半精度
                max_det=10,   # 限制检测数量，提高速度
                stream=False  # 不使用流式处理
            )
            
            objects = []
            # 打印所有检测结果，包括过滤掉的
            logger.debug(f"📋 原始检测结果：")
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # 获取检测结果
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = self.class_names[class_id]
                    
                    logger.debug(f"   - {class_name}: 置信度={confidence:.3f}, 位置=({x1},{y1})-({x2},{y2})")
                    
                    # 降低置信度阈值，提高检测灵敏度
                    if confidence >= 0.2:
                        objects.append({
                            "class_id": class_id,
                            "class_name": class_name,
                            "confidence": confidence,
                            "bbox": [x1, y1, x2, y2],
                            "area": (x2 - x1) * (y2 - y1)
                        })
            
            logger.info(f"✅ 检测到 {len(objects)} 个物体")
            return objects
            
        except Exception as e:
            logger.error(f"❌ 物体检测失败：{e}")
            return []
    
    def get_scene_description(self, objects: List[Dict[str, Any]]) -> str:
        """
        根据物体检测结果生成场景描述
        :param objects: 物体检测结果列表
        :return: 场景描述文本
        """
        if not objects:
            return "未检测到明显物体"
        
        # 统计主要物体
        object_counts = {}
        for obj in objects:
            class_name = obj["class_name"]
            object_counts[class_name] = object_counts.get(class_name, 0) + 1
        
        # 生成场景描述
        scene_desc = "场景中包含："
        for i, (class_name, count) in enumerate(object_counts.items()):
            if count > 1:
                scene_desc += f"{count}个{class_name}"
            else:
                scene_desc += f"{class_name}"
            
            if i < len(object_counts) - 1:
                scene_desc += "、"
        
        return scene_desc

# 测试代码
if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO)
    
    # 测试物体识别服务
    config = {
        "cache_dir": Path(__file__).parent.parent.parent / "models",
        "model_name": "yolov8n.pt"
    }
    
    object_service = ObjectRecognitionService(config)
    
    # 测试检测功能
    # 创建一个简单的测试图片
    test_image = np.zeros((640, 480, 3), dtype=np.uint8)
    
    # 添加一个简单的矩形
    cv2.rectangle(test_image, (100, 100), (300, 300), (255, 0, 0), 2)
    
    # 检测物体
    objects = object_service.detect_objects(test_image)
    logger.info(f"测试检测结果：{objects}")
    
    # 生成场景描述
    scene_desc = object_service.get_scene_description(objects)
    logger.info(f"测试场景描述：{scene_desc}")