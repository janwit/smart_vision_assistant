"""
图像处理工具函数
"""
import base64
import cv2
import numpy as np
from PIL import Image
from io import BytesIO
from typing import Optional, Tuple, Union
import logging

logger = logging.getLogger(__name__)

def decode_base64_image(image_data: str) -> Optional[Image.Image]:
    """
    解码图片数据，支持base64和URL格式
    
    Args:
        image_data: base64编码的图片字符串或图片URL
        
    Returns:
        PIL.Image对象或None
    """
    try:
        # 检查是否是URL
        if image_data.startswith('http://') or image_data.startswith('https://'):
            logger.debug(f"处理URL图片: {image_data}")
            import requests
            response = requests.get(image_data, timeout=10)
            response.raise_for_status()
            # 先打开原始图片获取格式信息
            image_bytes = BytesIO(response.content)
            original_image = Image.open(image_bytes)
            # 保存格式信息
            image_format = original_image.format
            # 转换为RGB
            image = original_image.convert('RGB')
            # 恢复格式信息
            image.format = image_format
        else:
            # 处理base64格式
            # 移除可能的data:image前缀
            if 'base64,' in image_data:
                # 尝试从data:image前缀中提取格式
                prefix_part = image_data.split('base64,')[0]
                if 'data:image/' in prefix_part:
                    # 格式如: data:image/jpeg;base64,...
                    format_part = prefix_part.split('data:image/')[1]
                    if ';' in format_part:
                        image_format = format_part.split(';')[0].upper()
                    else:
                        image_format = format_part.upper()
                else:
                    image_format = None
                # 获取base64数据
                image_data = image_data.split('base64,')[1]
            else:
                image_format = None
            
            # 解码base64
            image_bytes = base64.b64decode(image_data)
            
            # 先打开原始图片获取格式信息
            original_image = Image.open(BytesIO(image_bytes))
            # 如果从前缀中没有提取到格式，则使用原始图片的格式
            if image_format is None:
                image_format = original_image.format
            # 转换为RGB
            image = original_image.convert('RGB')
            # 恢复格式信息
            image.format = image_format
        
        logger.debug(f"图片解码成功，尺寸: {image.size}, 格式: {image.format}")
        return image
        
    except Exception as e:
        logger.error(f"图片解码失败: {e}")
        return None

def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """PIL Image转换为numpy数组"""
    return np.array(image)

def numpy_to_pil(array: np.ndarray) -> Image.Image:
    """numpy数组转换为PIL Image"""
    return Image.fromarray(array)

def resize_image(image: np.ndarray, max_size: int = 1024) -> np.ndarray:
    """
    调整图片大小，保持宽高比
    
    Args:
        image: 输入图片
        max_size: 最大边长
        
    Returns:
        调整后的图片
    """
    h, w = image.shape[:2]
    
    if max(h, w) > max_size:
        # 计算缩放比例
        scale = max_size / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # 调整大小
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        logger.debug(f"图片调整: {w}x{h} -> {new_w}x{new_h}")
    
    return image

def extract_face_region(
    image: np.ndarray, 
    bbox: list, 
    margin_ratio: float = 0.2
) -> np.ndarray:
    """
    提取人脸区域，添加边界
    
    Args:
        image: 原图
        bbox: 边界框 [x1, y1, x2, y2]
        margin_ratio: 边界比例
        
    Returns:
        人脸区域图片
    """
    x1, y1, x2, y2 = map(int, bbox)
    h, w = image.shape[:2]
    
    # 计算边界
    face_width = x2 - x1
    face_height = y2 - y1
    margin_w = int(face_width * margin_ratio)
    margin_h = int(face_height * margin_ratio)
    
    # 应用边界
    x1 = max(0, x1 - margin_w)
    y1 = max(0, y1 - margin_h)
    x2 = min(w, x2 + margin_w)
    y2 = min(h, y2 + margin_h)
    
    face_region = image[y1:y2, x1:x2]
    
    logger.debug(f"提取人脸区域: {face_region.shape}")
    return face_region

def calculate_brightness(image: np.ndarray) -> float:
    """计算图片平均亮度"""
    if len(image.shape) == 3:
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    return float(np.mean(gray))

def save_image(image: Union[Image.Image, np.ndarray], path: str) -> bool:
    """
    保存图片到文件
    
    Args:
        image: 图片数据
        path: 保存路径
        
    Returns:
        是否保存成功
    """
    try:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        image.save(path)
        logger.debug(f"图片保存到: {path}")
        return True
        
    except Exception as e:
        logger.error(f"保存图片失败: {e}")
        return False

def validate_image(image_data: str) -> Tuple[bool, str]:
    """
    验证图片数据
    
    Args:
        image_data: base64图片数据
        
    Returns:
        (是否有效, 错误信息)
    """
    if not image_data:
        return False, "图片数据为空"
    
    if len(image_data) < 100:
        return False, "图片数据过短"
    
    try:
        image = decode_base64_image(image_data)
        if image is None:
            return False, "图片解码失败"
        
        # 检查图片尺寸
        if min(image.size) < 50:
            return False, "图片尺寸太小（最小50x50）"
        
        return True, "验证通过"
        
    except Exception as e:
        return False, f"验证失败: {str(e)}"
