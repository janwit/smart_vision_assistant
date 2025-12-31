"""
皮肤分析服务
"""
import cv2
import numpy as np
from typing import Dict, Optional
import logging
from config.settings import SKIN_TONE_CLASSIFICATION, SKIN_TYPE_CLASSIFICATION

logger = logging.getLogger(__name__)

class SkinAnalysisService:
    def __init__(self):
        logger.info("🔄 初始化皮肤分析服务...")
    
    def analyze_skin(self, face_image: np.ndarray) -> Dict:
        """
        分析皮肤状况
        
        Args:
            face_image: 人脸区域图片 (RGB格式)
            
        Returns:
            皮肤分析结果
        """
        try:
            if face_image is None or face_image.size == 0:
                return self._get_default_result()
            
            # 转换为HSV颜色空间
            hsv = cv2.cvtColor(face_image, cv2.COLOR_RGB2HSV)
            
            # 提取皮肤区域
            skin_mask = self._extract_skin_mask(hsv)
            
            if np.sum(skin_mask) == 0:
                logger.warning("未检测到皮肤区域")
                return self._get_default_result()
            
            # 计算各项指标
            skin_tone = self._analyze_skin_tone(hsv, skin_mask)
            skin_type = self._analyze_skin_type(hsv, skin_mask)
            brightness = self._calculate_brightness(face_image, skin_mask)
            smoothness = self._calculate_smoothness(face_image, skin_mask)
            
            # 计算健康评分
            health_score = self._calculate_health_score(
                skin_tone, skin_type, brightness, smoothness
            )
            
            result = {
                "tone": skin_tone,
                "type": skin_type,
                "brightness": float(brightness),
                "smoothness": float(smoothness),
                "health_score": int(health_score),
                "skin_coverage": float(np.mean(skin_mask > 0))
            }
            
            logger.debug(f"皮肤分析结果: {result}")
            return result
            
        except Exception as e:
            logger.error(f"皮肤分析失败: {e}")
            return self._get_default_result()
    
    def _extract_skin_mask(self, hsv_image: np.ndarray) -> np.ndarray:
        """提取皮肤区域掩码"""
        # HSV范围定义皮肤颜色
        lower_skin1 = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin1 = np.array([20, 255, 255], dtype=np.uint8)
        
        lower_skin2 = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin2 = np.array([20, 255, 255], dtype=np.uint8)
        
        # 创建掩码
        mask1 = cv2.inRange(hsv_image, lower_skin1, upper_skin1)
        mask2 = cv2.inRange(hsv_image, lower_skin2, upper_skin2)
        
        # 合并掩码
        skin_mask = cv2.bitwise_or(mask1, mask2)
        
        # 形态学操作去除噪声
        kernel = np.ones((3, 3), np.uint8)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        
        return skin_mask
    
    def _analyze_skin_tone(self, hsv_image: np.ndarray, skin_mask: np.ndarray) -> str:
        """分析肤色"""
        if np.sum(skin_mask) == 0:
            return "未知"
        
        # 提取皮肤区域的亮度通道
        v_channel = hsv_image[:, :, 2]
        skin_brightness = np.mean(v_channel[skin_mask > 0])
        
        # 根据亮度分类肤色
        for tone, range_config in SKIN_TONE_CLASSIFICATION.items():
            min_brightness = range_config.get("min_brightness", 0)
            max_brightness = range_config.get("max_brightness", 255)
            
            if min_brightness <= skin_brightness <= max_brightness:
                return tone
        
        return "自然色"  # 默认值
    
    def _analyze_skin_type(self, hsv_image: np.ndarray, skin_mask: np.ndarray) -> str:
        """分析肤质"""
        if np.sum(skin_mask) == 0:
            return "未知"
        
        # 提取皮肤区域的饱和度通道
        s_channel = hsv_image[:, :, 1]
        skin_saturation = np.mean(s_channel[skin_mask > 0])
        
        # 根据饱和度分类肤质
        for skin_type, range_config in SKIN_TYPE_CLASSIFICATION.items():
            min_saturation = range_config.get("min_saturation", 0)
            max_saturation = range_config.get("max_saturation", 255)
            
            if min_saturation <= skin_saturation <= max_saturation:
                return skin_type
        
        return "混合性"  # 默认值
    
    def _calculate_brightness(self, rgb_image: np.ndarray, skin_mask: np.ndarray) -> float:
        """计算皮肤亮度"""
        if np.sum(skin_mask) == 0:
            return 0.0
        
        # 转换为灰度图
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        
        # 计算皮肤区域的平均亮度
        skin_brightness = np.mean(gray[skin_mask > 0])
        return float(skin_brightness)
    
    def _calculate_smoothness(self, rgb_image: np.ndarray, skin_mask: np.ndarray) -> float:
        """计算皮肤光滑度"""
        if np.sum(skin_mask) == 0:
            return 0.0
        
        # 转换为灰度图
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        
        # 只处理皮肤区域
        skin_gray = gray.copy()
        skin_gray[skin_mask == 0] = 0
        
        # 计算纹理（使用拉普拉斯算子）
        laplacian = cv2.Laplacian(skin_gray, cv2.CV_64F)
        
        # 计算纹理强度（方差）
        texture_variance = np.var(laplacian[skin_mask > 0])
        
        # 纹理越强，光滑度越低
        max_texture = 1000  # 经验值
        smoothness = 1.0 - min(texture_variance / max_texture, 1.0)
        
        return float(smoothness)
    
    def _calculate_health_score(self, skin_tone: str, skin_type: str, 
                              brightness: float, smoothness: float) -> int:
        """计算皮肤健康评分"""
        score = 0
        
        # 亮度得分 (0-40分)
        brightness_score = min(brightness / 255 * 40, 40)
        score += brightness_score
        
        # 光滑度得分 (0-40分)
        smoothness_score = smoothness * 40
        score += smoothness_score
        
        # 肤质加分 (0-10分)
        if skin_type == "中性":
            score += 10
        elif skin_type == "混合性":
            score += 5
        
        # 肤色加分 (0-10分)
        if skin_tone == "自然色":
            score += 10
        elif skin_tone == "偏白":
            score += 8
        
        return min(int(score), 100)
    
    def _get_default_result(self) -> Dict:
        """获取默认结果"""
        return {
            "tone": "未知",
            "type": "未知",
            "brightness": 0.0,
            "smoothness": 0.0,
            "health_score": 0,
            "skin_coverage": 0.0
        }
    
    def analyze_multiple_faces(self, face_images: list) -> list:
        """批量分析多个人脸"""
        results = []
        for face_image in face_images:
            results.append(self.analyze_skin(face_image))
        return results

# 创建服务实例的工厂函数
def create_skin_service() -> SkinAnalysisService:
    """创建皮肤分析服务实例"""
    return SkinAnalysisService()
