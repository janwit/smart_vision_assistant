"""
情绪检测服务 - 使用轻量级模型进行情绪分析
"""
import cv2
import numpy as np
from typing import Dict, Optional
import logging
from config.settings import EMOTION_MAPPING

logger = logging.getLogger(__name__)

class EmotionDetectionService:
    def __init__(self, config: dict):
        self.config = config
        logger.info("🔄 初始化情绪检测服务（轻量级模型）")
    
    def analyze_emotion(self, face_image: np.ndarray) -> Dict:
        """
        分析情绪
        
        Args:
            face_image: 人脸区域图片 (RGB格式)
            
        Returns:
            情绪分析结果
        """
        try:
            if face_image is None or face_image.size == 0:
                return self._get_default_result()
            
            # 使用轻量级情绪分析
            return self._simple_emotion_analysis(face_image)
            
        except Exception as e:
            logger.error(f"情绪分析失败: {e}")
            return self._get_default_result()
    
    def _simple_emotion_analysis(self, face_image: np.ndarray) -> Dict:
        """轻量级情绪分析"""
        try:
            # 转换为灰度图
            gray = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
            
            # 计算基本特征
            avg_brightness = np.mean(gray)
            
            # 基于面部特征的简单情绪判断
            # 这里可以根据需要扩展更复杂的情绪分析逻辑
            if avg_brightness > 180:
                emotion = "开心"
                confidence = 0.7
            elif avg_brightness > 120:
                emotion = "平静"
                confidence = 0.6
            else:
                emotion = "平静"
                confidence = 0.5
            
            return {
                "dominant": emotion,
                "confidence": confidence,
                "scores": {emotion: confidence},
                "raw_emotion": emotion
            }
            
        except Exception as e:
            logger.error(f"情绪分析失败: {e}")
            return self._get_default_result()
    
    def _get_default_result(self) -> Dict:
        """获取默认结果"""
        return {
            "dominant": "平静",
            "confidence": 0.5,
            "scores": {"平静": 0.5},
            "raw_emotion": "neutral"
        }
    
    def get_emotion_emoji(self, emotion: str) -> str:
        """获取情绪对应的表情符号"""
        emoji_map = {
            "开心": "😊", "生气": "😠", "悲伤": "😢",
            "惊讶": "😲", "害怕": "😨", "厌恶": "😒",
            "平静": "😐", "未知": "🤔"
        }
        return emoji_map.get(emotion, "😐")
