"""
情绪检测服务（修复版）- 不使用 DeepFace
使用轻量级情绪识别模型
"""
import cv2
import numpy as np
from typing import Dict, Optional
import logging
import torch
from transformers import pipeline

logger = logging.getLogger(__name__)

class EmotionDetectionService:
    def __init__(self, config: dict):
        self.config = config
        self.emotion_model = None
        logger.info("🔄 初始化情绪检测服务...")
        
        # 情绪映射
        self.emotion_map = {
            "angry": "生气",
            "disgust": "厌恶", 
            "fear": "害怕",
            "happy": "开心",
            "sad": "悲伤",
            "surprise": "惊讶",
            "neutral": "平静"
        }
    
    def load_model(self):
        """懒加载情绪识别模型"""
        if self.emotion_model is None:
            try:
                logger.info("加载情绪识别模型...")
                # 使用轻量级模型
                self.emotion_model = pipeline(
                    "image-classification", 
                    model="trpakov/vit-face-expression",
                    device=-1  # 使用CPU
                )
                logger.info("✅ 情绪识别模型加载完成")
            except Exception as e:
                logger.error(f"加载情绪模型失败: {e}")
                # 使用备用方法
                self.emotion_model = "simple"
        
        return self.emotion_model
    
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
            
            # 调整图片大小
            resized_image = self._resize_for_analysis(face_image)
            
            # 尝试使用模型
            model = self.load_model()
            
            if model != "simple":
                try:
                    # 使用transformers模型
                    results = model(resized_image)
                    
                    if results and len(results) > 0:
                        # 获取最高概率的情绪
                        top_emotion = results[0]
                        emotion_en = top_emotion['label']
                        confidence = top_emotion['score']
                        
                        # 转换为中文
                        emotion_cn = self.emotion_map.get(emotion_en, "平静")
                        
                        return {
                            "dominant": emotion_cn,
                            "confidence": float(confidence),
                            "scores": {self.emotion_map.get(r['label'], r['label']): float(r['score']) 
                                     for r in results[:3]},
                            "raw_emotion": emotion_en
                        }
                except Exception as e:
                    logger.warning(f"模型分析失败，使用简单方法: {e}")
            
            # 备用方法：基于面部特征简单分析
            return self._simple_emotion_analysis(face_image)
            
        except Exception as e:
            logger.error(f"情绪分析失败: {e}")
            return self._get_default_result()
    
    def _resize_for_analysis(self, image: np.ndarray) -> np.ndarray:
        """调整图片大小"""
        target_size = (224, 224)
        
        if image.shape[:2] != target_size:
            image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        
        return image
    
    def _simple_emotion_analysis(self, face_image: np.ndarray) -> Dict:
        """简单的情绪分析（基于面部特征）"""
        try:
            # 转换为灰度图
            gray = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
            
            # 使用Haar级联检测器（如果有）
            emotion = "平静"
            confidence = 0.5
            
            # 简单的基于亮度的分析
            avg_brightness = np.mean(gray)
            
            if avg_brightness > 180:
                emotion = "开心"
                confidence = 0.6
            elif avg_brightness < 80:
                emotion = "悲伤"
                confidence = 0.4
            
            return {
                "dominant": emotion,
                "confidence": confidence,
                "scores": {emotion: confidence},
                "raw_emotion": emotion
            }
            
        except Exception as e:
            logger.error(f"简单情绪分析失败: {e}")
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
            "开心": "😊",
            "生气": "😠",
            "悲伤": "😢",
            "惊讶": "😲",
            "害怕": "😨",
            "厌恶": "😒",
            "平静": "😐",
            "未知": "🤔"
        }
        return emoji_map.get(emotion, "😐")
