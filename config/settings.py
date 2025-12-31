"""
智能视觉助手配置文件
"""
import os
from pathlib import Path

# 基础路径
BASE_DIR = Path(__file__).parent.parent

# 服务配置
SERVICE_CONFIG = {
    "host": "0.0.0.0",
    "port": 7007,
    "debug": False,
    "workers": 2,
    "timeout": 300,
    "secret_key": "smart-vision-secret-key-2024"
}

# 模型配置
MODEL_CONFIG = {
    # 基础模型配置
    "cache_dir": BASE_DIR / "models",
    
    # 人脸识别模型
    "face_recognition": {
        "model_name": "buffalo_l",
        "detection_size": (640, 640),
        "recognition_threshold": 0.6,
        "providers": ["CPUExecutionProvider"]
    },
    
    # 视觉语言模型
    "vision_language": {
        "model_name": "Qwen/Qwen2-VL-2B-Instruct",
        "max_tokens": 500,
        "temperature": 0.7,
        "top_p": 0.9
    },
    
    # 情绪分析模型
    "emotion_detection": {
        "actions": ['emotion'],
        "detector_backend": "opencv",
        "enforce_detection": False
    },
    
    # 物体识别模型
    "object_recognition": {
        "model_name": "yolov8n.pt",
        "confidence_threshold": 0.3,
        "iou_threshold": 0.45,
        "max_detections": 10,
        "image_size": 320,
        "providers": ["CPUExecutionProvider"]
    }
}

# 人脸数据库配置
FACE_DB_CONFIG = {
    "database_path": BASE_DIR / "data/faces",
    "embeddings_file": "face_embeddings.pkl",
    "metadata_file": "face_metadata.json",
    "max_faces": 1000
}

# 文件上传配置
UPLOAD_CONFIG = {
    "max_size": 10 * 1024 * 1024,  # 10MB
    "allowed_extensions": {".jpg", ".jpeg", ".png", ".webp"},
    "temp_dir": BASE_DIR / "data/temp"
}

# 日志配置
LOG_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file_path": BASE_DIR / "data/logs/smart_vision.log",
    "max_size": 10 * 1024 * 1024,  # 10MB
    "backup_count": 5
}

# API配置
API_CONFIG = {
    "rate_limit": "100/hour",
    "cors_origins": ["*"],
    "enable_metrics": True
}

# 情绪映射（英文到中文）
EMOTION_MAPPING = {
    "angry": "生气",
    "disgust": "厌恶", 
    "fear": "害怕",
    "happy": "开心",
    "sad": "悲伤",
    "surprise": "惊讶",
    "neutral": "平静"
}

# 肤色分类
SKIN_TONE_CLASSIFICATION = {
    "偏白": {"min_brightness": 180, "max_brightness": 255},
    "自然色": {"min_brightness": 120, "max_brightness": 180},
    "小麦色": {"min_brightness": 80, "max_brightness": 120},
    "偏黑": {"min_brightness": 0, "max_brightness": 80}
}

# 肤质分类
SKIN_TYPE_CLASSIFICATION = {
    "干性": {"max_saturation": 30},
    "混合性": {"min_saturation": 30, "max_saturation": 60},
    "油性": {"min_saturation": 60}
}
