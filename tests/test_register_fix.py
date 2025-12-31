#!/usr/bin/env python3
"""
测试注册修复脚本
直接测试注册功能，验证数据是否能正确保存到数据库
"""
import os
import sys
import numpy as np
from services.face_recognition.face_service import FaceRecognitionService
from config.settings import MODEL_CONFIG, FACE_DB_CONFIG

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 创建测试数据
def test_registration():
    """测试注册功能"""
    print("🎯 测试注册功能...")
    
    # 初始化服务
    face_service = FaceRecognitionService(MODEL_CONFIG["face_recognition"], FACE_DB_CONFIG)
    
    # 打印初始状态
    initial_count = face_service.get_registered_count()
    print(f"初始注册人数: {initial_count}")
    
    # 创建测试嵌入向量
    test_embedding = np.random.rand(512).astype(np.float32)
    
    # 测试注册
    person_id = face_service.register_person(
        test_embedding,
        "测试用户",
        "朋友"
    )
    
    print(f"注册结果: {person_id}")
    
    # 重新加载服务，验证数据是否持久化
    face_service2 = FaceRecognitionService(MODEL_CONFIG["face_recognition"], FACE_DB_CONFIG)
    final_count = face_service2.get_registered_count()
    print(f"最终注册人数: {final_count}")
    
    # 打印注册的人物列表
    persons = face_service2.list_persons()
    print(f"注册人物列表: {persons}")
    
    # 验证结果
    if final_count > initial_count:
        print("✅ 注册成功，数据已持久化")
        return True
    else:
        print("❌ 注册失败，数据未持久化")
        return False

if __name__ == "__main__":
    test_registration()