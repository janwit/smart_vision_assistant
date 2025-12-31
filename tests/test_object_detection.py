#!/usr/bin/env python3
"""
物体识别测试脚本
"""
import os
import sys
import json
import base64
import requests
from PIL import Image, ImageDraw

# 配置
API_URL = "http://localhost:7007"
CHAT_ENDPOINT = f"{API_URL}/v1/chat/completions"

def create_test_object_image():
    """创建包含物体的测试图片"""
    try:
        # 绘制一个简单的场景图片
        img = Image.new('RGB', (400, 300), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        
        # 绘制一个简单的桌子
        draw.rectangle((50, 200, 350, 250), fill=(165, 42, 42), outline=(139, 69, 19), width=2)
        
        # 绘制一个苹果
        draw.ellipse((100, 150, 150, 200), fill=(255, 0, 0), outline=(139, 0, 0), width=1)
        
        # 绘制一个杯子
        draw.rectangle((200, 180, 250, 250), fill=(0, 0, 255), outline=(0, 0, 139), width=2)
        draw.ellipse((195, 175, 255, 185), fill=(0, 0, 255), outline=(0, 0, 139), width=2)
        
        # 绘制一个书
        draw.rectangle((280, 160, 330, 220), fill=(0, 128, 0), outline=(0, 100, 0), width=2)
        
        # 保存图片
        temp_path = "test_objects.jpg"
        img.save(temp_path)
        print(f"✅ 已创建物体测试图片: {temp_path}")
        return temp_path
    except Exception as e:
        print(f"❌ 创建测试图片失败: {e}")
        return None

def encode_image_to_base64(image_path):
    """将图片编码为base64字符串"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')

def test_object_detection(image_path):
    """测试物体识别"""
    print(f"\n🔍 开始测试物体识别")
    print(f"📸 使用图片: {image_path}")
    
    # 编码图片
    base64_image = encode_image_to_base64(image_path)
    image_url = f"data:image/jpeg;base64,{base64_image}"
    
    # 准备请求数据（OpenAI格式）
    payload = {
        "model": "smart-vision",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "描述这张图片中的物体"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url
                        }
                    }
                ]
            }
        ]
    }
    
    try:
        # 发送请求
        response = requests.post(CHAT_ENDPOINT, json=payload)
        result = response.json()
        
        if response.status_code == 200 and "choices" in result:
            content = result["choices"][0]["message"]["content"]
            print(f"\n✅ 识别结果:")
            print(f"   {content}")
            return content
        else:
            print(f"❌ 识别失败: {result.get('error', '未知错误')}")
            return None
    except Exception as e:
        print(f"❌ 请求失败: {e}")
        return None

def main():
    """主函数"""
    print("🎯 物体识别测试脚本")
    print("=" * 50)
    
    # 创建测试图片
    image_path = create_test_object_image()
    if not image_path:
        print("❌ 无法创建测试图片")
        return 1
    
    # 测试物体识别
    result = test_object_detection(image_path)
    
    # 清理测试文件
    if os.path.exists(image_path):
        os.remove(image_path)
        print(f"✅ 已清理测试图片: {image_path}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
