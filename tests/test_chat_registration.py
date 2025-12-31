#!/usr/bin/env python3
"""
聊天注册测试脚本
模拟用户通过聊天注册人物的场景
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

def create_test_face_image():
    """创建测试人脸图片"""
    try:
        # 创建一个更接近真实人脸的测试图片
        img = Image.new('RGB', (224, 224), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        
        # 绘制一个更复杂的人脸轮廓
        draw.ellipse((50, 50, 174, 174), fill=(240, 200, 150), outline=(150, 100, 50), width=2)
        
        # 绘制眼睛
        draw.ellipse((80, 80, 100, 100), fill='white', outline='black', width=1)
        draw.ellipse((124, 80, 144, 100), fill='white', outline='black', width=1)
        draw.ellipse((85, 85, 95, 95), fill='black')
        draw.ellipse((129, 85, 139, 95), fill='black')
        
        # 绘制眉毛
        draw.line((75, 75, 105, 75), fill='black', width=2)
        draw.line((119, 75, 149, 75), fill='black', width=2)
        
        # 绘制鼻子
        draw.line((112, 100, 112, 130), fill='black', width=2)
        draw.line((100, 120, 124, 120), fill='black', width=2)
        
        # 绘制嘴巴
        draw.line((90, 150, 134, 150), fill='black', width=2)
        
        # 添加一些细节
        draw.ellipse((105, 110, 119, 120), fill=(200, 150, 100), outline='black', width=1)
        
        # 保存图片
        temp_path = "test_face_for_registration.jpg"
        img.save(temp_path)
        print(f"✅ 已创建测试人脸图片: {temp_path}")
        return temp_path
    except Exception as e:
        print(f"❌ 创建测试图片失败: {e}")
        return None

def encode_image_to_base64(image_path):
    """将图片编码为base64字符串"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')

def test_chat_registration(image_path, user_message):
    """测试聊天注册功能"""
    print(f"\n🔍 开始测试聊天注册功能")
    print(f"📸 使用图片: {image_path}")
    print(f"💬 用户消息: {user_message}")
    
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
                        "text": user_message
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
            print(f"\n✅ 响应结果:")
            print(f"   {content}")
            return content
        else:
            print(f"❌ 请求失败: {result.get('error', '未知错误')}")
            return None
    except Exception as e:
        print(f"❌ 请求失败: {e}")
        return None

def test_recognition_after_registration(image_path, user_message):
    """测试注册后的识别效果"""
    print(f"\n🔍 开始测试注册后的识别效果")
    print(f"📸 使用图片: {image_path}")
    print(f"💬 用户消息: {user_message}")
    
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
                        "text": user_message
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
            print(f"\n✅ 响应结果:")
            print(f"   {content}")
            return content
        else:
            print(f"❌ 请求失败: {result.get('error', '未知错误')}")
            return None
    except Exception as e:
        print(f"❌ 请求失败: {e}")
        return None

def main():
    """主函数"""
    print("🎯 聊天注册测试脚本")
    print("=" * 50)
    
    # 创建测试图片
    image_path = create_test_face_image()
    if not image_path:
        print("❌ 无法创建测试图片")
        return 1
    
    # 测试1: 陌生人注册
    print("\n" + "=" * 30)
    print("测试1: 陌生人注册")
    print("=" * 30)
    user_message = "我是三哥儿"
    response1 = test_chat_registration(image_path, user_message)
    
    # 检查注册是否成功
    if response1 and "已成功注册您为'三哥儿'" in response1:
        print("\n✅ 测试1通过: 成功通过聊天注册人物")
    else:
        print("\n❌ 测试1失败: 聊天注册功能未正常工作")
    
    # 测试2: 注册后识别
    print("\n" + "=" * 30)
    print("测试2: 注册后识别")
    print("=" * 30)
    user_message = "你好"
    response2 = test_recognition_after_registration(image_path, user_message)
    
    # 检查识别是否成功
    if response2 and "三哥儿" in response2:
        print("\n✅ 测试2通过: 成功识别已注册人物")
    else:
        print("\n❌ 测试2失败: 无法识别已注册人物")
    
    # 测试3: 其他注册句式
    print("\n" + "=" * 30)
    print("测试3: 其他注册句式")
    print("=" * 30)
    test_cases = [
        "我的名字是张三",
        "叫我李四",
        "名字是王五"
    ]
    
    for test_message in test_cases:
        print(f"\n测试句式: '{test_message}'")
        response = test_chat_registration(image_path, test_message)
        if response and "已成功注册您为'" in response:
            print(f"✅ 句式测试通过: {test_message}")
        else:
            print(f"❌ 句式测试失败: {test_message}")
    
    # 清理测试文件
    if os.path.exists(image_path):
        os.remove(image_path)
        print(f"\n✅ 已清理测试图片: {image_path}")
    
    print("\n" + "=" * 50)
    print("🎯 聊天注册测试完成！")
    return 0

if __name__ == "__main__":
    sys.exit(main())
