#!/usr/bin/env python3
"""
人脸识别人工测试脚本
功能：
1. 注册人物
2. 测试人脸识别
3. 显示分析结果
"""
import os
import sys
import json
import base64
import requests
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import io

# 配置
API_URL = "http://localhost:7007"
REGISTER_ENDPOINT = f"{API_URL}/v1/vision/register"
CHAT_ENDPOINT = f"{API_URL}/v1/chat/completions"


def encode_image_to_base64(image_path):
    """将图片编码为base64字符串"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')


def register_person(image_path, name, relationship="朋友"):
    """注册人物"""
    print(f"\n🎯 开始注册人物: {name}")
    print(f"📸 使用图片: {image_path}")
    
    # 编码图片
    base64_image = encode_image_to_base64(image_path)
    image_data = f"data:image/jpeg;base64,{base64_image}"
    
    # 准备请求数据
    payload = {
        "image": image_data,
        "name": name,
        "relationship": relationship
    }
    
    try:
        # 发送请求
        response = requests.post(REGISTER_ENDPOINT, json=payload)
        result = response.json()
        
        if response.status_code == 200 and result.get("success"):
            print(f"✅ 注册成功！")
            print(f"   人物ID: {result['person_id']}")
            print(f"   姓名: {result['name']}")
            return True
        else:
            print(f"❌ 注册失败: {result.get('error', '未知错误')}")
            return False
    except Exception as e:
        print(f"❌ 请求失败: {e}")
        return False


def test_face_recognition(image_path, question="告诉我你看到的人是谁"):
    """测试人脸识别"""
    print(f"\n🔍 开始测试人脸识别")
    print(f"📸 使用图片: {image_path}")
    print(f"❓ 问题: {question}")
    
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
                        "text": question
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


def list_registered_persons():
    """列出所有注册人物"""
    print("\n📋 列出所有注册人物")
    
    try:
        response = requests.get(f"{API_URL}/v1/vision/persons")
        result = response.json()
        
        if response.status_code == 200 and result.get("success"):
            print(f"✅ 共注册 {result['count']} 个人物")
            for i, person in enumerate(result['persons'], 1):
                print(f"\n{i}. {person['name']}")
                print(f"   ID: {person['id']}")
                print(f"   关系: {person['relationship']}")
                print(f"   注册时间: {person['registered']}")
                print(f"   最后见面: {person['last_seen']}")
                print(f"   见面次数: {person['meet_count']}")
            return result['persons']
        else:
            print(f"❌ 获取人物列表失败: {result.get('error', '未知错误')}")
            return []
    except Exception as e:
        print(f"❌ 请求失败: {e}")
        return []


def take_photo_with_camera():
    """使用摄像头拍照"""
    try:
        import cv2
        print("\n📷 正在打开摄像头...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ 无法打开摄像头")
            return None
        
        print("📸 按 's' 拍照，按 'q' 退出")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法读取摄像头画面")
                break
            
            # 显示画面
            cv2.imshow('Camera - Press "s" to save, "q" to quit', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n🔚 退出拍照")
                break
            elif key == ord('s'):
                # 保存图片
                temp_path = "temp_photo.jpg"
                cv2.imwrite(temp_path, frame)
                print(f"\n✅ 照片已保存: {temp_path}")
                cap.release()
                cv2.destroyAllWindows()
                return temp_path
        
        cap.release()
        cv2.destroyAllWindows()
        return None
        
    except ImportError:
        print("❌ 请先安装opencv-python: pip install opencv-python")
        return None
    except Exception as e:
        print(f"❌ 拍照失败: {e}")
        return None


def create_test_image():
    """创建测试图片"""
    try:
        # 创建一个简单的测试图片
        img = Image.new('RGB', (300, 300), color='white')
        draw = ImageDraw.Draw(img)
        
        # 绘制一个简单的人脸轮廓
        draw.ellipse((75, 75, 225, 225), fill='lightblue', outline='blue', width=2)
        draw.ellipse((120, 120, 140, 140), fill='black')
        draw.ellipse((160, 120, 180, 140), fill='black')
        draw.line((125, 170, 175, 170), fill='black', width=2)
        draw.line((150, 170, 150, 190), fill='black', width=2)
        
        # 添加文字
        draw.text((100, 240), "Test Face", fill='black')
        
        # 保存图片
        temp_path = "test_face.jpg"
        img.save(temp_path)
        print(f"✅ 已创建测试图片: {temp_path}")
        return temp_path
    except Exception as e:
        print(f"❌ 创建测试图片失败: {e}")
        return None


def main():
    """主函数"""
    print("🎯 人脸识别人工测试脚本")
    print("=" * 50)
    print("1. 注册人物 (从文件)")
    print("2. 注册人物 (使用摄像头)")
    print("3. 注册人物 (使用测试图片)")
    print("4. 测试人脸识别 (从文件)")
    print("5. 测试人脸识别 (使用摄像头)")
    print("6. 测试人脸识别 (使用测试图片)")
    print("7. 列出所有注册人物")
    print("8. 退出")
    print("=" * 50)
    print("💡 提示: 选项3和6使用系统生成的测试图片，无需真实人脸图片")
    print("=" * 50)
    
    while True:
        choice = input("\n请输入选项 (1-8): ").strip()
        
        if choice == "1":
            # 从文件注册
            image_path = input("请输入图片路径: ").strip()
            if not os.path.exists(image_path):
                print(f"❌ 图片文件不存在: {image_path}")
                continue
            
            name = input("请输入姓名: ").strip()
            if not name:
                print("❌ 姓名不能为空")
                continue
            
            relationship = input("请输入关系 (默认: 朋友): ").strip() or "朋友"
            register_person(image_path, name, relationship)
            
        elif choice == "2":
            # 使用摄像头注册
            image_path = take_photo_with_camera()
            if not image_path:
                continue
            
            name = input("请输入姓名: ").strip()
            if not name:
                print("❌ 姓名不能为空")
                os.remove(image_path)
                continue
            
            relationship = input("请输入关系 (默认: 朋友): ").strip() or "朋友"
            register_person(image_path, name, relationship)
            
            # 询问是否删除临时文件
            if input("是否删除临时照片? (y/n): ").strip().lower() == "y":
                os.remove(image_path)
            
        elif choice == "3":
            # 使用测试图片注册
            image_path = create_test_image()
            if not image_path:
                continue
            
            name = input("请输入测试姓名 (默认: 测试用户): ").strip() or "测试用户"
            relationship = input("请输入关系 (默认: 朋友): ").strip() or "朋友"
            register_person(image_path, name, relationship)
            
            # 询问是否删除临时文件
            if input("是否删除测试图片? (y/n): ").strip().lower() == "y":
                os.remove(image_path)
            
        elif choice == "4":
            # 从文件测试
            image_path = input("请输入图片路径: ").strip()
            if not os.path.exists(image_path):
                print(f"❌ 图片文件不存在: {image_path}")
                continue
            
            question = input("请输入问题 (默认: 告诉我你看到的人是谁): ").strip() or "告诉我你看到的人是谁"
            test_face_recognition(image_path, question)
            
        elif choice == "5":
            # 使用摄像头测试
            image_path = take_photo_with_camera()
            if not image_path:
                continue
            
            question = input("请输入问题 (默认: 告诉我你看到的人是谁): ").strip() or "告诉我你看到的人是谁"
            test_face_recognition(image_path, question)
            
            # 询问是否删除临时文件
            if input("是否删除临时照片? (y/n): ").strip().lower() == "y":
                os.remove(image_path)
            
        elif choice == "6":
            # 使用测试图片测试
            image_path = create_test_image()
            if not image_path:
                continue
            
            question = input("请输入问题 (默认: 告诉我你看到的人是谁): ").strip() or "告诉我你看到的人是谁"
            test_face_recognition(image_path, question)
            
            # 询问是否删除临时文件
            if input("是否删除测试图片? (y/n): ").strip().lower() == "y":
                os.remove(image_path)
            
        elif choice == "7":
            # 列出所有注册人物
            list_registered_persons()
            
        elif choice == "8":
            # 退出
            print("\n👋 再见！")
            break
        
        else:
            print("❌ 无效选项，请重新输入")


if __name__ == "__main__":
    main()
