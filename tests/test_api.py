import requests
import base64
import json
import os

# 测试API端点
API_URL = "http://localhost:7007/v1/chat/completions"

# 创建一个简单的测试图像（64x64的纯色图片）
import numpy as np
from PIL import Image

# 创建一个64x64的红色图片
img = Image.new('RGB', (64, 64), color='red')

# 转换为base64
import io
buffer = io.BytesIO()
img.save(buffer, format="JPEG")
image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

# 构建测试请求
payload = {
    "model": "smart-vision",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "描述一下这张图片"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{image_base64}"
                    }
                }
            ]
        }
    ]
}

print("🚀 正在测试API...")
print(f"📤 发送请求到: {API_URL}")

# 发送请求
try:
    response = requests.post(API_URL, json=payload, timeout=10)
    
    print(f"📥 收到响应，状态码: {response.status_code}")
    print("\n📄 响应内容:")
    print(json.dumps(response.json(), ensure_ascii=False, indent=2))
    
    # 验证响应格式
    response_data = response.json()
    
    if "choices" in response_data:
        print("\n✅ 验证通过: 响应包含 'choices' 字段")
        
        if len(response_data["choices"]) > 0:
            print("✅ 验证通过: 'choices' 字段非空")
            
            choice = response_data["choices"][0]
            if "message" in choice and "content" in choice["message"]:
                print("✅ 验证通过: 'choices[0].message.content' 字段存在")
                print(f"✅ 响应内容: {choice['message']['content']}")
            else:
                print("❌ 验证失败: 'choices[0].message.content' 字段不存在")
        else:
            print("❌ 验证失败: 'choices' 字段为空")
    else:
        print("❌ 验证失败: 响应不包含 'choices' 字段")
        
except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()