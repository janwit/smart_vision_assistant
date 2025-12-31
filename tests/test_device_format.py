import requests
import json
import base64
from PIL import Image
import io

# 测试API端点
API_URL = "http://localhost:7007/v1/chat/completions"

# 创建一个64x64的红色图片
img = Image.new('RGB', (64, 64), color='red')

# 转换为base64
buffer = io.BytesIO()
img.save(buffer, format="JPEG")
image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

# 构建测试请求，模拟设备发送的格式
payload = {
    "model": "smart-vision",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
                {"type": "text", "text": "描述一下这张图片(请使用中文回复)"}
            ]
        }
    ]
}

print("🚀 正在测试设备格式...")
print(f"📤 发送请求到: {API_URL}")

# 发送请求
try:
    response = requests.post(API_URL, json=payload, timeout=10)
    
    print(f"📥 收到响应，状态码: {response.status_code}")
    print("\n📄 响应内容:")
    response_data = response.json()
    print(json.dumps(response_data, ensure_ascii=False, indent=2))
    
    # 验证响应格式
    if "success" in response_data and "text" in response_data:
        print("\n✅ 验证通过: 响应包含 'success' 和 'text' 字段")
        print(f"✅ success: {response_data['success']}")
        print(f"✅ text: {response_data['text']}")
        
        if response_data['text']:
            print("✅ text 字段不为空，设备应该能正确显示内容")
        else:
            print("❌ text 字段为空，设备将显示空白")
    else:
        print("❌ 验证失败: 响应格式不符合设备期望")
        print("期望: {\"success\": true, \"text\": \"实际内容\"}")
        print(f"实际: {response_data}")
        
except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()