import openai
import base64
import io
from PIL import Image

# 测试我的API
client = openai.OpenAI(
    base_url="http://localhost:7007/v1",
    api_key="dummy"
)

# 创建一个64x64的红色图片
img = Image.new('RGB', (64, 64), color='red')

# 转换为base64
buffer = io.BytesIO()
img.save(buffer, format="JPEG")
image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

try:
    print("🚀 正在测试OpenAI格式...")
    
    # 模拟服务器代码调用
    response = client.chat.completions.create(
        model="smart-vision",
        messages=[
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
    )
    
    print("✅ 调用成功！")
    print(f"响应类型: {type(response)}")
    
    # 尝试访问服务器代码期望的字段
    print("\n📋 服务器代码访问测试:")
    content = response.choices[0].message.content
    print(f"✅ response.choices[0].message.content: {content}")
    
    # 验证所有必需字段
    print("\n🔍 验证所有必需字段:")
    required_fields = [
        ("id", hasattr(response, 'id')),
        ("object", hasattr(response, 'object')),
        ("created", hasattr(response, 'created')),
        ("model", hasattr(response, 'model')),
        ("choices", hasattr(response, 'choices') and len(response.choices) > 0),
        ("choices[0].message", hasattr(response.choices[0], 'message')),
        ("choices[0].message.role", hasattr(response.choices[0].message, 'role')),
        ("choices[0].message.content", hasattr(response.choices[0].message, 'content')),
        ("usage", hasattr(response, 'usage'))
    ]
    
    all_valid = True
    for field_name, is_valid in required_fields:
        status = "✅" if is_valid else "❌"
        print(f"{status} {field_name}")
        if not is_valid:
            all_valid = False
    
    if all_valid:
        print("\n🎉 所有必需字段都存在，API返回格式正确！")
        print(f"📤 最终返回给设备的内容: {content}")
    else:
        print("\n❌ 缺少必需字段，API返回格式不正确！")
        
except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()