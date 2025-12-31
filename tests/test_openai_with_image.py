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
    
    print("✅ OpenAI SDK调用成功")
    print(f"响应类型: {type(response)}")
    
    # 检查所有字段
    print(f"\n📋 响应字段检查:")
    print(f"1. id: {hasattr(response, 'id')} - {getattr(response, 'id', 'N/A')}")
    print(f"2. object: {hasattr(response, 'object')} - {getattr(response, 'object', 'N/A')}")
    print(f"3. created: {hasattr(response, 'created')} - {getattr(response, 'created', 'N/A')}")
    print(f"4. model: {hasattr(response, 'model')} - {getattr(response, 'model', 'N/A')}")
    
    if hasattr(response, 'choices') and response.choices:
        choice = response.choices[0]
        print(f"5. choices[0].index: {hasattr(choice, 'index')} - {getattr(choice, 'index', 'N/A')}")
        print(f"6. choices[0].message.role: {hasattr(choice.message, 'role')} - {getattr(choice.message, 'role', 'N/A')}")
        print(f"7. choices[0].message.content: {hasattr(choice.message, 'content')} - {getattr(choice.message, 'content', 'N/A')}")
        print(f"8. choices[0].logprobs: {hasattr(choice, 'logprobs')} - {getattr(choice, 'logprobs', 'N/A')}")
        print(f"9. choices[0].finish_reason: {hasattr(choice, 'finish_reason')} - {getattr(choice, 'finish_reason', 'N/A')}")
    
    print(f"10. usage: {hasattr(response, 'usage')}")
    if hasattr(response, 'usage'):
        usage = response.usage
        print(f"    prompt_tokens: {hasattr(usage, 'prompt_tokens')} - {getattr(usage, 'prompt_tokens', 'N/A')}")
        print(f"    completion_tokens: {hasattr(usage, 'completion_tokens')} - {getattr(usage, 'completion_tokens', 'N/A')}")
        print(f"    total_tokens: {hasattr(usage, 'total_tokens')} - {getattr(usage, 'total_tokens', 'N/A')}")
    
    print(f"11. system_fingerprint: {hasattr(response, 'system_fingerprint')} - {getattr(response, 'system_fingerprint', 'N/A')}")
    
except Exception as e:
    print(f"❌ 调用失败: {e}")
    import traceback
    traceback.print_exc()