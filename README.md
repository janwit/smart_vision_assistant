# 智能视觉助手

一个基于ESP32摄像头和智能AI服务器的视觉分析系统，能够识别人物、分析情绪、评估皮肤状况、识别物体，并提供智能对话功能。

## 功能特点

- 👤 **人物识别** - 认识家人朋友，支持人物注册
- 😊 **情绪分析** - 感知心情状态（开心、悲伤、生气、平静等）
- 🌟 **皮肤分析** - 评估肤质健康（色调、类型、健康评分）
- 📷 **物体识别** - 识别80种常见物体（基于YOLOv8n）
- 💬 **智能对话** - 个性化关怀，支持自然语言交互
- 🔄 **系统服务** - 支持开机自动启动

## 技术架构

采用"专用模型 + 视觉分析"的混合架构，优化CPU-only部署：

1. **专用模型**：
   - InsightFace：人脸识别和特征提取
   - 轻量级情绪分析模型
   - 皮肤分析模型
   - YOLOv8n：轻量级物体检测

2. **系统架构**：
   - Flask框架：RESTful API服务
   - OpenAI兼容接口：支持小智AI等客户端
   - Systemd服务：系统级运行管理

## 部署要求

- CPU-only服务器（推荐32GB RAM）
- Python 3.13
- Linux系统（支持systemd）

## 快速开始

### 安装依赖

```bash
# 安装系统依赖
sudo apt-get update && sudo apt-get install -y python3-dev python3-pip libgl1-mesa-glx

# 安装Python依赖
pip install -r requirements.txt
```

### 配置文件

编辑 `config/settings.py` 进行个性化配置：

```python
# 服务配置
SERVICE_CONFIG = {
    "host": "0.0.0.0",
    "port": 7007,
    "debug": False
}

# 模型配置
MODEL_CONFIG = {
    "face_recognition": {
        "model_name": "buffalo_l",
        "recognition_threshold": 0.6
    },
    "object_recognition": {
        "model_name": "yolov8n.pt",
        "confidence_threshold": 0.2
    }
}
```

### 启动服务

#### 方式1：直接运行

```bash
python3 smart_vision_api.py
```

#### 方式2：使用系统服务（推荐）

```bash
# 复制服务文件
sudo cp smart-vision.service /etc/systemd/system/

# 重新加载配置
sudo systemctl daemon-reload

# 启用开机自启
sudo systemctl enable smart-vision.service

# 启动服务
sudo systemctl start smart-vision.service
```

### 服务管理

```bash
# 查看服务状态
sudo systemctl status smart-vision.service

# 停止服务
sudo systemctl stop smart-vision.service

# 重启服务
sudo systemctl restart smart-vision.service

# 查看服务日志
sudo journalctl -u smart-vision.service -f
```

### 服务端点

- **主API**：`http://localhost:7007/v1/chat/completions`
- **注册人物**：`http://localhost:7007/v1/vision/register`
- **人物列表**：`http://localhost:7007/v1/vision/persons`
- **健康检查**：`http://localhost:7007/health`

## 使用说明

### 小智AI配置

在小智后台配置：
- 供应器：OpenAI
- 模型名称：smart-vision
- 服务地址：`http://您的IP:7007/v1`
- API密钥：留空或任意字符串

### 人物注册流程

1. **拍摄照片**：ESP32摄像头拍摄照片，系统检测到陌生人
2. **发送注册请求**：回复 "我是三哥儿" 或 "叫我李四"
3. **注册成功**：系统保存人脸特征，下次自动识别
4. **确认识别**：再次拍摄照片，系统直接显示注册名字

### API调用示例

```python
import requests
import json
import base64

# 读取并编码图片
with open("test.jpg", "rb") as f:
    img_str = base64.b64encode(f.read()).decode("utf-8")

# 构建请求
payload = {
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{img_str}"
                    }
                },
                {
                    "type": "text",
                    "text": "描述一下看到的物品"
                }
            ]
        }
    ],
    "model": "smart-vision"
}

# 发送请求
response = requests.post(
    "http://localhost:7007/v1/chat/completions", 
    json=payload
)

print(json.dumps(response.json(), ensure_ascii=False, indent=2))
```

## 模型管理

### 自动下载
- 首次启动时自动下载所需模型
- 模型保存在 `models/` 目录
- 支持多种模型格式（.pt, .onnx）

### 手动管理

```bash
# 查看模型目录
ls -la models/

# 手动删除模型（会自动重新下载）
rm -rf models/yolov8n.pt
```

### 支持的模型

| 模型类型 | 模型名称 | 用途 | 大小 |
|---------|---------|------|------|
| 人脸识别 | InsightFace | 人脸检测与识别 | ~200MB |
| 物体识别 | YOLOv8n | 轻量级物体检测 | ~6.5MB |
| 情绪分析 | 轻量级模型 | 情绪状态识别 | ~50MB |
| 皮肤分析 | 内置算法 | 肤质健康评估 | - |

## 日志记录

- **日志文件**：`data/logs/smart_vision.log`
- **系统日志**：`sudo journalctl -u smart-vision.service`
- **日志级别**：INFO（可在 `config/settings.py` 调整）

## 测试

### 运行测试脚本

```bash
# 测试人脸识别
python tests/test_face_recognition.py

# 测试物体检测
python tests/test_object_detection.py

# 测试注册逻辑
python tests/test_registration_logic.py

# 测试API兼容性
python tests/test_openai_compatibility.py
```

### 测试UI

```bash
python tests/test_ui.py
```

## 项目结构

```
smart_vision_assistant/
├── config/                    # 配置文件
├── data/                      # 数据目录
│   └── logs/                  # 日志文件
├── models/                    # 模型文件
├── services/                  # 服务模块
│   ├── emotion_detection/     # 情绪检测
│   ├── face_recognition/      # 人脸识别
│   ├── object_recognition/    # 物体识别
│   └── skin_analysis/         # 皮肤分析
├── tests/                     # 测试脚本
├── utils/                     # 工具函数
├── smart_vision_api.py        # 主API服务
├── smart-vision.service       # Systemd服务文件
├── requirements.txt           # 依赖列表
├── start_service.sh           # 启动脚本
└── stop_service.sh            # 停止脚本
```

## 常见问题

### 服务无法启动

- 检查端口是否被占用：`netstat -tuln | grep 7007`
- 查看日志：`sudo journalctl -u smart-vision.service -f`
- 检查Python版本：`python --version`

### 物体识别不准确

- 调整置信度阈值：在 `config/settings.py` 中修改 `confidence_threshold`
- 确保物体在画面中央
- 提高光照条件
- 确保物体占据画面10%以上

### 人脸识别失败

- 调整识别阈值：在 `config/settings.py` 中修改 `recognition_threshold`
- 确保正面清晰人脸
- 注册时保持相似的光照条件

### 模型下载失败

- 检查网络连接
- 手动下载模型文件到 `models/` 目录
- 确保目录权限：`chmod -R 755 models/`

## 系统服务管理

### 查看状态

```bash
sudo systemctl status smart-vision.service
```

### 重启服务

```bash
sudo systemctl restart smart-vision.service
```

### 停止服务

```bash
sudo systemctl stop smart-vision.service
```

### 禁用开机自启

```bash
sudo systemctl disable smart-vision.service
```

## 扩展开发

### 添加新功能

1. **创建服务模块**：在 `services/` 目录下创建新的服务类
2. **集成到主程序**：在 `smart_vision_api.py` 中初始化并调用新服务
3. **更新配置**：在 `config/settings.py` 中添加相关配置
4. **编写测试**：在 `tests/` 目录下添加测试脚本

### 自定义模型

```python
# 在 services/ 目录下创建新的服务类
class CustomService:
    def __init__(self, config):
        self.config = config
    
    def process(self, image):
        # 实现自定义处理逻辑
        return result
```

## 安全建议

- 限制访问IP：在防火墙中配置只允许特定IP访问
- 使用HTTPS：建议在生产环境配置SSL证书
- 定期更新依赖：`pip install -r requirements.txt --upgrade`
- 监控服务状态：定期检查日志和服务状态

## 许可证

MIT

## 贡献

欢迎提交Issue和Pull Request，共同改进项目！

## 更新日志

### v1.0.0 (2025-12-31)

- ✅ 初始版本发布
- ✅ 人脸识别与注册
- ✅ 情绪分析
- ✅ 皮肤分析
- ✅ 物体识别（YOLOv8n）
- ✅ 系统服务支持
- ✅ 小智AI兼容
- ✅ 完整测试套件
- ✅ 优化模型管理

## 联系我们

如有问题或建议，欢迎通过以下方式联系：

- 项目地址：https://github.com/janwit
- 邮箱：lisan@yufane.com
- 微信：lisan_wx
