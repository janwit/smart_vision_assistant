#!/bin/bash
cd "$(dirname "$0")"

echo "🤖 启动智能视觉助手..."
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# 检查是否在虚拟环境中
if [ -z "$VIRTUAL_ENV" ]; then
    if [ -d "venv" ]; then
        echo "激活虚拟环境..."
        source venv/bin/activate
    else
        echo "⚠️  未找到虚拟环境，使用系统Python"
    fi
fi

# 检查Python版本
python_version=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python版本: $python_version"

# 检查依赖
echo "检查依赖..."
if ! python3 -c "import flask, torch, transformers" &>/dev/null; then
    echo "安装依赖..."
    pip install -r requirements.txt
fi

# 创建必要目录
mkdir -p data/{faces,logs,images,temp}
mkdir -p models

# 检查端口
PORT=7007
echo "检查端口 $PORT ..."
if lsof -i:$PORT > /dev/null; then
    echo "端口 $PORT 被占用，正在清理..."
    lsof -ti:$PORT | xargs kill -9 2>/dev/null
    sleep 2
fi

# 设置环境变量
export PYTHONPATH="$PWD:$PYTHONPATH"
export FLASK_ENV="production"
export CACHE_DIR="$PWD/models"

# 下载模型（首次运行）
echo ""
echo "🔄 检查模型文件..."

# 启动服务
echo ""
echo "🚀 启动服务..."
nohup python3 smart_vision_api.py > data/logs/service_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# 等待启动
echo "等待服务启动..."
sleep 8

# 检查启动状态
if curl -s http://localhost:$PORT/health > /dev/null; then
    echo ""
    echo "🎉 智能视觉助手启动成功！"
    echo "========================"
    echo "🌐 服务地址: http://localhost:$PORT"
    echo "🤖 主API: http://localhost:$PORT/v1/chat/completions"
    echo "📸 拍照页面: http://localhost:$PORT/v1/vision/camera (待实现)"
    echo "👤 注册人物: http://localhost:$PORT/v1/vision/register"
    echo "📋 人物列表: http://localhost:$PORT/v1/vision/persons"
    echo "🩺 健康检查: http://localhost:$PORT/health"
    echo "📋 日志文件: data/logs/service_*.log"
    echo "========================"
    echo ""
    echo "📋 小智后台配置："
    echo "供应器: OpenAI"
    echo "模型名称: smart-vision"
    echo "服务地址: http://$(hostname -I | awk '{print $1}'):$PORT/v1"
    echo "API密钥: sk-smart-vision-123"
    echo ""
    echo "💡 使用方法："
    echo "1. 在小智后台添加以上模型"
    echo "2. 在小智中发送图片或说'拍照'"
    echo "3. 系统会自动分析并回复"
else
    echo "❌ 服务启动失败！"
    echo "查看日志: tail -f data/logs/service_*.log"
    exit 1
fi
