#!/bin/bash
cd "$(dirname "$0")"

echo "🛑 停止智能视觉助手..."

PORT=7007

# 查找并停止服务进程
pids=$(lsof -ti:$PORT 2>/dev/null)
if [ -n "$pids" ]; then
    echo "停止进程: $pids"
    kill -9 $pids 2>/dev/null
    sleep 2
    echo "✅ 服务已停止"
else
    echo "⚠️  未找到运行中的服务"
fi

# 检查是否真的停止了
if lsof -i:$PORT > /dev/null; then
    echo "❌ 停止失败，强制清理..."
    sudo fuser -k $PORT/tcp
fi

echo "完成"
