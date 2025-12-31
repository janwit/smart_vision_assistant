#!/usr/bin/env python3
"""
智能视觉助手 - 测试UI
功能：提供WEB界面，用于上传图片并测试视觉识别功能
"""

import os
import sys
import base64
import requests
from pathlib import Path
from flask import Flask, render_template_string, request, jsonify
from flask_cors import CORS

# 添加项目路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# 从配置文件获取API地址
from config.settings import SERVICE_CONFIG

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 主API地址
API_BASE_URL = f"http://localhost:{SERVICE_CONFIG['port']}/v1"

# HTML模板
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>智能视觉助手 - 测试界面</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
            padding: 30px;
        }
        
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 30px;
            font-size: 28px;
        }
        
        .upload-section {
            margin-bottom: 30px;
        }
        
        .form-group {
            margin-bottom: 20px;
        }
        
        label {
            display: block;
            margin-bottom: 8px;
            font-weight: 600;
            color: #555;
        }
        
        .file-input {
            border: 2px dashed #ddd;
            border-radius: 10px;
            padding: 20px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            background: #f9f9f9;
        }
        
        .file-input:hover {
            border-color: #667eea;
            background: #f0f4ff;
        }
        
        .file-input input[type="file"] {
            display: none;
        }
        
        .file-placeholder {
            color: #999;
        }
        
        .file-selected {
            color: #667eea;
            font-weight: 600;
        }
        
        textarea {
            width: 100%;
            padding: 15px;
            border: 2px solid #ddd;
            border-radius: 10px;
            resize: vertical;
            min-height: 100px;
            font-family: inherit;
            font-size: 14px;
            transition: border-color 0.3s ease;
        }
        
        textarea:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        
        button {
            width: 100%;
            padding: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
        }
        
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        
        button:active {
            transform: translateY(0);
        }
        
        button:disabled {
            opacity: 0.7;
            cursor: not-allowed;
            transform: none;
        }
        
        .result-section {
            margin-top: 30px;
            padding: 20px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            background: #fafafa;
        }
        
        .result-section h2 {
            color: #333;
            margin-bottom: 15px;
            font-size: 20px;
        }
        
        .result-content {
            background: white;
            padding: 20px;
            border-radius: 8px;
            border-left: 4px solid #667eea;
            white-space: pre-wrap;
            line-height: 1.6;
            font-size: 15px;
        }
        
        .image-preview {
            margin: 20px 0;
            text-align: center;
        }
        
        .image-preview img {
            max-width: 100%;
            max-height: 400px;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
        }
        
        .loading {
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid rgba(255,255,255,.3);
            border-radius: 50%;
            border-top-color: #fff;
            animation: spin 1s ease-in-out infinite;
        }
        
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        
        .error {
            color: #dc3545;
            background: #f8d7da;
            padding: 15px;
            border-radius: 8px;
            margin-top: 15px;
            border: 1px solid #f5c6cb;
        }
        
        .success {
            color: #155724;
            background: #d4edda;
            padding: 15px;
            border-radius: 8px;
            margin-top: 15px;
            border: 1px solid #c3e6cb;
        }
        
        .stats {
            display: flex;
            justify-content: space-around;
            margin-top: 20px;
            padding: 15px;
            background: #f0f4ff;
            border-radius: 10px;
        }
        
        .stat-item {
            text-align: center;
        }
        
        .stat-label {
            font-size: 12px;
            color: #666;
            margin-bottom: 5px;
        }
        
        .stat-value {
            font-size: 24px;
            font-weight: 700;
            color: #667eea;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>📸 智能视觉助手 - 测试界面</h1>
        
        <div class="upload-section">
            <form id="test-form">
                <div class="form-group">
                    <label for="image-upload">选择图片</label>
                    <div class="file-input" onclick="document.getElementById('image-file').click()">
                        <input type="file" id="image-file" accept="image/*" onchange="handleFileSelect(this)">
                        <div id="file-info" class="file-placeholder">点击选择图片或拖拽文件到此处</div>
                    </div>
                </div>
                
                <div class="form-group">
                    <label for="question">问题（可选）</label>
                    <textarea id="question" placeholder="例如：描述一下图片内容，这个人是谁，他的心情如何等..."></textarea>
                </div>
                
                <div class="image-preview" id="image-preview"></div>
                
                <button type="submit" id="submit-btn">
                    <span id="btn-text">开始分析</span>
                    <span id="btn-loading" class="loading" style="display: none;"></span>
                </button>
            </form>
        </div>
        
        <div class="result-section">
            <h2>📊 分析结果</h2>
            <div id="result" class="result-content">等待分析...</div>
            <div id="stats" class="stats" style="display: none;">
                <div class="stat-item">
                    <div class="stat-label">处理时间</div>
                    <div class="stat-value" id="time-stat">0.00s</div>
                </div>
                <div class="stat-item">
                    <div class="stat-label">人脸数量</div>
                    <div class="stat-value" id="face-stat">0</div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        let selectedFile = null;
        
        function handleFileSelect(input) {
            if (input.files && input.files[0]) {
                selectedFile = input.files[0];
                const reader = new FileReader();
                
                reader.onload = function(e) {
                    // 显示图片预览
                    const preview = document.getElementById('image-preview');
                    preview.innerHTML = `<img src="${e.target.result}" alt="图片预览">`;
                    
                    // 更新文件信息
                    const fileInfo = document.getElementById('file-info');
                    fileInfo.textContent = selectedFile.name;
                    fileInfo.className = 'file-selected';
                }
                
                reader.readAsDataURL(selectedFile);
            }
        }
        
        document.getElementById('test-form').addEventListener('submit', async function(e) {
            e.preventDefault();
            
            if (!selectedFile) {
                alert('请先选择一张图片！');
                return;
            }
            
            const btn = document.getElementById('submit-btn');
            const btnText = document.getElementById('btn-text');
            const btnLoading = document.getElementById('btn-loading');
            const resultDiv = document.getElementById('result');
            
            // 显示加载状态
            btn.disabled = true;
            btnText.textContent = '分析中...';
            btnLoading.style.display = 'inline-block';
            resultDiv.textContent = '正在分析，请稍候...';
            
            try {
                // 读取文件为base64
                const reader = new FileReader();
                const base64Data = await new Promise((resolve, reject) => {
                    reader.onload = (e) => resolve(e.target.result);
                    reader.onerror = reject;
                    reader.readAsDataURL(selectedFile);
                });
                
                const question = document.getElementById('question').value.trim();
                const startTime = performance.now();
                
                // 发送请求到API
                const response = await fetch('/api/test', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        image: base64Data,
                        question: question
                    })
                });
                
                const endTime = performance.now();
                const processingTime = (endTime - startTime) / 1000;
                
                const data = await response.json();
                
                if (data.success) {
                    // 显示结果
                    resultDiv.textContent = data.text;
                    
                    // 显示统计信息
                    const statsDiv = document.getElementById('stats');
                    statsDiv.style.display = 'flex';
                    
                    document.getElementById('time-stat').textContent = `${processingTime.toFixed(2)}s`;
                    
                    // 尝试从结果中提取人脸数量
                    const faceMatch = data.text.match(/检测到 (\d+) 个人脸/);
                    document.getElementById('face-stat').textContent = faceMatch ? faceMatch[1] : '0';
                } else {
                    resultDiv.innerHTML = `<div class="error">分析失败：${data.error || '未知错误'}</div>`;
                }
            } catch (error) {
                console.error('请求错误:', error);
                resultDiv.innerHTML = `<div class="error">请求失败：${error.message}</div>`;
            } finally {
                // 恢复按钮状态
                btn.disabled = false;
                btnText.textContent = '开始分析';
                btnLoading.style.display = 'none';
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    """首页"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/test', methods=['POST'])
def test_api():
    """测试API，转发请求到主服务"""
    try:
        data = request.json
        image_base64 = data.get('image')
        question = data.get('question', '')
        
        if not image_base64:
            return jsonify({'success': False, 'error': '缺少图片数据'})
        
        # 构建请求数据
        request_data = {
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {
                            'type': 'image_url',
                            'image_url': {'url': image_base64}
                        },
                        {
                            'type': 'text',
                            'text': question
                        }
                    ]
                }
            ],
            'model': 'smart-vision'
        }
        
        # 发送请求到主API
        api_url = f"{API_BASE_URL}/chat/completions"
        response = requests.post(api_url, json=request_data, timeout=60)
        response.raise_for_status()
        
        return response.json()
    except requests.exceptions.RequestException as e:
        return jsonify({'success': False, 'error': f'API请求失败：{str(e)}'})
    except Exception as e:
        return jsonify({'success': False, 'error': f'处理失败：{str(e)}'})

@app.route('/api/health')
def api_health():
    """API健康检查"""
    try:
        response = requests.get(f"{API_BASE_URL.replace('/v1', '')}/health", timeout=5)
        response.raise_for_status()
        return jsonify({'success': True, 'status': 'healthy'})
    except Exception as e:
        return jsonify({'success': False, 'error': f'主服务不可用：{str(e)}'})

if __name__ == '__main__':
    port = SERVICE_CONFIG.get('test_ui_port', 8080)
    
    print(f"""
    🎯 智能视觉助手测试UI启动成功！
    ========================================
    访问地址: http://localhost:{port}
    
    📍 功能说明：
    1. 上传图片进行视觉分析
    2. 支持添加问题进行交互式分析
    3. 实时显示分析结果和处理时间
    4. 支持多种图片格式
    
    🔧 技术栈：
    - Flask + HTML + CSS + JavaScript
    - 支持拖拽上传
    - 实时预览
    - 响应式设计
    ========================================
    """)
    
    app.run(host='0.0.0.0', port=port, debug=True)
