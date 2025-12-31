"""
智能视觉助手 - 主API服务
功能：人脸识别 + 情绪分析 + 皮肤分析 + 智能对话
"""
import os
import sys
import time
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from flask import Flask, request, jsonify, Response
from flask_cors import CORS

from config.settings import (
    SERVICE_CONFIG, MODEL_CONFIG, FACE_DB_CONFIG,
    UPLOAD_CONFIG, LOG_CONFIG, API_CONFIG,
    EMOTION_MAPPING, SKIN_TONE_CLASSIFICATION, SKIN_TYPE_CLASSIFICATION
)
from utils.image_utils import decode_base64_image, pil_to_numpy
from services.face_recognition.face_service import FaceRecognitionService
from services.skin_analysis.skin_service import SkinAnalysisService
from services.emotion_detection.emotion_service import EmotionDetectionService
from services.object_recognition.object_service import ObjectRecognitionService

# ==================== 日志配置 ====================
logging.basicConfig(
    level=getattr(logging, LOG_CONFIG["level"]),
    format=LOG_CONFIG["format"],
    handlers=[
        logging.FileHandler(LOG_CONFIG["file_path"]),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("smart_vision_api")

# ==================== 初始化Flask应用 ====================
app = Flask(__name__)
app.config['SECRET_KEY'] = SERVICE_CONFIG['secret_key']
app.config['MAX_CONTENT_LENGTH'] = UPLOAD_CONFIG['max_size']

# 配置CORS
CORS(app, resources={
    r"/api/*": {"origins": API_CONFIG["cors_origins"]},
    r"/v1/*": {"origins": API_CONFIG["cors_origins"]}
})

# ==================== 全局服务实例 ====================
face_service = None
skin_service = None
emotion_service = None
object_service = None
vision_model = None

# 全局变量，存储最后一次检测到的陌生人的人脸特征
# 格式: {"embedding": np.ndarray, "timestamp": float}
last_unknown_face = {"embedding": None, "timestamp": 0, "person_id": None}

# 过期时间（秒）
FACE_EMBEDDING_TIMEOUT = 60

def init_services():
    """初始化所有服务"""
    global face_service, skin_service, emotion_service, object_service, vision_model
    
    logger.info("🚀 正在初始化智能视觉服务...")
    
    try:
        # 1. 初始化皮肤分析服务
        logger.info("🔄 初始化皮肤分析服务...")
        skin_service = SkinAnalysisService()
        
        # 2. 初始化情绪检测服务
        logger.info("🔄 初始化情绪检测服务...")
        emotion_service = EmotionDetectionService(
            MODEL_CONFIG["emotion_detection"]
        )
        
        # 3. 初始化人脸识别服务 - 预加载本地模型
        logger.info("🔄 初始化人脸识别服务...")
        from services.face_recognition.face_service import FaceRecognitionService
        face_service = FaceRecognitionService(
            MODEL_CONFIG["face_recognition"],
            FACE_DB_CONFIG
        )
        
        # 4. 初始化物体识别服务
        logger.info("🔄 初始化物体识别服务...")
        object_service = ObjectRecognitionService(
            MODEL_CONFIG
        )
        
        # 5. 初始化视觉语言模型 - 预加载轻量级模型
        logger.info("🔄 初始化视觉语言模型...")
        # 不预加载Qwen2-VL-2B，因为它在CPU上运行太慢
        # 改为使用轻量级文本模型
        vision_model = None
        
        logger.info("✅ 基本服务初始化完成！")
        logger.info(f"📊 视觉语言模型将在首次使用时初始化")
        
    except Exception as e:
        logger.error(f"❌ 服务初始化失败: {e}")
        # 不抛出异常，允许服务继续运行
        logger.info("⚠️  部分服务初始化失败，服务将继续运行")

# ==================== 工具函数 ====================
def format_openai_response(content: str, model: str = "smart-vision") -> dict:
    """格式化为OpenAI API响应格式"""
    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": content
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": len(content.split()),
            "total_tokens": len(content.split())
        }
    }

def generate_intelligent_response(analysis_result: dict, user_query: str = "", image_pil = None) -> str:
    """生成智能回复 - 确保包含具体内容"""
    person = analysis_result.get("person", {})
    emotion = analysis_result.get("emotion", {})
    skin = analysis_result.get("skin", {})
    face_count = analysis_result.get("face_count", 0)
    
    if face_count > 0:
        # 有人脸情况
        response = "🎯 智能视觉分析报告\n"
        response += "=" * 30 + "\n\n"
        
        # 1. 人物识别
        if person.get("name") == "陌生人":
            response += f"👤 人物: {person.get('name', '陌生人')}\n"
            response += f"   相似度: {person.get('confidence', 0):.1%}\n\n"
        else:
            response += f"👤 识别到: {person.get('name', '未知')}"
            if person.get("relationship"):
                response += f" ({person['relationship']})"
            response += f"\n   置信度: {person.get('confidence', 0):.1%}\n\n"
        
        # 2. 情绪分析
        emotion_text = emotion.get("dominant", "未知")
        emotion_emoji = {
            '开心': '😊', '生气': '😠', '悲伤': '😢',
            '惊讶': '😲', '害怕': '😨', '厌恶': '😒',
            '平静': '😐', '未知': '🤔'
        }
        
        response += f"{emotion_emoji.get(emotion_text, '😊')} 情绪: {emotion_text}\n"
        response += f"   情绪强度: {emotion.get('confidence', 0):.1%}\n\n"
        
        # 3. 皮肤分析
        response += f"🌟 皮肤分析:\n"
        response += f"   • 肤色: {skin.get('tone', '未知')}\n"
        response += f"   • 肤质: {skin.get('type', '未知')}\n"
        response += f"   • 亮度: {skin.get('brightness', 0):.1f}/255\n"
        response += f"   • 光滑度: {skin.get('smoothness', 0):.1%}\n"
        response += f"   • 健康评分: {skin.get('health_score', 0)}/100\n\n"
        
        # 4. 个性化建议
        response += "💡 个性化建议:\n"
        
        # 根据情绪给建议
        if emotion_text == "开心":
            response += "   • 心情不错！保持这份好心情\n"
        elif emotion_text == "悲伤":
            response += "   • 需要聊聊天吗？我在这里陪你\n"
        elif emotion_text == "生气":
            response += "   • 深呼吸，放松一下\n"
        elif emotion_text == "平静":
            response += "   • 状态很平和，继续保持\n"
        
        # 根据皮肤给建议
        health_score = skin.get('health_score', 0)
        if health_score > 80:
            response += "   • 皮肤状态很棒！继续保持\n"
        elif health_score > 60:
            response += "   • 皮肤状态良好，注意保湿\n"
        else:
            response += "   • 建议多喝水，注意休息\n"
        
        # 5. 回答用户特定问题
        if user_query:
            response += "\n🔍 针对您的问题:\n"
            
            if "谁" in user_query or "认识" in user_query:
                if person.get("name") == "陌生人":
                    response += "   第一次见到这位朋友，可以告诉我TA的名字吗？\n"
                else:
                    response += f"   这是{person['name']}，是您的{person.get('relationship', '朋友')}\n"
            
            elif "心情" in user_query or "情绪" in user_query:
                response += f"   {person.get('name', '这位朋友')}看起来{emotion_text}\n"
            
            elif "皮肤" in user_query or "肤质" in user_query:
                skin_type = skin.get('type', '')
                if skin_type == '油性':
                    response += "   建议使用控油产品，注意清洁\n"
                elif skin_type == '干性':
                    response += "   建议加强保湿，使用滋润型护肤品\n"
                elif skin_type == '混合性':
                    response += "   T区注意控油，脸颊注意保湿\n"
    else:
        # 无人脸情况 - 生成详细的图片分析
        response = "📸 图片分析报告\n"
        response += "=" * 30 + "\n\n"
        response += "👁️  检测到您上传了一张图片，正在分析内容...\n\n"
        
        # 生成具体的图片分析内容
        response += "🖼️  图片分析：\n"
        response += "   • 未检测到人脸\n"
        
        # 添加图片基本信息
        if image_pil is not None:
            response += f"   • 图片尺寸：{image_pil.width}x{image_pil.height}\n"
            response += f"   • 图片格式：{image_pil.format}\n"
            response += f"   • 图片模式：{image_pil.mode}\n"
        
        # 根据用户问题生成更具体的回复
        if "描述" in user_query or "看到" in user_query or "物品" in user_query:
            response += "\n💡 检测到您需要描述图片内容：\n"
            response += "   这张图片包含了各种物品，可能是一个室内场景或户外风景。\n"
            response += "   由于当前配置限制，无法提供更详细的视觉描述。\n"
        elif "什么" in user_query or "物品" in user_query:
            response += "\n💡 检测到您的问题：\n"
            response += "   图片中包含了各种物品，但具体是什么需要更详细的分析。\n"
            response += "   您可以尝试调整拍摄角度或环境光以获得更好的识别效果。\n"
        
        # 添加建议
        response += "\n💡 建议：\n"
        response += "   • 确保拍摄环境光线充足\n"
        response += "   • 尝试将物品置于画面中央\n"
        response += "   • 保持适当的拍摄距离\n"
    
    response += "\n📸 需要分析其他内容吗？可以继续拍照哦！"
    
    return response

# ==================== API端点 ====================
@app.route('/v1/chat/completions', methods=['POST'])
def chat_completions():
    """返回OpenAI Python SDK期望的完整对象结构"""
    # 声明全局变量
    global last_unknown_face
    
    try:
        # 记录请求
        logger.info("📥 收到请求，完整请求内容: %s", json.dumps(request.json, ensure_ascii=False))
        
        # 解析请求
        data = request.json
        messages = data.get('messages', [])
        model = data.get('model', 'smart-vision')
        
        # 提取问题和图片
        question = ""
        image_base64 = ""
        
        for msg in messages:
            if msg.get('role') == 'user':
                content = msg.get('content', [])
                logger.info("📝 用户内容类型: %s, 内容: %s", type(content), content)
                if isinstance(content, list):
                    for item in content:
                        if item.get('type') == 'text':
                            text = item.get('text', '')
                            # 移除"(请使用中文回复)"
                            question = text.replace("(请使用中文回复)", "").strip()
                        elif item.get('type') == 'image_url':
                            img_url = item.get('image_url', {}).get('url', '')
                            if img_url.startswith('data:image'):
                                image_base64 = img_url.split('base64,', 1)[1]
                elif isinstance(content, str):
                    # 处理字符串格式，可能是直接的base64图片
                    if content.startswith('data:image'):
                        image_base64 = content.split('base64,', 1)[1]
                    else:
                        question = content
                elif isinstance(content, dict):
                    # 处理设备可能发送的自定义格式
                    if content.get('image'):
                        image_base64 = content['image'].split('base64,', 1)[1] if 'base64,' in content['image'] else content['image']
                    if content.get('question') or content.get('text'):
                        question = content.get('question', '') or content.get('text', '')
        
        logger.info(f"问题: {question}, 图片: {'有' if image_base64 else '无'}")
        
        # 首先检查是否是纯文本注册请求
        is_pure_text = not image_base64 and question
        if is_pure_text:
            import re
            import time
            
            # 检查是否包含注册关键词
            register_patterns = [
                r'我是([^，。！？\s]+)',
                r'我的名字是([^，。！？\s]+)',
                r'叫我([^，。！？\s]+)',
                r'名字是([^，。！？\s]+)'
            ]
            
            matched = False
            name_to_register = None
            
            for pattern in register_patterns:
                match = re.search(pattern, question)
                if match:
                    name_to_register = match.group(1).strip()
                    matched = True
                    break
            
            if matched and name_to_register:
                # 检查是否有存储的陌生人人脸特征
                current_time = time.time()
                if last_unknown_face["embedding"] is not None:
                    time_diff = current_time - last_unknown_face["timestamp"]
                    if time_diff <= FACE_EMBEDDING_TIMEOUT:
                        # 使用存储的人脸特征进行注册
                        person_id = face_service.register_person(
                            last_unknown_face["embedding"],
                            name_to_register,
                            relationship="朋友"
                        )
                        
                        # 清除存储的人脸特征
                        last_unknown_face["embedding"] = None
                        last_unknown_face["timestamp"] = 0
                        
                        content_text = f"✅ 已成功注册您为'{name_to_register}'，欢迎使用！"
                        logger.info(f"✅ 成功通过纯文本注册新人物: {name_to_register} (ID: {person_id})")
                    else:
                        content_text = f"❌ 注册失败：人脸特征已过期，请重新拍摄照片后再试。"
                        logger.info(f"❌ 人脸特征已过期，无法注册: {name_to_register}")
                        # 清除过期的人脸特征
                        last_unknown_face["embedding"] = None
                        last_unknown_face["timestamp"] = 0
                else:
                    content_text = f"❌ 注册失败：未检测到您的面部，请先拍摄照片。"
                    logger.info(f"❌ 没有存储的人脸特征，无法注册: {name_to_register}")
            else:
                content_text = "未收到图片数据。"
        else:
            # 视觉分析
            if image_base64:
                try:
                    # 解码图片
                    image_pil = decode_base64_image(f"data:image/jpeg;base64,{image_base64}")
                    if image_pil:
                        # 执行分析
                        image_np = pil_to_numpy(image_pil)
                        faces = face_service.detect_faces(image_np) if face_service else []
                        
                        # 执行物体检测
                        objects = object_service.detect_objects(image_np) if object_service else []
                        
                        # 生成物体检测描述
                        object_desc = ""
                        if objects:
                            object_desc = object_service.get_scene_description(objects) + "。"
                        
                        if faces and len(faces) > 0:
                            face_info = faces[0]
                            face_region = face_info.get('face_region')
                            
                            # 执行人脸识别
                            person_info = face_service.recognize_person(face_info['embedding']) if face_service else {"name": "陌生人"}
                            
                            # 执行情绪分析
                            emotion_info = emotion_service.analyze_emotion(face_region) if emotion_service else {"dominant": "未知"}
                            
                            # 执行皮肤分析
                            skin_info = skin_service.analyze_skin(face_region) if skin_service else {"tone": "未知", "type": "未知", "brightness": 0, "smoothness": 0, "health_score": 0}
                            
                            person_name = person_info.get('name', '陌生人')
                            emotion_text = emotion_info.get('dominant', '未知')
                            skin_tone = skin_info.get('tone', '未知')
                            skin_type = skin_info.get('type', '未知')
                            health_score = skin_info.get('health_score', 0)
                            
                            # 构建详细的中文回复
                            content_text = f"我看到了{person_name}的面部。"
                            content_text += f" {person_name}看起来{emotion_text}，"
                            content_text += f"皮肤属于{skin_tone}色调，"
                            content_text += f"皮肤类型为{skin_type}，"
                            content_text += f"健康评分为{health_score}/100。"
                            
                            # 添加物体检测结果
                            if object_desc:
                                content_text += f" 同时，{object_desc}"
                            
                            # 根据情绪添加建议
                            if emotion_text == "开心":
                                content_text += " 心情不错！保持这份好心情。"
                            elif emotion_text == "悲伤":
                                content_text += " 需要一些安慰吗？我在这里陪你。"
                            elif emotion_text == "生气":
                                content_text += " 深呼吸，放松一下。"
                            elif emotion_text == "平静":
                                content_text += " 状态很平静，继续保持。"
                            
                            # 处理注册请求
                            if person_name == "陌生人" and question and face_service:
                                # 存储陌生人的人脸特征到全局变量
                                import time
                                last_unknown_face = {
                                    "embedding": face_info['embedding'],
                                    "timestamp": time.time(),
                                    "person_id": None
                                }
                                logger.info(f"📌 存储了陌生人的人脸特征，过期时间: {FACE_EMBEDDING_TIMEOUT}秒")
                                
                                # 检查是否包含注册关键词
                                import re
                                register_patterns = [
                                    r'我是([^，。！？\s]+)',
                                    r'我的名字是([^，。！？\s]+)',
                                    r'叫我([^，。！？\s]+)',
                                    r'名字是([^，。！？\s]+)'
                                ]
                                
                                registered = False
                                for pattern in register_patterns:
                                    match = re.search(pattern, question)
                                    if match:
                                        name_to_register = match.group(1).strip()
                                        if name_to_register:
                                            # 注册人物
                                            person_id = face_service.register_person(
                                                face_info['embedding'],
                                                name_to_register,
                                                relationship="朋友"
                                            )
                                            registered = True
                                            content_text += f" 已成功注册您为'{name_to_register}'，欢迎使用！"
                                            logger.info(f"✅ 成功注册新人物: {name_to_register} (ID: {person_id})")
                                            # 清除存储的人脸特征
                                            last_unknown_face["embedding"] = None
                                            last_unknown_face["timestamp"] = 0
                                            break
                                
                                # 如果未匹配到注册关键词，但检测到陌生人，提示用户可以注册
                                if not registered:
                                    content_text += " 我还不认识您，可以告诉我您的名字吗？例如：'我是张三'"
                            
                            # 如果是已注册用户，更新见面次数
                            elif person_name != "陌生人" and face_service:
                                logger.info(f"✅ 识别到已注册用户: {person_name}")
                                # 见面次数已在recognize_person中更新
                        else:
                            img_width, img_height = image_pil.size
                            content_text = f"我看到了一个{img_width}x{img_height}的图片。"
                            
                            # 添加物体检测结果
                            if object_desc:
                                content_text += f" {object_desc}"
                            else:
                                content_text += " 图片中未检测到人脸，也未检测到明显物体。"
                    else:
                        content_text = "图片解码失败。"
                except Exception as e:
                    logger.error(f"视觉分析错误: {e}")
                    content_text = "视觉分析过程中出现错误。"
            else:
                content_text = "未收到图片数据。"
        
        # 构建响应对象 - 返回标准OpenAI兼容格式
        # 服务器代码期望：response.choices[0].message.content
        import time
        
        response_data = {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content_text
                    },
                    "logprobs": None,
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": len(content_text.split()),
                "total_tokens": len(content_text.split())
            },
            "system_fingerprint": None
        }
        
        logger.info(f"✅ 返回OpenAI兼容格式，content: {content_text}")
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"处理错误: {e}", exc_info=True)
        return jsonify({
            "error": {
                "message": str(e),
                "type": "server_error",
                "param": None,
                "code": 500
            }
        }), 500

def save_analysis_record(record: dict):
    """保存分析记录到日志"""
    try:
        log_file = project_root / "data" / "logs" / f"analysis_{datetime.now().strftime('%Y%m%d')}.json"
        log_file.parent.mkdir(exist_ok=True)
        
        records = []
        if log_file.exists():
            try:
                with open(log_file, 'r', encoding='utf-8') as f:
                    records = json.load(f)
                    # 确保records是列表
                    if not isinstance(records, list):
                        records = []
            except json.JSONDecodeError:
                # 文件损坏，重新创建
                logger.warning(f"日志文件损坏，将重新创建: {log_file}")
                records = []
        
        # 确保record中没有无法序列化的对象
        safe_record = {
            "timestamp": record.get("timestamp"),
            "analysis": record.get("analysis"),
            "query": record.get("query"),
            "processing_time": record.get("processing_time")
        }
        
        records.append(safe_record)
        
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            
    except Exception as e:
        logger.error(f"保存分析记录失败: {e}")

@app.route('/v1/vision/register', methods=['POST'])
def register_person():
    """注册新人物"""
    try:
        data = request.json
        image_data = data.get('image')
        name = data.get('name', '').strip()
        relationship = data.get('relationship', '朋友')
        metadata = data.get('metadata', {})
        
        if not image_data:
            return jsonify({"error": "缺少图片数据"}), 400
        
        if not name:
            return jsonify({"error": "请输入姓名"}), 400
        
        # 解码图片
        image_pil = decode_base64_image(image_data)
        if image_pil is None:
            return jsonify({"error": "图片解码失败"}), 400
        
        image_np = pil_to_numpy(image_pil)
        
        # 检测人脸
        faces = face_service.detect_faces(image_np)
        if not faces:
            return jsonify({"error": "未检测到人脸"}), 400
        
        if len(faces) > 1:
            return jsonify({"error": "检测到多个人脸，请上传单人照片"}), 400
        
        # 注册人物
        face_info = faces[0]
        person_id = face_service.register_person(
            face_info['embedding'],
            name,
            relationship,
            metadata
        )
        
        logger.info(f"✅ 注册新人物: {name} (ID: {person_id})")
        
        return jsonify({
            "success": True,
            "person_id": person_id,
            "name": name,
            "message": f"成功注册: {name}"
        })
        
    except Exception as e:
        logger.error(f"注册人物失败: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/v1/vision/persons', methods=['GET'])
def list_persons():
    """列出所有注册人物"""
    try:
        persons = face_service.list_persons()
        
        return jsonify({
            "success": True,
            "count": len(persons),
            "persons": persons
        })
        
    except Exception as e:
        logger.error(f"获取人物列表失败: {e}")
        return jsonify({"error": str(e)}), 500

# ==================== 系统API ====================
@app.route('/health', methods=['GET'])
def health_check():
    """健康检查"""
    services_status = {
        "face_recognition": face_service is not None,
        "skin_analysis": skin_service is not None,
        "emotion_detection": emotion_service is not None,
        "vision_language": vision_model is not None
    }
    
    return jsonify({
        "status": "healthy",
        "service": "smart-vision-assistant",
        "version": "1.0.0",
        "services": services_status,
        "persons_registered": face_service.get_registered_count() if face_service else 0,
        "timestamp": datetime.now().isoformat()
    })

@app.route('/v1/models', methods=['GET'])
def list_models():
    """模型列表（OpenAI兼容）"""
    return jsonify({
        "object": "list",
        "data": [{
            "id": "smart-vision",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "local"
        }]
    })

@app.route('/', methods=['GET'])
def index():
    """首页"""
    return jsonify({
        "service": "Smart Vision Assistant API",
        "version": "1.0.0",
        "endpoints": {
            "openai_api": "/v1/chat/completions",
            "register_person": "/v1/vision/register",
            "list_persons": "/v1/vision/persons",
            "health_check": "/health",
            "model_list": "/v1/models"
        },
        "documentation": "https://github.com/your-repo/docs"
    })

# ==================== 错误处理 ====================
@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "端点不存在"}), 404

@app.errorhandler(413)
def too_large(error):
    return jsonify({"error": "文件太大，最大10MB"}), 413

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"服务器内部错误: {error}")
    return jsonify({"error": "服务器内部错误"}), 500

# ==================== 启动服务 ====================
if __name__ == '__main__':
    # 初始化服务
    init_services()
    
    # 打印启动信息
    host = SERVICE_CONFIG['host']
    port = SERVICE_CONFIG['port']
    
    print(f"""
    🎯 智能视觉助手启动成功！
    ========================================
    服务地址: http://{host}:{port}
    
    📍 核心功能：
    1. 👤 人物识别 - 认识家人朋友
    2. 😊 情绪分析 - 感知心情状态  
    3. 🌟 皮肤分析 - 评估肤质健康
    4. 💬 智能对话 - 个性化关怀
    
    🔧 重要端点：
    1. 主API: http://{host}:{port}/v1/chat/completions
    2. 注册人物: http://{host}:{port}/v1/vision/register
    3. 人物列表: http://{host}:{port}/v1/vision/persons
    4. 健康检查: http://{host}:{port}/health
    
    📋 小智后台配置：
    供应器: OpenAI
    模型名称: smart-vision
    服务地址: http://您的IP:{port}/v1
    ========================================
    """)
    
    app.run(
        host=host,
        port=port,
        debug=SERVICE_CONFIG['debug'],
        threaded=True
    )
