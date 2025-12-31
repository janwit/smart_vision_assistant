"""
视觉语言服务 - 使用Qwen2-VL进行图片理解和自然语言生成
"""
import torch
import logging
from typing import Dict, Optional, Union
from transformers import AutoProcessor, AutoModelForVision2Seq

logger = logging.getLogger(__name__)

class VisionLanguageService:
    def __init__(self, config: dict):
        self.config = config
        self.model_name = config.get('model_name', 'Qwen/Qwen2-VL-2B-Instruct')
        
        logger.info(f"🔄 加载视觉语言模型: {self.model_name}")
        
        try:
            # 加载处理器和模型
            import os
            from pathlib import Path
            
            # 优先使用本地模型目录
            model_dir = Path(__file__).parent.parent.parent / "models"
            model_dir.mkdir(exist_ok=True)
            
            # 检查本地是否已经有模型
            local_model_path = None
            snapshots_dir = model_dir / "models--Qwen--Qwen2-VL-2B-Instruct" / "snapshots"
            if snapshots_dir.exists():
                # 获取最新的snapshot目录
                snapshot_dirs = list(snapshots_dir.glob("*") if snapshots_dir.exists() else [])
                if snapshot_dirs:
                    local_model_path = snapshot_dirs[0]  # 使用第一个snapshot目录
                    logger.info(f"📦 发现本地模型: {local_model_path}")
            
            # 使用本地模型或从缓存加载
            if local_model_path and local_model_path.exists():
                logger.info(f"🔄 从本地加载模型: {local_model_path}")
                # 使用本地模型目录直接加载
                self.processor = AutoProcessor.from_pretrained(
                    str(local_model_path),
                    cache_dir=str(model_dir),
                    trust_remote_code=True,
                    local_files_only=True  # 只使用本地文件，不尝试下载
                )
                
                self.model = AutoModelForVision2Seq.from_pretrained(
                    str(local_model_path),
                    cache_dir=str(model_dir),
                    torch_dtype=torch.float32,  # CPU使用float32
                    device_map="cpu",
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                    local_files_only=True  # 只使用本地文件，不尝试下载
                )
            else:
                # 回退到原始方式，但使用cache_dir
                logger.info(f"🔄 从缓存加载模型: {self.model_name}")
                self.processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    cache_dir=str(model_dir),
                    trust_remote_code=True
                )
                
                self.model = AutoModelForVision2Seq.from_pretrained(
                    self.model_name,
                    cache_dir=str(model_dir),
                    torch_dtype=torch.float32,  # CPU使用float32
                    device_map="cpu",
                    low_cpu_mem_usage=True,
                    trust_remote_code=True
                )
            
            self.model.eval()
            
            # 获取生成配置 - 优化生成速度
            self.max_tokens = config.get('max_tokens', 100)  # 减少生成长度
            self.temperature = config.get('temperature', 0.5)  # 降低温度，减少随机性
            self.top_p = config.get('top_p', 0.8)  # 降低top_p，减少候选词
            
            logger.info("✅ 视觉语言模型加载完成")
            
        except Exception as e:
            logger.error(f"❌ 加载视觉语言模型失败: {e}")
            raise
    
    def analyze_image(self, image, query: str = "描述这张图片") -> str:
        """
        分析图片并生成自然语言描述
        
        Args:
            image: PIL Image 或 numpy array
            query: 分析指令
            
        Returns:
            分析结果文本
        """
        try:
            # 检查图片是否有效
            if image is None:
                logger.warning("无效的图片输入，使用文本模式")
                return self.analyze_text(query)
            
            # 简化的处理方式 - 直接使用图片描述
            # 准备输入
            inputs = self.processor(
                text=query,
                images=image,
                return_tensors="pt",
                padding=True
            )
            
            # 检查输入是否有效
            if inputs is None or "input_ids" not in inputs:
                logger.warning("无法处理图片，使用文本模式")
                return self.analyze_text(query)
            
            # 生成响应 - 只使用必要的输入
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id
                )
            
            # 解码响应
            response = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            logger.debug(f"视觉分析完成，响应长度: {len(response)}")
            return response
            
        except Exception as e:
            logger.error(f"图片分析失败: {e}")
            # 出错时返回备用文本回复
            return f"我看到了一张图片，{query}"
    
    def analyze_for_makeup(self, image, additional_context: str = "") -> str:
        """美妆专用分析"""
        prompt = f"""作为专业美妆顾问，请分析这张人脸照片：

{additional_context}

请提供以下分析：
1. 肤色类型（冷/暖/中性）
2. 脸型判断和建议
3. 皮肤状况评估
4. 具体的美妆建议（底妆、眼妆、唇妆）
5. 适合的化妆品类型推荐

请用专业但亲切的语气回答。"""
        
        return self.analyze_image(image, prompt)
    
    def analyze_face_details(self, image) -> str:
        """详细人脸分析"""
        prompt = """请详细分析这张人脸照片，包括：
1. 面部特征描述（眼睛、鼻子、嘴巴等）
2. 整体印象和气质
3. 可能适合的妆容风格
4. 改善建议（如果有）

请用专业且友好的语气回答。"""
        
        return self.analyze_image(image, prompt)
    
    def describe_scene(self, image) -> str:
        """场景描述"""
        return self.analyze_image(image, "详细描述这张图片的内容")
    
    def answer_question(self, image, question: str) -> str:
        """视觉问答"""
        return self.analyze_image(image, question)
    
    def generate_conversation(self, image, context: str = "") -> str:
        """生成对话式回复"""
        if image is None:
            # 没有图片，直接生成文本回复
            return self.analyze_text(context)
        
        if context:
            prompt = f"基于以下对话历史和图片，请给出回复：\n{context}\n\n图片内容："
        else:
            prompt = "看到这张图片，你有什么想说的吗？请用自然对话的方式回复。"
        
        return self.analyze_image(image, prompt)
    
    def analyze_text(self, text: str) -> str:
        """
        仅分析文本，不处理图片
        
        Args:
            text: 文本内容
            
        Returns:
            分析结果文本
        """
        try:
            # 准备输入 - 只处理文本
            inputs = self.processor(
                text=text,
                return_tensors="pt"
            )
            
            # 生成响应
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    pad_token_id=self.processor.tokenizer.pad_token_id
                )
            
            # 解码响应
            response = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            # 提取助手回复部分
            if "助手:" in response:
                response = response.split("助手:")[-1].strip()
            elif "assistant:" in response:
                response = response.split("assistant:")[-1].strip()
            
            return response
            
        except Exception as e:
            logger.error(f"文本分析失败: {e}")
            return f"抱歉，分析文本时出现错误: {str(e)}"
    
    def batch_analyze(self, images, queries=None) -> list:
        """批量分析多张图片"""
        if queries is None:
            queries = ["描述这张图片"] * len(images)
        
        results = []
        for img, query in zip(images, queries):
            results.append(self.analyze_image(img, query))
        
        return results

# 创建服务实例的工厂函数
def create_vision_service(config: dict) -> VisionLanguageService:
    """创建视觉语言服务实例"""
    return VisionLanguageService(config)
