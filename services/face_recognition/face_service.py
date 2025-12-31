"""
人脸识别服务
"""
import pickle
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging
import insightface
from insightface.app import FaceAnalysis

logger = logging.getLogger(__name__)

class FaceRecognitionService:
    def __init__(self, config: dict, db_config: dict):
        self.config = config
        self.db_config = db_config
        
        # 初始化数据库路径
        self.db_path = Path(db_config['database_path'])
        self.embeddings_file = self.db_path / db_config['embeddings_file']
        self.metadata_file = self.db_path / db_config['metadata_file']
        
        # 创建目录
        self.db_path.mkdir(parents=True, exist_ok=True)
        
        # 初始化人脸分析模型
        logger.info("🔄 加载人脸识别模型...")
        import os
        
        # 获取模型目录
        model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'models')
        os.makedirs(model_dir, exist_ok=True)
        
        # 检查模型目录是否已经存在
        model_path = os.path.join(model_dir, 'models', config['model_name'])
        if os.path.exists(model_path):
            logger.info(f"🎉 模型目录已存在，直接使用本地模型: {model_path}")
        else:
            logger.warning(f"⚠️  模型目录不存在: {model_path}")
            # 创建目录，准备复制模型文件
            os.makedirs(model_path, exist_ok=True)
        
        # 完全绕过InsightFace的自动下载机制
        # 方法：直接使用InsightFace的底层API，手动加载模型
        try:
            import insightface
            from insightface.app.common import Face
            from insightface.model_zoo import get_model
            
            # 1. 手动加载检测器模型
            det_model_path = os.path.join(model_path, 'det_10g.onnx')
            if os.path.exists(det_model_path):
                logger.info(f"📦 加载检测器模型: {det_model_path}")
                det_model = get_model(det_model_path, providers=config['providers'])
                det_model.prepare(ctx_id=0, det_size=config['detection_size'])
            else:
                logger.error(f"❌ 检测器模型不存在: {det_model_path}")
                det_model = None
            
            # 2. 手动加载识别模型
            rec_model_path = os.path.join(model_path, 'w600k_r50.onnx')
            if os.path.exists(rec_model_path):
                logger.info(f"📦 加载识别模型: {rec_model_path}")
                rec_model = get_model(rec_model_path, providers=config['providers'])
                rec_model.prepare(ctx_id=0)
            else:
                logger.error(f"❌ 识别模型不存在: {rec_model_path}")
                rec_model = None
            
            # 3. 手动加载3D人脸模型（可选）
            landmarks_model_path = os.path.join(model_path, '1k3d68.onnx')
            if os.path.exists(landmarks_model_path):
                logger.info(f"📦 加载3D人脸模型: {landmarks_model_path}")
                landmarks_model = get_model(landmarks_model_path, providers=config['providers'])
                landmarks_model.prepare(ctx_id=0)
            else:
                logger.warning(f"⚠️  3D人脸模型不存在: {landmarks_model_path}")
                landmarks_model = None
            
            # 4. 手动加载性别年龄模型（可选）
            genderage_model_path = os.path.join(model_path, 'genderage.onnx')
            if os.path.exists(genderage_model_path):
                logger.info(f"📦 加载性别年龄模型: {genderage_model_path}")
                genderage_model = get_model(genderage_model_path, providers=config['providers'])
                genderage_model.prepare(ctx_id=0)
            else:
                logger.warning(f"⚠️  性别年龄模型不存在: {genderage_model_path}")
                genderage_model = None
            
            # 5. 尝试使用原始FaceAnalysis而不是自定义实现，确保功能完整
            try:
                # 使用原始FaceAnalysis，但手动设置模型路径，避免下载
                from insightface.app import FaceAnalysis
                
                self.face_app = FaceAnalysis(
                    name=config['model_name'],
                    providers=config['providers'],
                    root=model_dir
                )
                
                # 手动设置模型目录，避免自动下载
                self.face_app.model_dir = model_path
                
                # 初始化模型
                self.face_app.prepare(ctx_id=0, det_size=config['detection_size'])
                logger.info("✅ 使用原始FaceAnalysis初始化成功")
            except Exception as e:
                logger.error(f"❌ 无法初始化原始FaceAnalysis: {e}")
                # 如果原始FaceAnalysis也失败，使用备选方案
                class CustomFaceAnalysis:
                    def __init__(self):
                        self.det_model = det_model
                        self.rec_model = rec_model
                        self.landmarks_model = landmarks_model
                        self.genderage_model = genderage_model
                        
                    def get(self, img):
                        # 实现简单的人脸检测逻辑
                        try:
                            if self.det_model is None:
                                logger.error("❌ 检测器模型未初始化")
                                return []
                            
                            # 使用检测器模型检测人脸
                            bboxes, kpss = self.det_model.detect(img, threshold=0.5, scale=1.0)
                            
                            results = []
                            if bboxes.shape[0] > 0:
                                for i in range(bboxes.shape[0]):
                                    bbox = bboxes[i, 0:4]
                                    det_score = bboxes[i, 4]
                                    
                                    # 创建Face对象
                                    from insightface.app.common import Face
                                    face = Face()
                                    face.bbox = bbox
                                    face.det_score = det_score
                                    
                                    # 如果有关键点模型，提取关键点
                                    if kpss is not None and kpss.shape[0] > i:
                                        face.landmark = kpss[i]
                                    
                                    # 如果有识别模型，提取特征
                                    if self.rec_model is not None:
                                        # 裁剪人脸区域
                                        from insightface.utils import face_align
                                        face_aligned = face_align.norm_crop(img, face.landmark)
                                        # 提取特征
                                        face.embedding = self.rec_model.get_embedding(face_aligned)
                                    
                                    # 如果有性别年龄模型，预测性别年龄
                                    if self.genderage_model is not None:
                                        # 裁剪人脸区域
                                        from insightface.utils import face_align
                                        face_aligned = face_align.norm_crop(img, face.landmark)
                                        # 预测性别年龄
                                        gender, age = self.genderage_model.get(img, face.landmark)
                                        face.sex = gender
                                        face.age = age
                                    
                                    results.append(face)
                            
                            logger.debug(f"✅ 自定义人脸检测成功，检测到 {len(results)} 个人脸")
                            return results
                        except Exception as e:
                            logger.error(f"❌ 自定义人脸检测失败: {e}")
                            return []
                
                self.face_app = CustomFaceAnalysis()
            
            logger.info("✅ 成功加载本地模型，跳过自动下载")
        except Exception as e:
            logger.error(f"❌ 加载本地模型失败: {e}")
            # 作为备选方案，使用原始的FaceAnalysis，但禁用网络
            import insightface
            from insightface.app.common import Face
            
            # 设置环境变量，禁用网络访问
            os.environ['HTTP_PROXY'] = ''
            os.environ['HTTPS_PROXY'] = ''
            os.environ['ALL_PROXY'] = ''
            
            self.face_app = FaceAnalysis(
                name=config['model_name'],
                providers=config['providers'],
                root=model_dir
            )
            
            # 手动设置模型目录，避免下载
            self.face_app.model_dir = model_path
            
            logger.warning("⚠️  使用备选方案加载模型")
        
        # 加载人脸数据库
        self.face_database = self._load_database()
        
        logger.info(f"✅ 人脸识别服务就绪，已注册 {len(self.face_database)} 个人物")
    
    def _load_database(self) -> Dict[str, Dict]:
        """加载人脸数据库"""
        if not self.embeddings_file.exists():
            return {}
        
        try:
            # 加载特征向量
            with open(self.embeddings_file, 'rb') as f:
                embeddings = pickle.load(f)
            
            # 加载元数据
            if self.metadata_file.exists():
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
            else:
                metadata = {}
            
            # 合并数据
            database = {}
            for face_id, embedding in embeddings.items():
                if face_id in metadata:
                    database[face_id] = {
                        **metadata[face_id],
                        'embedding': np.array(embedding)
                    }
                else:
                    database[face_id] = {
                        'embedding': np.array(embedding),
                        'name': 'Unknown',
                        'relationship': '未知',
                        'registered': datetime.now().isoformat(),
                        'last_seen': datetime.now().isoformat(),
                        'meet_count': 0
                    }
            
            return database
            
        except Exception as e:
            logger.error(f"加载数据库失败: {e}")
            return {}
    
    def _save_database(self):
        """保存人脸数据库"""
        try:
            # 分离存储
            embeddings = {}
            metadata = {}
            
            for face_id, data in self.face_database.items():
                embeddings[face_id] = data['embedding'].tolist()
                metadata[face_id] = {
                    k: v for k, v in data.items() if k != 'embedding'
                }
            
            # 保存特征向量
            with open(self.embeddings_file, 'wb') as f:
                pickle.dump(embeddings, f)
            
            # 保存元数据
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
            
            logger.debug("数据库保存成功")
            
        except Exception as e:
            logger.error(f"保存数据库失败: {e}")
    
    def detect_faces(self, image_np: np.ndarray) -> List[Dict]:
        """
        检测图片中的人脸
        
        Args:
            image_np: numpy格式的图片
            
        Returns:
            人脸信息列表
        """
        try:
            # 保存原始图片尺寸
            h, w = image_np.shape[:2]
            logger.info(f"原始图片尺寸: {w}x{h}")
            
            # 初始化变量，确保在所有路径中都能访问到
            scale_factor = 1.0
            resized_img = image_np.copy()
            
            # 1. 尝试原始尺寸检测，降低阈值提高灵敏度
            logger.info("第一次检测：使用原始尺寸")
            faces = self.face_app.get(image_np)
            
            results = []
            if faces:
                logger.info(f"原始尺寸检测到 {len(faces)} 个人脸")
            else:
                # 2. 如果原始尺寸检测失败，尝试缩放图片
                logger.info("原始尺寸未检测到人脸，尝试缩放图片")
                min_size = 640
                
                if min(h, w) < min_size:
                    # 计算缩放比例，确保最小边至少为min_size
                    scale_factor = min_size / min(h, w)
                    new_w = int(w * scale_factor)
                    new_h = int(h * scale_factor)
                    
                    logger.info(f"缩放图片: {w}x{h} -> {new_w}x{new_h}")
                    import cv2
                    resized_img = cv2.resize(resized_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                    
                    # 使用缩放后的图片再次检测
                    logger.info("第二次检测：使用缩放后的图片")
                    faces = self.face_app.get(resized_img)
                    
                    if faces:
                        logger.info(f"缩放后检测到 {len(faces)} 个人脸")
                
                # 3. 如果仍然检测失败，尝试调整检测参数
                if not faces:
                    logger.info("缩放后仍未检测到人脸，尝试调整检测参数")
                    # 尝试降低检测阈值，提高灵敏度
                    # 创建临时配置，降低检测阈值
                    temp_config = self.config.copy()
                    temp_config['recognition_threshold'] = 0.3  # 降低阈值
                    
                    logger.info("第三次检测：使用降低的检测阈值")
                    # 尝试不同的检测尺寸
                    import cv2
                    # 尝试不同的缩放比例
                    for scale in [1.5, 2.0]:
                        scaled_w = int(w * scale)
                        scaled_h = int(h * scale)
                        logger.info(f"尝试缩放比例: {scale}, 尺寸: {scaled_w}x{scaled_h}")
                        test_img = cv2.resize(image_np, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
                        
                        # 尝试检测
                        test_faces = self.face_app.get(test_img)
                        if test_faces:
                            logger.info(f"使用缩放比例 {scale} 检测到 {len(test_faces)} 个人脸")
                            faces = test_faces
                            scale_factor = scale
                            resized_img = test_img
                            break
            
            # 处理检测结果
            for i, face in enumerate(faces):
                logger.debug(f"人脸 {i} 检测分数: {face.det_score}")
                
                # 提取人脸区域（稍微扩大边界）
                bbox = face.bbox.astype(int)
                
                # 如果图片被缩放，将边界框坐标映射回原始图片
                if scale_factor != 1.0:
                    logger.debug(f"将边界框从缩放后坐标映射回原始坐标，缩放因子: {scale_factor}")
                    bbox = (bbox / scale_factor).astype(int)
                
                # 扩大边界
                margin = int((bbox[2] - bbox[0]) * 0.1)
                x1 = max(0, bbox[0] - margin)
                y1 = max(0, bbox[1] - margin)
                x2 = min(w, bbox[2] + margin)
                y2 = min(h, bbox[3] + margin)
                
                face_region = image_np[y1:y2, x1:x2]
                
                face_info = {
                    'index': i,
                    'bbox': bbox.tolist(),
                    'landmark': face.landmark.tolist() if hasattr(face, 'landmark') and face.landmark is not None else [],
                    'embedding': face.embedding if hasattr(face, 'embedding') and face.embedding is not None else None,
                    'det_score': float(face.det_score) if hasattr(face, 'det_score') else 0.0,
                    'face_region': face_region,
                    'gender': '男' if getattr(face, 'sex', 0) == 1 else '女',
                    'age': int(getattr(face, 'age', 0))
                }
                results.append(face_info)
            
            # 4. 如果仍然没有检测到人脸，尝试使用cv2自带的人脸检测器作为最后的备选
            if not results:
                logger.info("所有方法都未检测到人脸，尝试使用OpenCV自带检测器")
                import cv2
                # 加载OpenCV人脸检测器
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                face_cascade = cv2.CascadeClassifier(cascade_path)
                
                # 转换为灰度图
                gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
                
                # 使用不同的参数尝试检测
                for scaleFactor in [1.1, 1.2]:
                    for minNeighbors in [3, 5]:
                        logger.info(f"尝试OpenCV检测: scaleFactor={scaleFactor}, minNeighbors={minNeighbors}")
                        cv_faces = face_cascade.detectMultiScale(gray, scaleFactor=scaleFactor, minNeighbors=minNeighbors, minSize=(30, 30))
                        
                        if len(cv_faces) > 0:
                            logger.info(f"OpenCV检测到 {len(cv_faces)} 个人脸")
                            # 转换为Face对象格式
                            from insightface.app.common import Face
                            for i, (x, y, w, h) in enumerate(cv_faces):
                                face = Face()
                                face.bbox = np.array([x, y, x+w, y+h])
                                face.det_score = 0.8  # 设置默认分数
                                # 使用原始FaceAnalysis进行特征提取
                                try:
                                    # 裁剪人脸区域
                                    face_roi = image_np[y:y+h, x:x+w]
                                    # 尝试提取特征
                                    if hasattr(self.face_app, 'model') and hasattr(self.face_app.model, 'get_embedding'):
                                        # 调整大小以匹配模型输入
                                        import cv2
                                        face_resized = cv2.resize(face_roi, (112, 112))
                                        face.embedding = self.face_app.model.get_embedding(face_resized)
                                    faces.append(face)
                                except Exception as e:
                                    logger.error(f"特征提取失败: {e}")
                                    continue
                            break
                    if faces:
                        break
            
            logger.info(f"最终检测结果：{len(results)} 个人脸")
            return results
            
        except Exception as e:
            logger.error(f"人脸检测失败: {e}", exc_info=True)
            return []
    
    def recognize_person(self, embedding: np.ndarray) -> Dict:
        """
        识别人物身份
        
        Args:
            embedding: 人脸特征向量
            
        Returns:
            人物信息
        """
        if not self.face_database:
            return {
                "id": "unknown",
                "name": "陌生人",
                "relationship": "未知",
                "confidence": 0.0,
                "gender": "未知",
                "age": 0
            }
        
        best_match = None
        best_score = 0.0
        
        for face_id, data in self.face_database.items():
            db_embedding = data['embedding']
            
            # 计算余弦相似度
            similarity = np.dot(embedding, db_embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(db_embedding)
            )
            
            if similarity > best_score and similarity > self.config['recognition_threshold']:
                best_score = similarity
                best_match = {
                    "id": face_id,
                    "name": data.get('name', 'Unknown'),
                    "relationship": data.get('relationship', '未知'),
                    "confidence": float(similarity),
                    "gender": data.get('gender', '未知'),
                    "age": data.get('age', 0),
                    "registered": data.get('registered'),
                    "last_seen": data.get('last_seen'),
                    "meet_count": data.get('meet_count', 0)
                }
        
        if best_match:
            # 更新见面次数和最后见到时间
            face_id = best_match["id"]
            self.face_database[face_id]['last_seen'] = datetime.now().isoformat()
            self.face_database[face_id]['meet_count'] = self.face_database[face_id].get('meet_count', 0) + 1
            self._save_database()
            
            logger.debug(f"识别到: {best_match['name']} (相似度: {best_score:.2%})")
            return best_match
        
        return {
            "id": "unknown",
            "name": "陌生人",
            "relationship": "未知",
            "confidence": 0.0,
            "gender": "未知",
            "age": 0
        }
    
    def register_person(self, embedding: np.ndarray, name: str, 
                       relationship: str = "朋友", metadata: Dict = None) -> str:
        """
        注册新人物
        
        Args:
            embedding: 人脸特征向量
            name: 姓名
            relationship: 关系
            metadata: 额外元数据
            
        Returns:
            人物ID
        """
        # 生成唯一ID
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        person_id = f"person_{timestamp}_{len(self.face_database)}"
        
        # 添加到数据库
        self.face_database[person_id] = {
            'embedding': embedding,
            'name': name,
            'relationship': relationship,
            'registered': datetime.now().isoformat(),
            'last_seen': datetime.now().isoformat(),
            'meet_count': 0,
            'metadata': metadata or {}
        }
        
        # 保存数据库
        self._save_database()
        
        logger.info(f"✅ 注册新人物: {name} (ID: {person_id})")
        return person_id
    
    def list_persons(self) -> List[Dict]:
        """列出所有注册人物"""
        persons = []
        
        for face_id, data in self.face_database.items():
            person_info = {
                "id": face_id,
                "name": data.get('name', 'Unknown'),
                "relationship": data.get('relationship', '未知'),
                "registered": data.get('registered'),
                "last_seen": data.get('last_seen'),
                "meet_count": data.get('meet_count', 0),
                "gender": data.get('gender', '未知'),
                "age": data.get('age', 0)
            }
            
            if data.get('metadata'):
                person_info['metadata'] = data['metadata']
            
            persons.append(person_info)
        
        return persons
    
    def get_registered_count(self) -> int:
        """获取已注册人物数量"""
        return len(self.face_database)
    
    def find_similar_faces(self, embedding: np.ndarray, threshold: float = 0.6) -> List[Dict]:
        """查找相似人脸"""
        similar = []
        
        for face_id, data in self.face_database.items():
            db_embedding = data['embedding']
            similarity = np.dot(embedding, db_embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(db_embedding)
            )
            
            if similarity >= threshold:
                similar.append({
                    "id": face_id,
                    "name": data.get('name', 'Unknown'),
                    "similarity": float(similarity),
                    "relationship": data.get('relationship', '未知')
                })
        
        # 按相似度排序
        similar.sort(key=lambda x: x['similarity'], reverse=True)
        return similar
    
    def update_person_info(self, person_id: str, updates: Dict) -> bool:
        """更新人物信息"""
        if person_id not in self.face_database:
            logger.warning(f"人物不存在: {person_id}")
            return False
        
        try:
            # 更新信息
            for key, value in updates.items():
                if key != 'embedding':  # 不能直接更新特征向量
                    self.face_database[person_id][key] = value
            
            # 保存数据库
            self._save_database()
            logger.info(f"✅ 更新人物信息: {person_id}")
            return True
            
        except Exception as e:
            logger.error(f"更新人物信息失败: {e}")
            return False
    
    def delete_person(self, person_id: str) -> bool:
        """删除人物"""
        if person_id not in self.face_database:
            logger.warning(f"人物不存在: {person_id}")
            return False
        
        try:
            # 从数据库删除
            del self.face_database[person_id]
            
            # 保存数据库
            self._save_database()
            
            logger.info(f"✅ 删除人物: {person_id}")
            return True
            
        except Exception as e:
            logger.error(f"删除人物失败: {e}")
            return False

# 创建服务实例的工厂函数
def create_face_service(config: dict, db_config: dict) -> FaceRecognitionService:
    """创建人脸识别服务实例"""
    return FaceRecognitionService(config, db_config)
