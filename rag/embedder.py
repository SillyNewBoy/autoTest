"""
Embedding 模型封装，使用 BGE-M3 对中文文本进行向量化
"""
from sentence_transformers import SentenceTransformer
from typing import List
from utils.logger import get_logger

logger = get_logger(__name__)


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        logger.info(f"加载 Embedding 模型: {model_name}")
        self.model = SentenceTransformer(model_name)
        logger.info("Embedding 模型加载完成")

    def embed(self, texts: List[str]) -> List[List[float]]:
        """批量 embedding，入库时使用（显示进度条）"""
        return self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=True
        ).tolist()

    def embed_query(self, text: str) -> List[float]:
        """单条 query embedding，检索时使用（不显示进度条）"""
        return self.model.encode(text, normalize_embeddings=True, show_progress_bar=False).tolist()
