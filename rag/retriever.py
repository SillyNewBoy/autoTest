"""
RAG 检索模块
根据 query 和 category 从向量库中检索相关 chunk
"""
import json
import chromadb
from typing import List, Dict, Any
from rag.embedder import Embedder
from utils.logger import get_logger

logger = get_logger(__name__)

# category 字段到集合名的映射
_CATEGORY_TO_COLLECTION = {
    "3c_spec": "3c_specs",
    "manual":  "manual",
}


class Retriever:
    def __init__(
        self,
        persist_directory: str,
        embedder: Embedder,
        similarity_threshold: float = 0.4,
    ):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        category: str,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        根据 query 和 category 检索相关 chunk

        Args:
            query:    用户问题
            category: "3c_spec" 或 "manual"
            top_k:    返回的最大结果数

        Returns:
            {"chunks": [...], "hit": bool}
        """
        collection_name = _CATEGORY_TO_COLLECTION.get(category)
        if not collection_name:
            logger.warning(f"未知 category '{category}'，跳过检索")
            return {"chunks": [], "hit": False}

        try:
            collection = self.client.get_collection(collection_name)
        except Exception:
            logger.warning(f"集合 '{collection_name}' 不存在，请先运行 build_index.py")
            return {"chunks": [], "hit": False}

        query_embedding = self.embedder.embed_query(query)

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB 返回 L2 距离，转为相似度分数 [0, 1]
            score = round(1 - dist / 2, 4)
            chunks.append({
                "text":     doc,
                "metadata": self._deserialize_meta(meta),
                "score":    score,
            })

        hit = bool(chunks) and chunks[0]["score"] >= self.similarity_threshold
        if not hit:
            logger.debug(f"query 未有效命中（最高分: {chunks[0]['score'] if chunks else 'N/A'}）")

        return {"chunks": chunks, "hit": hit}

    @staticmethod
    def _deserialize_meta(meta: Dict) -> Dict:
        """还原入库时序列化为字符串的 JSON 字段"""
        for key in ("operation_steps", "product_models", "related_questions", "system_versions"):
            if key in meta and isinstance(meta[key], str):
                try:
                    meta[key] = json.loads(meta[key])
                except json.JSONDecodeError:
                    pass
        return meta
