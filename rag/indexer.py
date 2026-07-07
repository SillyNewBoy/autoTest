"""
知识库索引模块
负责将 3C 规格参数 JSON 和玩机手册 JSON 切片后入库
"""
import re
import json
import chromadb
from typing import List, Dict
from rag.embedder import Embedder
from utils.logger import get_logger

logger = get_logger(__name__)

# 图标占位符正则，预编译避免循环内重复编译
_ICON_PATTERN = re.compile(r"<图标[a-f0-9]+>")


class Indexer:
    def __init__(
        self,
        persist_directory: str,
        embedder: Embedder,
        upsert_batch_size: int = 64,
    ):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.embedder = embedder
        self.upsert_batch_size = upsert_batch_size

    # ──────────────────────────────────────────────
    # 3C 规格参数入库：产品 × 参数组 切片
    # ──────────────────────────────────────────────
    def index_3c_specs(self, json_path: str, collection_name: str = "3c_specs"):
        """将 3C 规格参数 JSON 按产品×参数组切片入库"""
        logger.info(f"开始索引 3C 规格参数: {json_path}")
        collection = self.client.get_or_create_collection(collection_name)

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        chunks, metadatas, ids = [], [], []
        category_name = data.get("category_name", "")

        for series_key, series in data.get("series", {}).items():  # fix: 补默认值 {}
            series_name = series.get("series_name", series_key)
            for product_key, product in series.get("products", {}).items():
                product_name = product.get("product_name", product_key)
                product_id   = product.get("product_id", product_key)  # fix: 兜底用 product_key

                # 按 group_name 聚合同一产品的参数
                groups: Dict[str, List[str]] = {}
                for spec in product.get("specifications", []):
                    g = spec.get("group_name", "其他")
                    line = f'{spec["attr_name"]}: {spec["attr_value"]}'
                    groups.setdefault(g, []).append(line)

                for group_name, attrs in groups.items():
                    text     = f"{product_name} - {group_name}\n" + "\n".join(attrs)
                    # fix: chunk_id 拼入 series_key 避免跨系列同名产品冲突
                    chunk_id = f"{series_key}_{product_id}_{group_name}"

                    chunks.append(text)
                    metadatas.append({
                        "product_name": product_name,
                        "product_id":   product_id,
                        "category":     category_name,
                        "series":       series_name,
                        "group":        group_name,
                        "source_type":  "3c_spec",
                    })
                    ids.append(chunk_id)

        self._batch_upsert(collection, chunks, metadatas, ids)
        logger.info(f"3C规格入库完成: {json_path}，共 {len(chunks)} 个 chunk")

    # ──────────────────────────────────────────────
    # 玩机手册入库：按 分段正文 切片
    # ──────────────────────────────────────────────
    def index_manual(self, json_path: str, collection_name: str = "manual"):
        """将玩机手册 JSON 按分段正文切片入库，支持单条记录或列表"""
        logger.info(f"开始索引玩机手册: {json_path}")
        collection = self.client.get_or_create_collection(collection_name)

        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        records = raw if isinstance(raw, list) else [raw]
        chunks, metadatas, ids = [], [], []

        for record in records:
            doc_id     = record.get("id") or record.get("ori_data_id", "")
            title      = record.get("tt", "")
            ctt        = record.get("ctt", {})
            fun_num    = record.get("funNum", "")
            source_url = record.get("url", "")

            product_models = [
                tag.get("型号", "") for tag in ctt.get("data_tag", [])
            ]
            system_versions = list({
                tag.get("系统版本", "") for tag in ctt.get("data_tag", [])
            })
            operation_steps = list({
                tag.get("step", "") for tag in ctt.get("step_tag", []) if tag.get("step")
            })
            related_questions = record.get("simProblems", [])
            keywords = [kw.strip() for kw in ctt.get("关键字", "").split()]

            segments = ctt.get("分段正文", [])
            if not segments:
                logger.warning(f"记录 {doc_id} 无分段正文，跳过")
                continue

            for i, segment in enumerate(segments):
                seg_title  = segment.get("title", title)
                body_clean = _ICON_PATTERN.sub("", segment.get("body", "")).strip()
                text       = f"{seg_title}\n{body_clean}"
                chunk_id   = f"{doc_id}_seg{i}"

                chunks.append(text)
                metadatas.append({
                    "title":            title,
                    "product_models":   json.dumps(product_models, ensure_ascii=False),
                    "system_versions":  json.dumps(system_versions, ensure_ascii=False),
                    "operation_steps":  json.dumps(operation_steps, ensure_ascii=False),
                    "related_questions":json.dumps(related_questions, ensure_ascii=False),
                    "keywords":         " ".join(keywords),
                    "fun_num":          fun_num,
                    "source_url":       source_url,
                    "source_type":      "manual",
                })
                ids.append(chunk_id)

        self._batch_upsert(collection, chunks, metadatas, ids)
        logger.info(f"玩机手册入库完成: {json_path}，共 {len(chunks)} 个 chunk")

    # ──────────────────────────────────────────────
    # 通用批量入库（分批避免内存压力）
    # ──────────────────────────────────────────────
    def _batch_upsert(
        self,
        collection,
        chunks: List[str],
        metadatas: List[Dict],
        ids: List[str],
    ):
        total = len(chunks)
        for start in range(0, total, self.upsert_batch_size):
            end         = start + self.upsert_batch_size
            batch_texts = chunks[start:end]
            embeddings  = self.embedder.embed(batch_texts)
            collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings,
                documents=batch_texts,
                metadatas=metadatas[start:end],
            )
            logger.info(f"已写入 {min(end, total)}/{total} 个 chunk")
