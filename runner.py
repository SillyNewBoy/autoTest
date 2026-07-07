"""
主评测执行器
读取批跑结果表格，对每条数据执行 4 个维度评测，结果写回 CSV
支持增量保存：每条评测完立即追加写入，中途崩溃不丢失已完成结果
"""
import os
import csv
import yaml
import json
import concurrent.futures
import pandas as pd
from typing import List, Dict, Any, Tuple

from rag.embedder import Embedder
from rag.retriever import Retriever
from evaluators.judge_client import JudgeClient
from evaluators.dimensions import DimensionEvaluator
from evaluators.claim_extractor import ClaimExtractor
from utils.web_searcher import WebSearcher
from utils.logger import get_logger

logger = get_logger(__name__)


def load_config(config_path: str = "config.yaml") -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def retrieve_by_claims(
    claims: List[str],
    retriever: Retriever,
    category: str,
    top_k_per_claim: int,
    dedupe_max_chunks: int,
) -> Tuple[List[Dict], bool]:
    """
    对每条原子声明分别检索，合并去重后返回

    Args:
        claims:           原子声明列表
        retriever:        Retriever 实例
        category:         数据类别（"3c_spec" 或 "manual"）
        top_k_per_claim:  每条声明检索的 chunk 数
        dedupe_max_chunks: 去重合并后保留的最大 chunk 总数

    Returns:
        (merged_chunks, any_hit) — 去重后按相似度降序排列的 chunk 列表，以及是否有任意命中
    """
    seen_texts: set = set()
    merged: List[Dict] = []
    any_hit = False

    for claim in claims:
        result = retriever.retrieve(claim, category, top_k=top_k_per_claim)
        if result["hit"]:
            any_hit = True
        for chunk in result["chunks"]:
            if chunk["text"] not in seen_texts:
                seen_texts.add(chunk["text"])
                merged.append(chunk)

    # 按相似度降序，保留 top dedupe_max_chunks
    merged.sort(key=lambda c: c["score"], reverse=True)
    return merged[:dedupe_max_chunks], any_hit


def eval_single_row(
    row: Dict[str, Any],
    retriever: Retriever,
    evaluator: DimensionEvaluator,
    claim_extractor: ClaimExtractor,
    top_k_per_claim: int,
    dedupe_max_chunks: int,
    max_claims: int,
    max_workers: int = 4,
    web_searcher: "WebSearcher | None" = None,
) -> Dict[str, Any]:
    """对单条测试数据执行完整 4 维评测（基于 answer 原子声明检索，支持 Web 兜底）"""
    query    = str(row.get("question", ""))
    answer   = str(row.get("model_answer", ""))
    category = str(row.get("category", "manual"))

    # 第一步：从 answer 提取原子声明
    claims = claim_extractor.extract(answer, max_claims=max_claims)
    logger.debug(f"原子声明列表: {claims}")

    # 第二步：对每条声明分别检索，合并去重
    if claims:
        chunks, any_hit = retrieve_by_claims(
            claims, retriever, category, top_k_per_claim, dedupe_max_chunks
        )
    else:
        chunks, any_hit = [], False

    # 第三步：本地未命中时，用 Web 搜索兜底
    chunk_source = "local"
    if not any_hit and web_searcher is not None:
        logger.info("本地向量库未命中，启用 Web 搜索兜底")
        web_chunks = web_searcher.search(claims if claims else [query])
        if web_chunks:
            chunks = web_chunks
            any_hit = True
            chunk_source = "web"

    # 4 个维度并行执行
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            "relevance":    executor.submit(evaluator.eval_relevance, query, answer),
            "correctness":  executor.submit(evaluator.eval_correctness, query, answer, chunks),
            "completeness": executor.submit(evaluator.eval_completeness, query, answer, chunks),
            "consistency":  executor.submit(evaluator.eval_consistency, answer),
        }
        results = {name: f.result() for name, f in futures.items()}

    failed       = [name for name, r in results.items() if not r["pass"]]
    overall_pass = len(failed) == 0

    return {
        **row,
        "extracted_claims":          json.dumps(claims, ensure_ascii=False),
        "retrieved_chunks":          json.dumps([c["text"][:200] for c in chunks], ensure_ascii=False),
        "no_hit":                    not any_hit,
        "chunk_source":              chunk_source,   # "local" / "web" / "none"
        "relevance_pass":            results["relevance"]["pass"],
        "relevance_reason":          results["relevance"]["reason"],
        "correctness_pass":          results["correctness"]["pass"],
        "correctness_reason":        results["correctness"]["reason"],
        "correctness_undetermined":  results["correctness"].get("undetermined", False),
        "completeness_pass":         results["completeness"]["pass"],
        "completeness_reason":       results["completeness"]["reason"],
        "consistency_pass":          results["consistency"]["pass"],
        "consistency_reason":        results["consistency"]["reason"],
        "overall_pass":              overall_pass,
        "failed_dimensions":         ",".join(failed),
    }


def run_evaluation(
    input_csv: str,
    output_csv: str,
    config_path: str = "config.yaml",
):
    cfg = load_config(config_path)

    # 初始化组件
    embedder  = Embedder(cfg["embedding"]["model_name"])
    retriever = Retriever(
        cfg["vector_db"]["persist_directory"],
        embedder,
        similarity_threshold=cfg["retrieval"]["similarity_threshold"],
    )
    api_key  = os.environ.get("JUDGE_API_KEY", cfg["judge_api"].get("api_key", ""))
    client   = JudgeClient(
        base_url    = cfg["judge_api"]["base_url"],
        model_name  = cfg["judge_api"]["model_name"],
        api_key     = api_key,
        timeout     = cfg["judge_api"].get("timeout", 30),
        max_retries = cfg["judge_api"].get("max_retries", 3),
    )
    evaluator       = DimensionEvaluator(client, prompts_dir=cfg["prompts"]["directory"])
    claim_extractor = ClaimExtractor(client, prompts_dir=cfg["prompts"]["directory"])

    # 初始化 Web 搜索（可选，仅在 enabled=true 时生效）
    web_cfg     = cfg.get("web_search", {})
    web_searcher: "WebSearcher | None" = None
    if web_cfg.get("enabled", False):
        ws_api_key = os.environ.get("TAVILY_API_KEY", web_cfg.get("api_key", ""))
        web_searcher = WebSearcher(
            backend     = web_cfg.get("backend", "tavily"),
            api_key     = ws_api_key,
            max_results = web_cfg.get("max_results_per_claim", 2),
        )
        logger.info(f"Web 搜索兜底已启用，后端: {web_cfg.get('backend', 'tavily')}")

    claim_cfg        = cfg.get("claim_extraction", {})
    max_claims       = claim_cfg.get("max_claims", 8)
    top_k_per_claim  = claim_cfg.get("top_k_per_claim", 2)
    dedupe_max_chunks= claim_cfg.get("dedupe_max_chunks", 10)
    max_workers      = cfg["evaluation"]["max_workers"]

    df    = pd.read_csv(input_csv, encoding="utf-8-sig")
    total = len(df)
    logger.info(f"共 {total} 条数据待评测，结果实时写入: {output_csv}")

    # 增量写入：首行写 header，后续 append，中途崩溃不丢数据
    writer     = None
    output_fh  = open(output_csv, "w", newline="", encoding="utf-8-sig")

    try:
        for row_num, (_, row) in enumerate(df.iterrows(), start=1):  # fix: enumerate 保证序号准确
            logger.info(f"[{row_num}/{total}] 评测中: {str(row.get('question', ''))[:50]}")
            try:
                result = eval_single_row(
                    row.to_dict(), retriever, evaluator, claim_extractor,
                    top_k_per_claim, dedupe_max_chunks, max_claims, max_workers,
                    web_searcher=web_searcher,
                )
            except Exception as e:
                logger.error(f"第 {row_num} 条评测失败: {e}", exc_info=True)
                result = {
                    **row.to_dict(),
                    "overall_pass":      False,
                    "failed_dimensions": "error",
                    "error_msg":         str(e),
                }

            # 首条数据时初始化 CSV writer（此时才知道完整字段列表）
            if writer is None:
                fieldnames = list(result.keys())
                writer = csv.DictWriter(output_fh, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()

            writer.writerow(result)
            output_fh.flush()  # 每条立即刷盘，防止崩溃丢数据
    finally:
        output_fh.close()

    logger.info(f"评测完成，共 {total} 条，结果已保存至: {output_csv}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="自动化评测执行器")
    parser.add_argument("--input",  required=True, help="批跑结果 CSV 路径")
    parser.add_argument("--output", required=True, help="评测结果输出 CSV 路径")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    args = parser.parse_args()

    run_evaluation(args.input, args.output, args.config)
