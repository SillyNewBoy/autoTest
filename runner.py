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
from typing import Dict, Any

from rag.embedder import Embedder
from rag.retriever import Retriever
from evaluators.judge_client import JudgeClient
from evaluators.dimensions import DimensionEvaluator
from utils.logger import get_logger

logger = get_logger(__name__)


def load_config(config_path: str = "config.yaml") -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def eval_single_row(
    row: Dict[str, Any],
    retriever: Retriever,
    evaluator: DimensionEvaluator,
    top_k: int,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """对单条测试数据执行完整 4 维评测"""
    query    = str(row.get("question", ""))
    answer   = str(row.get("model_answer", ""))
    category = str(row.get("category", "manual"))

    # RAG 检索（正确性和信息量需要）
    retrieval = retriever.retrieve(query, category, top_k=top_k)
    chunks    = retrieval["chunks"] if retrieval["hit"] else []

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
        "retrieved_chunks":          json.dumps([c["text"][:200] for c in chunks], ensure_ascii=False),
        "no_hit":                    not retrieval["hit"],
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
    evaluator   = DimensionEvaluator(client, prompts_dir=cfg["prompts"]["directory"])
    top_k       = cfg["retrieval"]["top_k"]
    max_workers = cfg["evaluation"]["max_workers"]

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
                result = eval_single_row(row.to_dict(), retriever, evaluator, top_k, max_workers)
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
