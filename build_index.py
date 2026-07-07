"""
知识库构建脚本
支持单个或多个 JSON 文件批量索引

用法：
  # 使用 config.yaml 中配置的路径（推荐）
  python build_index.py

  # 手动指定单个文件
  python build_index.py --spec data/手机参数.json --manual data/手机手册.json

  # 手动指定多个文件（空格分隔）
  python build_index.py --spec data/手机参数.json data/汽车参数.json
  python build_index.py --manual data/手机手册.json data/平板手册.json
"""
import os
import argparse
import yaml
from typing import List, Union

from rag.embedder import Embedder
from rag.indexer import Indexer


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_paths(value: Union[str, List[str], None]) -> List[str]:
    """统一处理单个字符串或列表，返回路径列表"""
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def main():
    parser = argparse.ArgumentParser(description="构建 RAG 知识库索引")
    parser.add_argument("--spec",   nargs="+", help="3C 规格参数 JSON 文件路径，支持多个（空格分隔）")
    parser.add_argument("--manual", nargs="+", help="玩机手册 JSON 文件路径，支持多个（空格分隔）")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # 命令行参数优先，未指定则从 config.yaml 读取
    spec_paths   = args.spec   or normalize_paths(cfg.get("data", {}).get("spec_json"))
    manual_paths = args.manual or normalize_paths(cfg.get("data", {}).get("manual_json"))

    embedder = Embedder(cfg["embedding"]["model_name"])
    indexer  = Indexer(
        cfg["vector_db"]["persist_directory"],
        embedder,
        upsert_batch_size=cfg["indexer"]["upsert_batch_size"],
    )

    # 索引所有 3C 规格参数文件
    if spec_paths:
        for path in spec_paths:
            if not os.path.exists(path):
                print(f"[build_index] 文件不存在，跳过：{path}")
                continue
            print(f"[build_index] 正在索引 3C 规格参数：{path}")
            indexer.index_3c_specs(path, collection_name=cfg["vector_db"]["collection_3c"])
    else:
        print("[build_index] 未配置 3C 规格参数文件，跳过")

    # 索引所有玩机手册文件
    if manual_paths:
        for path in manual_paths:
            if not os.path.exists(path):
                print(f"[build_index] 文件不存在，跳过：{path}")
                continue
            print(f"[build_index] 正在索引玩机手册：{path}")
            indexer.index_manual(path, collection_name=cfg["vector_db"]["collection_manual"])
    else:
        print("[build_index] 未配置玩机手册文件，跳过")

    print("[build_index] 知识库构建完成")


if __name__ == "__main__":
    main()
