"""
4个评测维度的评测逻辑
Prompt 从 prompts/ 目录读取，修改 Prompt 无需改动本文件
"""
import os
from typing import Dict, Any, List
from evaluators.judge_client import JudgeClient
from utils.logger import get_logger

logger = get_logger(__name__)


class DimensionEvaluator:
    def __init__(self, judge_client: JudgeClient, prompts_dir: str = "./prompts"):
        self.judge = judge_client
        self._prompts = self._load_prompts(prompts_dir)

    def _load_prompts(self, prompts_dir: str) -> Dict[str, str]:
        """启动时一次性加载所有 Prompt 文件，文件缺失时给出明确提示"""
        files = {
            "relevance":    "relevance.txt",
            "correctness":  "correctness.txt",
            "completeness": "completeness.txt",
            "consistency":  "consistency.txt",
        }
        prompts = {}
        for key, filename in files.items():
            path = os.path.join(prompts_dir, filename)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Prompt 文件缺失: {path}\n"
                    f"请确认 config.yaml 中 prompts.directory 配置正确，"
                    f"且 {filename} 文件存在于该目录下。"
                )
            with open(path, "r", encoding="utf-8") as f:
                prompts[key] = f.read()
        logger.info(f"已加载 {len(prompts)} 个 Prompt 文件，来自: {prompts_dir}")
        return prompts

    # ──────────────────────────────────────────────
    # 相关性（严格）
    # ──────────────────────────────────────────────
    def eval_relevance(self, query: str, answer: str) -> Dict[str, Any]:
        prompt = self._prompts["relevance"].format(query=query, answer=answer)
        result = self.judge.judge(prompt)
        return {
            "pass":      bool(result.get("pass", False)),
            "reason":    result.get("reason", ""),
            "dimension": "relevance",
        }

    # ──────────────────────────────────────────────
    # 正确性（严格）
    # ──────────────────────────────────────────────
    def eval_correctness(
        self, query: str, answer: str, chunks: List[Dict]
    ) -> Dict[str, Any]:
        if not chunks:
            return {
                "pass":         False,
                "reason":       "知识库未命中，无法验证正确性",
                "undetermined": True,
                "dimension":    "correctness",
            }

        ref_text = "\n---\n".join(c["text"] for c in chunks)
        prompt   = self._prompts["correctness"].format(
            query=query, answer=answer, ref_text=ref_text
        )
        result = self.judge.judge(prompt)
        return {
            "pass":         bool(result.get("pass", False)),
            "reason":       result.get("reason", ""),
            "undetermined": bool(result.get("undetermined", False)),
            "dimension":    "correctness",
        }

    # ──────────────────────────────────────────────
    # 信息量（宽松）
    # ──────────────────────────────────────────────
    def eval_completeness(
        self, query: str, answer: str, chunks: List[Dict]
    ) -> Dict[str, Any]:
        if not chunks:
            return {
                "pass":         False,
                "reason":       "知识库未命中，无法验证信息量",
                "undetermined": True,
                "dimension":    "completeness",
            }

        ref_text = "\n---\n".join(c["text"] for c in chunks)
        steps    = []
        for c in chunks:
            steps.extend(c.get("metadata", {}).get("operation_steps", []))
        steps_hint = f"关键操作步骤参考：{steps}" if steps else ""

        prompt = self._prompts["completeness"].format(
            query=query, answer=answer, ref_text=ref_text, steps_hint=steps_hint
        )
        result = self.judge.judge(prompt)
        return {
            "pass":      bool(result.get("pass", False)),
            "reason":    result.get("reason", ""),
            "dimension": "completeness",
        }

    # ──────────────────────────────────────────────
    # 一致性（宽松）
    # ──────────────────────────────────────────────
    def eval_consistency(self, answer: str) -> Dict[str, Any]:
        prompt = self._prompts["consistency"].format(answer=answer)
        result = self.judge.judge(prompt)
        return {
            "pass":      bool(result.get("pass", False)),
            "reason":    result.get("reason", ""),
            "dimension": "consistency",
        }
