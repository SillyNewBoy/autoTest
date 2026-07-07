"""
原子声明提取模块
将模型回复拆分为可独立验证的原子事实声明，供逐条向量检索使用
"""
import os
from typing import List
from evaluators.judge_client import JudgeClient
from utils.logger import get_logger

logger = get_logger(__name__)


class ClaimExtractor:
    def __init__(self, judge_client: JudgeClient, prompts_dir: str = "./prompts"):
        self.judge = judge_client
        prompt_path = os.path.join(prompts_dir, "claim_extraction.txt")
        if not os.path.exists(prompt_path):
            raise FileNotFoundError(
                f"Prompt 文件缺失: {prompt_path}\n"
                f"请确认 prompts/ 目录下存在 claim_extraction.txt"
            )
        with open(prompt_path, "r", encoding="utf-8") as f:
            self._prompt_tpl = f.read()

    def extract(self, answer: str, max_claims: int = 8) -> List[str]:
        """
        从模型回复中提取原子事实声明列表

        Args:
            answer:     模型回复原文
            max_claims: 最多提取的声明条数

        Returns:
            声明字符串列表，提取失败时返回空列表
        """
        if not answer or not answer.strip():
            return []

        prompt = self._prompt_tpl.format(answer=answer, max_claims=max_claims)
        try:
            result = self.judge.judge(prompt)
            claims = result.get("claims", [])
            if not isinstance(claims, list):
                logger.warning(f"claim_extraction 返回格式异常，期望 list，实际: {type(claims)}")
                return []
            # 过滤空字符串，截断到 max_claims
            claims = [c.strip() for c in claims if isinstance(c, str) and c.strip()]
            claims = claims[:max_claims]
            logger.debug(f"提取到 {len(claims)} 条原子声明")
            return claims
        except Exception as e:
            logger.error(f"原子声明提取失败，降级为空列表: {e}", exc_info=True)
            return []
