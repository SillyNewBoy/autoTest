"""
内部 Judge API 客户端封装
统一处理请求、重试、响应解析
"""
import json
import time
import requests
from typing import Dict, Any
from utils.logger import get_logger

logger = get_logger(__name__)


class JudgeClient:
    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str,
        timeout: int = 30,
        max_retries: int = 3,
    ):
        self.base_url   = base_url.rstrip("/")
        self.model_name = model_name
        self.headers    = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        }
        self.timeout     = timeout
        self.max_retries = max_retries

    def judge(self, prompt: str) -> Dict[str, Any]:
        """
        调用 Judge API，返回解析后的 JSON dict
        自动重试（指数退避），记录每次失败原因
        """
        last_error = None

        for attempt in range(self.max_retries):
            try:
                result = self._call(prompt)
                return result
            except Exception as e:
                last_error = e
                wait = 2 ** attempt
                logger.warning(
                    f"Judge API 第 {attempt + 1}/{self.max_retries} 次调用失败: {e}"
                    + (f"，{wait}s 后重试" if attempt < self.max_retries - 1 else "")
                )
                if attempt < self.max_retries - 1:
                    time.sleep(wait)

        raise RuntimeError(
            f"Judge API 调用失败（已重试 {self.max_retries} 次），最后错误: {last_error}"
        )

    def _call(self, prompt: str) -> Dict[str, Any]:
        """单次 HTTP 调用，优先使用 json_object 格式，失败则降级为纯文本解析"""
        payload = {
            "model":       self.model_name,
            "messages":    [{"role": "user", "content": prompt}],
            "temperature": 0,
        }

        # 先尝试 response_format（部分 vLLM 版本支持）
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json={**payload, "response_format": {"type": "json_object"}},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return json.loads(content)
        except (requests.HTTPError, json.JSONDecodeError):
            pass  # 降级到不带 response_format 的调用

        # 降级：不带 response_format，从响应文本中提取 JSON
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return self._extract_json(content)

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """从模型回复中提取 JSON，兼容被 markdown 代码块包裹的情况"""
        text = text.strip()
        # 去掉 ```json ... ``` 包裹
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        # 提取第一个 { } 块
        start = text.find("{")
        end   = text.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])
        raise ValueError(f"响应中未找到有效 JSON: {text[:200]}")
