"""
Web 搜索兜底模块
当本地向量库未命中时，使用 Web 搜索补充参考资料
支持 tavily（推荐）和 duckduckgo（免费备选）两种后端
"""
from typing import List, Dict, Any
from utils.logger import get_logger

logger = get_logger(__name__)


class WebSearcher:
    """
    Web 搜索封装，返回与 Retriever.retrieve() 相同的 chunk 格式，
    便于直接传入 DimensionEvaluator
    """

    def __init__(
        self,
        backend: str = "tavily",
        api_key: str = "",
        max_results: int = 3,
    ):
        """
        Args:
            backend:    "tavily" 或 "duckduckgo"
            api_key:    tavily 后端必填；duckduckgo 不需要
            max_results: 每次搜索返回的最大结果数
        """
        self.backend     = backend
        self.max_results = max_results
        self._client     = self._init_client(backend, api_key)

    def _init_client(self, backend: str, api_key: str):
        if backend == "tavily":
            try:
                from tavily import TavilyClient
            except ImportError:
                raise ImportError(
                    "缺少 tavily 依赖，请运行: pip install tavily-python"
                )
            if not api_key:
                raise ValueError(
                    "使用 tavily 后端时必须提供 api_key，"
                    "请在 config.yaml 的 web_search.api_key 中填写，"
                    "或设置环境变量 TAVILY_API_KEY"
                )
            return TavilyClient(api_key=api_key)

        elif backend == "duckduckgo":
            try:
                from duckduckgo_search import DDGS
                return DDGS()
            except ImportError:
                raise ImportError(
                    "缺少 duckduckgo-search 依赖，请运行: pip install duckduckgo-search"
                )

        else:
            raise ValueError(f"不支持的 web_search backend: '{backend}'，可选: tavily / duckduckgo")

    def search(self, claims: List[str]) -> List[Dict[str, Any]]:
        """
        对 claims 列表逐条搜索，合并去重后返回 chunk 列表

        Args:
            claims: 原子声明列表（作为搜索查询）

        Returns:
            chunk 列表，格式与 Retriever 返回的一致：
            [{"text": str, "metadata": dict, "score": float}, ...]
        """
        seen_urls: set = set()
        chunks: List[Dict[str, Any]] = []

        for claim in claims:
            try:
                results = self._search_one(claim)
                for r in results:
                    url = r.get("metadata", {}).get("url", "")
                    if url and url in seen_urls:
                        continue
                    seen_urls.add(url)
                    chunks.append(r)
            except Exception as e:
                logger.warning(f"Web 搜索失败（query='{claim[:40]}'）: {e}")

        logger.info(f"Web 搜索完成，共获取 {len(chunks)} 个结果（{len(claims)} 条声明）")
        return chunks

    def _search_one(self, query: str) -> List[Dict[str, Any]]:
        """单条查询，返回标准化 chunk 列表"""
        if self.backend == "tavily":
            return self._search_tavily(query)
        else:
            return self._search_duckduckgo(query)

    def _search_tavily(self, query: str) -> List[Dict[str, Any]]:
        resp = self._client.search(
            query=query,
            max_results=self.max_results,
            search_depth="basic",   # "advanced" 效果更好但消耗更多配额
        )
        chunks = []
        for r in resp.get("results", []):
            text = r.get("content", "") or r.get("snippet", "")
            if not text:
                continue
            chunks.append({
                "text":     text,
                "score":    round(r.get("score", 0.5), 4),
                "metadata": {
                    "source_type": "web_search",
                    "url":         r.get("url", ""),
                    "title":       r.get("title", ""),
                    "backend":     "tavily",
                },
            })
        return chunks

    def _search_duckduckgo(self, query: str) -> List[Dict[str, Any]]:
        results = list(self._client.text(query, max_results=self.max_results))
        chunks = []
        for r in results:
            text = r.get("body", "")
            if not text:
                continue
            chunks.append({
                "text":     text,
                "score":    0.5,   # DuckDuckGo 不返回相关性分数，给固定值
                "metadata": {
                    "source_type": "web_search",
                    "url":         r.get("href", ""),
                    "title":       r.get("title", ""),
                    "backend":     "duckduckgo",
                },
            })
        return chunks
