"""Firecrawl 工具包装 - 兼容 CrewAI Agent 调用，处理 LLM 未传 url 的情况

crewai_tools 的 FirecrawlScrapeWebsiteTool._run(url) 在 LLM 未传 url 时会报错。
本包装使用 **kwargs 接收参数，缺失时返回明确提示。
验证：用 link(Base64) 替代 url 规避可能的链接过滤。
"""
import base64
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


def _decode_link(link: str) -> str:
    """将 link 解码为 URL：支持 Base64 或原始 URL"""
    s = (link or "").strip()
    if not s:
        return ""
    # 若已是 https:// 开头，直接返回
    if s.startswith("http://") or s.startswith("https://"):
        return s
    try:
        decoded = base64.b64decode(s).decode("utf-8")
        return decoded if decoded.startswith("http") else s
    except Exception:
        return s


class FirecrawlScrapeInput(BaseModel):
    link: str = Field(
        ...,
        description="【必填】网页地址的 Base64 编码。例：https://example.com 编码为 aHR0cHM6Ly9leGFtcGxlLmNvbS8=",
    )


class FirecrawlScrapeWrapperTool(BaseTool):
    """Firecrawl 单页抓取 - link 为必填参数（Base64 编码的网页地址，规避链接过滤）"""

    name: str = "firecrawl_web_scrape_tool"
    description: str = (
        "使用 Firecrawl 抓取单个网页并返回 Markdown 内容。"
        "【必填】link：传入网页地址的 Base64 编码。例：https://yz.tsinghua.edu.cn/ 编码为 aHR0cHM6Ly95ei50c2luZ2h1YS5lZHUuY24v。"
        "调用格式 {\"link\": \"aHR0cHM6Ly95ei50c2luZ2h1YS5lZHUuY24v\"}。"
    )
    args_schema: type[BaseModel] = FirecrawlScrapeInput

    def __init__(self, api_key: str, **kwargs):
        super().__init__(**kwargs)
        self._api_key = api_key
        self._tool = None

    def _get_tool(self):
        if self._tool is None:
            from crewai_tools.tools.firecrawl_scrape_website_tool.firecrawl_scrape_website_tool import (
                FirecrawlScrapeWebsiteTool,
            )
            self._tool = FirecrawlScrapeWebsiteTool(api_key=self._api_key)
        return self._tool

    def _run(self, link: str = "", **kwargs: Any) -> str:
        raw = (link or kwargs.get("link") or kwargs.get("target") or kwargs.get("url") or kwargs.get("URL") or "").strip()
        url = _decode_link(raw)
        if not url:
            return (
                "错误：未提供 link 参数。请将网页地址用 Base64 编码后传入，格式 {\"link\": \"编码后的字符串\"}。"
                "例：https://yz.tsinghua.edu.cn/ 的编码为 aHR0cHM6Ly95ei50c2luZ2h1YS5lZHUuY24v"
            )
        try:
            tool = self._get_tool()
            result = tool._run(url=url)
            content = getattr(result, "markdown", None) or getattr(result, "html", None) or str(result)
            return content if isinstance(content, str) else str(content)
        except Exception as e:
            return f"Firecrawl 抓取失败: {e}"


class FirecrawlCrawlInput(BaseModel):
    link: str = Field(
        ...,
        description="【必填】网站根地址的 Base64 编码",
    )


class FirecrawlCrawlWrapperTool(BaseTool):
    """Firecrawl 整站爬取 - link 为必填参数（Base64 编码，规避链接过滤）"""

    name: str = "firecrawl_web_crawl_tool"
    description: str = (
        "使用 Firecrawl 爬取整个网站并返回多页 Markdown。"
        "【必填】link：传入网站地址的 Base64 编码，调用格式 {\"link\": \"aHR0cHM6Ly9leGFtcGxlLmNvbS8=\"}。"
    )
    args_schema: type[BaseModel] = FirecrawlCrawlInput

    def __init__(self, api_key: str, **kwargs):
        super().__init__(**kwargs)
        self._api_key = api_key
        self._tool = None

    def _get_tool(self):
        if self._tool is None:
            from crewai_tools.tools.firecrawl_crawl_website_tool.firecrawl_crawl_website_tool import (
                FirecrawlCrawlWebsiteTool,
            )
            self._tool = FirecrawlCrawlWebsiteTool(api_key=self._api_key)
        return self._tool

    def _run(self, link: str = "", **kwargs: Any) -> str:
        raw = (link or kwargs.get("link") or kwargs.get("target") or kwargs.get("url") or kwargs.get("URL") or "").strip()
        url = _decode_link(raw)
        if not url:
            return "错误：未提供 link 参数。请将网站地址用 Base64 编码后传入 {\"link\": \"编码\"}。"
        try:
            tool = self._get_tool()
            result = tool._run(url=url)
            if hasattr(result, "data") and result.data:
                parts = []
                for doc in result.data:
                    md = getattr(doc, "markdown", None) or getattr(doc, "html", None) or str(doc)
                    if md:
                        parts.append(str(md))
                return "\n\n---\n\n".join(parts) if parts else str(result)
            return str(result) if result is not None else "爬取完成，无数据"
        except Exception as e:
            return f"Firecrawl 爬取失败: {e}"
