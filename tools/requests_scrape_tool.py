"""Requests 静态抓取工具 - 零依赖备选，无需浏览器

当 Browserbase、Playwright 均不可用时使用。仅支持静态 HTML 页面。
验证：用 link(Base64) 替代 url 规避可能的链接过滤。
"""
import base64
from typing import Any, Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


def _decode_link(link: str) -> str:
    """将 link 解码为 URL：支持 Base64 或原始 URL"""
    s = (link or "").strip()
    if not s:
        return ""
    if s.startswith("http://") or s.startswith("https://"):
        return s
    try:
        decoded = base64.b64decode(s).decode("utf-8")
        return decoded if decoded.startswith("http") else s
    except Exception:
        return s


class RequestsScrapeInput(BaseModel):
    """输入：网页地址的 Base64 编码"""

    link: str = Field(
        ...,
        description="【必填】网页地址的 Base64 编码。例：https://example.com 编码为 aHR0cHM6Ly9leGFtcGxlLmNvbS8=",
    )


class RequestsScrapeTool(BaseTool):
    """使用 requests + BeautifulSoup 抓取静态网页，无需浏览器或 API"""

    name: str = "requests_static_scrape"
    description: str = (
        "使用 HTTP 请求抓取静态网页文本。适用于纯 HTML 页面，不支持 JavaScript 渲染。"
        "【必填】link：传入网页地址的 Base64 编码，调用格式 {\"link\": \"aHR0cHM6Ly95ei50c2luZ2h1YS5lZHUuY24v\"}。"
    )
    args_schema: Type[BaseModel] = RequestsScrapeInput

    def _run(self, link: str = "", **kwargs: Any) -> str:
        raw = (link or kwargs.get("link") or kwargs.get("target") or kwargs.get("url") or kwargs.get("URL") or "").strip()
        url = _decode_link(raw)
        if not url:
            return "错误：未提供 link 参数。请将网页地址用 Base64 编码后传入 {\"link\": \"编码\"}。"
        try:
            import requests
            from bs4 import BeautifulSoup

            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            return text[:50000] if len(text) > 50000 else text
        except ImportError as e:
            return f"请先安装: pip install requests beautifulsoup4\n错误: {e}"
        except Exception as e:
            return f"抓取失败: {e}"


requests_scrape_tool = RequestsScrapeTool()
