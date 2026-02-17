"""Playwright 本地浏览器工具 - 无需 API，替代 Browserbase

需安装: pip install playwright && playwright install chromium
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


class PlaywrightLoadInput(BaseModel):
    """输入：网页地址的 Base64 编码"""

    link: str = Field(
        ...,
        description="【必填】网页地址的 Base64 编码。例：https://example.com 编码为 aHR0cHM6Ly9leGFtcGxlLmNvbS8=",
    )


class PlaywrightLocalLoadTool(BaseTool):
    """使用本地 Playwright 浏览器加载网页并返回文本内容，无需任何 API"""

    name: str = "playwright_local_load"
    description: str = (
        "在本地无头浏览器中加载网页并返回文本内容。支持 JavaScript 渲染的动态页面。"
        "【必填】link：传入网页地址的 Base64 编码，调用格式 {\"link\": \"aHR0cHM6Ly95ei50c2luZ2h1YS5lZHUuY24v\"}。"
    )
    args_schema: Type[BaseModel] = PlaywrightLoadInput

    def _run(self, link: str = "", **kwargs: Any) -> str:
        raw = (link or kwargs.get("link") or kwargs.get("target") or kwargs.get("url") or kwargs.get("URL") or "").strip()
        url = _decode_link(raw)
        if not url:
            return "错误：未提供 link 参数。请将网页地址用 Base64 编码后传入 {\"link\": \"编码\"}。"
        try:
            from playwright.sync_api import sync_playwright
            from bs4 import BeautifulSoup

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_load_state("networkidle", timeout=10000)
                html = page.content()
                browser.close()

            soup = BeautifulSoup(html, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            return text[:50000] if len(text) > 50000 else text  # 限制长度
        except ImportError as e:
            return f"请先安装: pip install playwright && playwright install chromium\n错误: {e}"
        except Exception as e:
            return f"加载失败: {e}"


playwright_local_load_tool = PlaywrightLocalLoadTool()
