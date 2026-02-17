"""工具导出 - E2B、Firecrawl、网页加载（Browserbase > Playwright > Requests）"""
from config import settings

from tools.e2b_tool import e2b_code_executor_tool
from tools.requests_scrape_tool import requests_scrape_tool

# Firecrawl：使用自定义包装，兼容 Agent 调用（处理 LLM 未传 url 的情况）
firecrawl_scrape_tool = None
firecrawl_crawl_tool = None
if settings.firecrawl_api_key:
    from tools.firecrawl_tool import (
        FirecrawlScrapeWrapperTool,
        FirecrawlCrawlWrapperTool,
    )
    firecrawl_scrape_tool = FirecrawlScrapeWrapperTool(api_key=settings.firecrawl_api_key)
    firecrawl_crawl_tool = FirecrawlCrawlWrapperTool(api_key=settings.firecrawl_api_key)


def _get_web_load_tool():
    """web_load_tool：优先级 Browserbase > Playwright > Requests"""
    if settings.browserbase_api_key and settings.browserbase_project_id:
        try:
            from crewai_tools.tools.browserbase_load_tool.browserbase_load_tool import (
                BrowserbaseLoadTool,
            )
            return BrowserbaseLoadTool(
                api_key=settings.browserbase_api_key,
                project_id=settings.browserbase_project_id,
            )
        except Exception:
            pass
    try:
        from tools.playwright_tool import playwright_local_load_tool
        return playwright_local_load_tool
    except Exception:
        pass
    return requests_scrape_tool


web_load_tool = _get_web_load_tool()

from tools.text_tool_parser import (
    execute_parsed_tool_call,
    parse_and_execute_tool,
    parse_tool_call_from_text,
)

__all__ = [
    "e2b_code_executor_tool",
    "firecrawl_scrape_tool",
    "firecrawl_crawl_tool",
    "web_load_tool",
    "requests_scrape_tool",
    "parse_tool_call_from_text",
    "parse_and_execute_tool",
    "execute_parsed_tool_call",
]
