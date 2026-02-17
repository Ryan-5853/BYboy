#!/usr/bin/env python
"""测试纯文本工具解析与手动执行"""
from dotenv import load_dotenv

load_dotenv()

from tools import parse_tool_call_from_text, parse_and_execute_tool
from tools import firecrawl_scrape_tool


def test_parse():
    t = '{"tool": "firecrawl_web_scrape_tool", "input": {"url": "https://example.com"}}'
    p = parse_tool_call_from_text(t)
    print("parse:", p)
    assert p and p["tool"] == "firecrawl_web_scrape_tool"
    assert p["input"]["url"] == "https://example.com"
    print("parse OK")


def test_execute():
    tools = [t for t in [firecrawl_scrape_tool] if t is not None]
    if not tools:
        print("firecrawl not configured, skip execute")
        return
    t = '{"tool": "firecrawl_web_scrape_tool", "input": {"url": "https://example.com"}}'
    r, parsed = parse_and_execute_tool(t, tools)
    print("execute result (first 300 chars):", (r[:300] + "...") if len(r) > 300 else r)
    print("parsed:", parsed)
    print("execute OK")


if __name__ == "__main__":
    test_parse()
    test_execute()
    print("\nAll OK")
