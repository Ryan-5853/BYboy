#!/usr/bin/env python
"""直接测试 LLM 工具调用：输入与原始输出

用法: python test_llm_tool_call.py

绕过 CrewAI，直接调用 PackyAPI/Anthropic，观察模型在 tool_use 时是否传入参数。
"""
import json
import os
from dotenv import load_dotenv

load_dotenv()

# 测试用网页（简单、稳定）
TEST_URL = "https://example.com"
TEST_URL_B64 = "aHR0cHM6Ly9leGFtcGxlLmNvbS8="  # base64 of https://example.com/


def get_tool_schema_link() -> dict:
    """firecrawl_web_scrape_tool 的 Anthropic 格式（link 参数）"""
    return {
        "name": "firecrawl_web_scrape_tool",
        "description": (
            "使用 Firecrawl 抓取单个网页并返回 Markdown 内容。"
            "【必填】link：传入网页地址的 Base64 编码。例：https://example.com 编码为 aHR0cHM6Ly9leGFtcGxlLmNvbS8=。"
            "调用格式 {\"link\": \"aHR0cHM6Ly9leGFtcGxlLmNvbS8=\"}。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "link": {
                    "type": "string",
                    "description": "网页地址的 Base64 编码",
                }
            },
            "required": ["link"],
        },
    }


def get_tool_schema_url() -> dict:
    """firecrawl_web_scrape_tool 的 Anthropic 格式（url 参数，对比用）"""
    return {
        "name": "firecrawl_web_scrape_tool",
        "description": (
            "使用 Firecrawl 抓取单个网页并返回 Markdown 内容。"
            "【必填】url：要抓取的网页完整链接，例如 https://example.com。"
            "调用格式 {\"url\": \"https://example.com\"}。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "要抓取的网页 URL",
                }
            },
            "required": ["url"],
        },
    }


def run_test_plain_text():
    """纯文本模式：不传 tools，让模型用文本输出「调用工具时会传入的参数」"""
    import anthropic

    from config import settings

    api_key = settings.packyapi_api_key or settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")
    base_url = settings.packyapi_base_url or None
    model = (settings.model or "claude-sonnet-4-5-20250929").replace("anthropic/", "")

    if not api_key:
        print("错误：未配置 ANTHROPIC_API_KEY 或 PACKYAPI_API_KEY")
        return 1

    user_content = (
        f"假设你要调用 firecrawl_web_scrape_tool 抓取网页 {TEST_URL}。\n"
        f"请用纯文本形式输出你调用该工具时会传入的参数，必须是合法的 JSON 格式。\n"
        f"例如：{{\"link\": \"aHR0cHM6Ly9leGFtcGxlLmNvbS8=\"}} 或 {{\"url\": \"https://example.com\"}}。\n"
        f"只输出 JSON，不要其他解释。"
    )

    messages = [{"role": "user", "content": user_content}]

    print("=" * 70)
    print("【纯文本模式】不传 tools，模型只输出文本")
    print("=" * 70)
    print("【输入】prompt:")
    print(user_content)
    print()
    print("【输入】tools: 无（不传）")
    print()

    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url.rstrip("/")

    client = anthropic.Anthropic(**kwargs)

    try:
        response = client.messages.create(
            model=model,
            max_tokens=256,
            messages=messages,
            # 不传 tools
        )

        print("=" * 70)
        print("【输出】模型原始响应 (纯文本):")
        print("=" * 70)
        print(f"stop_reason: {response.stop_reason}")
        print(f"content 块数: {len(response.content)}")
        print()

        for i, block in enumerate(response.content):
            print(f"--- content[{i}] type={block.type} ---")
            if block.type == "text":
                print(block.text)
            else:
                print(block)
        print()

        # 汇总：是否包含 link/url
        full_text = ""
        for b in response.content:
            if hasattr(b, "text"):
                full_text += b.text
        has_link = "link" in full_text or "url" in full_text
        has_example = TEST_URL in full_text or TEST_URL_B64 in full_text
        print("【汇总】纯文本中是否包含 link/url 参数:", has_link)
        print("【汇总】纯文本中是否包含测试地址或 Base64:", has_example)

        return 0

    except Exception as e:
        print(f"【错误】{e}")
        import traceback
        traceback.print_exc()
        return 1


def run_test(use_link: bool = True):
    """直接调用 Anthropic API，带工具，打印输入输出"""
    import anthropic

    from config import settings

    api_key = settings.packyapi_api_key or settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")
    base_url = settings.packyapi_base_url or None
    model = (settings.model or "claude-sonnet-4-5-20250929").replace("anthropic/", "")

    if not api_key:
        print("错误：未配置 ANTHROPIC_API_KEY 或 PACKYAPI_API_KEY")
        return 1

    tool = get_tool_schema_link() if use_link else get_tool_schema_url()
    param_name = "link" if use_link else "url"
    param_example = TEST_URL_B64 if use_link else TEST_URL

    # 构造 prompt：明确要求调用工具并传入参数
    user_content = (
        f"请调用 firecrawl_web_scrape_tool 抓取网页。\n"
        f"要抓取的网页是 {TEST_URL}。\n"
        f"请传入 {param_name} 参数，值为 {param_example}。\n"
        f"调用格式为 {{\"{param_name}\": \"{param_example}\"}}。"
    )

    messages = [{"role": "user", "content": user_content}]

    print("=" * 70)
    print("【输入】发送给模型的 prompt (user message):")
    print("=" * 70)
    print(user_content)
    print()

    print("【输入】工具定义 (tools):")
    print(json.dumps(tool, indent=2, ensure_ascii=False))
    print()

    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url.rstrip("/")

    client = anthropic.Anthropic(**kwargs)

    try:
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            messages=messages,
            tools=[tool],
            tool_choice={"type": "any"},
        )

        print("=" * 70)
        print("【输出】模型原始响应 (response):")
        print("=" * 70)
        print(f"stop_reason: {response.stop_reason}")
        print(f"content 块数: {len(response.content)}")
        print()

        for i, block in enumerate(response.content):
            print(f"--- content[{i}] type={block.type} ---")
            if block.type == "text":
                print(f"text: {block.text[:500]}...")
            elif block.type == "tool_use":
                print(f"  id: {block.id}")
                print(f"  name: {block.name}")
                print(f"  input: {block.input}")
                print(f"  input type: {type(block.input).__name__}")
                if isinstance(block.input, dict):
                    for k, v in block.input.items():
                        print(f"    {k}: {repr(v)[:100]}")
            print()

        # 汇总 tool_use 的 input
        tool_uses = [b for b in response.content if hasattr(b, "type") and b.type == "tool_use"]
        if tool_uses:
            print("=" * 70)
            print("【汇总】tool_use 的 input 是否为空:")
            print("=" * 70)
            for tu in tool_uses:
                inp = getattr(tu, "input", None)
                empty = inp is None or (isinstance(inp, dict) and len(inp) == 0)
                print(f"  {tu.name}: input={inp} | 是否为空={empty}")
        else:
            print("【汇总】模型未返回 tool_use，返回了文本")

        return 0

    except Exception as e:
        print(f"【错误】{e}")
        import traceback
        traceback.print_exc()
        return 1


def main():
    print("测试 LLM 直接工具调用（绕过 CrewAI）\n")
    print("测试网站:", TEST_URL)
    print("Base64 编码:", TEST_URL_B64)
    print()

    print(">>> 1. 纯文本模式（不传 tools） <<<")
    run_test_plain_text()

    print("\n" + "=" * 70)
    print(">>> 2. 工具调用模式 - link 参数 (Base64) <<<")
    run_test(use_link=True)

    print("\n" + "=" * 70)
    print(">>> 3. 工具调用模式 - url 参数（对比） <<<")
    run_test(use_link=False)


if __name__ == "__main__":
    exit(main())
