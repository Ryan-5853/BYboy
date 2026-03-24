"""纯文本工具调用解析与执行

因 PackyAPI 的 tool_use 链路 input 始终为空，改用纯文本输出：
模型输出 JSON 格式 {\"tool\": \"工具名\", \"input\": {...}}，由后端解析并调用。
"""
import json
import re
from typing import Any

from crewai.utilities.string_utils import sanitize_tool_name


def parse_tool_call_from_text(text: str) -> dict[str, Any] | None:
    """从模型纯文本输出中解析工具调用。

    支持格式：
    - {"tool": "firecrawl_web_scrape_tool", "input": {"url": "https://example.com"}}
    - {"tool": "firecrawl_web_scrape_tool", "input": {"link": "aHR0cHM6Ly9..."}}
    - 或包含在 markdown 代码块中的 JSON

    Returns:
        解析成功返回 {"tool": str, "input": dict}，否则 None
    """
    if not text or not isinstance(text, str):
        return None
    text = text.strip()
    if not text:
        return None

    # 尝试提取 JSON 块（可能在 ```json ... ``` 中）
    json_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if json_match:
        text = json_match.group(1).strip()

    # 尝试匹配 {...} 结构的 JSON
    brace_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text)
    if brace_match:
        try:
            obj = json.loads(brace_match.group(0))
            if isinstance(obj, dict) and "tool" in obj:
                tool = obj.get("tool")
                inp = obj.get("input")
                if tool and isinstance(tool, str):
                    return {
                        "tool": sanitize_tool_name(tool),
                        "input": inp if isinstance(inp, dict) else (json.loads(inp) if isinstance(inp, str) else {}),
                    }
        except (json.JSONDecodeError, TypeError):
            pass

    # 直接尝试解析整段
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "tool" in obj:
            tool = obj.get("tool")
            inp = obj.get("input")
            if tool and isinstance(tool, str):
                return {
                    "tool": sanitize_tool_name(tool),
                    "input": inp if isinstance(inp, dict) else (json.loads(inp) if isinstance(inp, str) else {}),
                }
    except (json.JSONDecodeError, TypeError):
        pass

    return None


def parse_and_execute_tool(
    text: str,
    tools: list[Any],
) -> tuple[str, dict[str, Any] | None]:
    """手动解析指令并执行工具调用（供后端 API 等调用）。

    Args:
        text: 模型输出的纯文本，可能包含 JSON 格式的工具调用
        tools: CrewAI BaseTool 列表

    Returns:
        (result_str, parsed) - 执行结果字符串，以及解析出的工具调用 dict（若解析失败则为 None）
    """
    from crewai.utilities.agent_utils import convert_tools_to_openai_schema

    parsed = parse_tool_call_from_text(text)
    if not parsed:
        return f"无法解析工具调用，请输出 JSON 格式：{{\"tool\": \"工具名\", \"input\": {{...}}}}", None

    _converted = convert_tools_to_openai_schema(tools)
    available_functions = _converted[1]
    result = execute_parsed_tool_call(parsed, available_functions)
    return result, parsed


def execute_parsed_tool_call(
    parsed: dict[str, Any],
    available_functions: dict[str, Any],
) -> str:
    """根据解析结果执行工具调用。

    Args:
        parsed: parse_tool_call_from_text 的返回值
        available_functions: 工具名 -> 可调用对象的映射

    Returns:
        工具执行结果字符串，或错误信息
    """
    tool_name = parsed.get("tool")
    inp = parsed.get("input") or {}
    if not tool_name:
        return "错误：解析结果缺少 tool 字段"
    if tool_name not in available_functions:
        return f"错误：未知工具 {tool_name}，可用工具: {list(available_functions.keys())}"
    try:
        fn = available_functions[tool_name]
        result = fn(**inp) if callable(fn) else None
        return str(result) if result is not None else ""
    except Exception as e:
        return f"工具执行失败: {e}"
