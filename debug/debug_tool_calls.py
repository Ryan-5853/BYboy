"""工具调用调试 - 打印 LLM 原始输出与解析后的参数

用法：在 main.py 开头 import 本模块即可启用
"""
import json
import sys

# 调试输出前缀
PREFIX = "[DEBUG Tool]"

# 单条消息/响应的最大打印长度
_MAX_LOG_LEN = 2000


def _log(msg: str) -> None:
    print(f"{PREFIX} {msg}", file=sys.stderr, flush=True)


def _serialize_message(msg) -> str:
    """将单条 message 转为可读字符串"""
    if isinstance(msg, dict):
        role = msg.get("role", "?")
        content = msg.get("content", msg)
        if isinstance(content, list):
            parts = []
            for c in content:
                if isinstance(c, dict):
                    t = c.get("type", "text")
                    v = c.get("text", c.get("input", str(c)))
                    parts.append(f"[{t}]: {str(v)[:_MAX_LOG_LEN]}")
                else:
                    parts.append(str(c)[:_MAX_LOG_LEN])
            content = "\n".join(parts)
        else:
            content = str(content)[:_MAX_LOG_LEN]
        return f"role={role} content={content}"
    if hasattr(msg, "role") and hasattr(msg, "content"):
        return f"role={getattr(msg, 'role', '?')} content={str(getattr(msg, 'content', ''))[:_MAX_LOG_LEN]}"
    return str(msg)[:_MAX_LOG_LEN]


def _install_executor_patch() -> None:
    """Patch CrewAgentExecutor._handle_native_tool_calls 以打印 LLM 原始输出"""
    try:
        from crewai.agents import crew_agent_executor
        from crewai.utilities.string_utils import sanitize_tool_name

        original = crew_agent_executor.CrewAgentExecutor._handle_native_tool_calls

        def patched_handle_native_tool_calls(self, tool_calls, available_functions):
            if not tool_calls:
                return original(self, tool_calls, available_functions)

            tool_call = tool_calls[0]
            func_args_raw = None
            func_name = None

            # 提取原始参数（与 executor 逻辑一致）
            if hasattr(tool_call, "function"):
                func_name = sanitize_tool_name(tool_call.function.name)
                func_args_raw = tool_call.function.arguments
            elif hasattr(tool_call, "function_call") and tool_call.function_call:
                func_name = sanitize_tool_name(tool_call.function_call.name)
                func_args_raw = (
                    dict(tool_call.function_call.args)
                    if tool_call.function_call.args
                    else {}
                )
            elif hasattr(tool_call, "name") and hasattr(tool_call, "input"):
                func_name = sanitize_tool_name(tool_call.name)
                func_args_raw = tool_call.input  # Anthropic: 已是 dict
            elif isinstance(tool_call, dict):
                func_info = tool_call.get("function", {})
                func_name = sanitize_tool_name(
                    func_info.get("name", "") or tool_call.get("name", "")
                )
                func_args_raw = func_info.get("arguments", "{}") or tool_call.get(
                    "input", {}
                )

            # 解析 args_dict
            if isinstance(func_args_raw, str):
                try:
                    args_dict = json.loads(func_args_raw)
                except json.JSONDecodeError:
                    args_dict = {}
            else:
                args_dict = func_args_raw if func_args_raw is not None else {}

            # 调试输出
            _log("-" * 50)
            _log(f"工具名: {func_name}")
            _log(f"LLM 原始输出类型: {type(func_args_raw).__name__}")
            _log(f"LLM 原始输出: {repr(func_args_raw)[:500]}")
            _log(f"解析后 args_dict: {args_dict}")
            for k in ("url", "target", "link"):
                if k in args_dict:
                    _log(f"{k} 值: {str(args_dict[k])[:200]}")
            _log("-" * 50)

            return original(self, tool_calls, available_functions)

        crew_agent_executor.CrewAgentExecutor._handle_native_tool_calls = (
            patched_handle_native_tool_calls
        )
        _log("已安装 CrewAgentExecutor patch，将打印每次工具调用的 LLM 原始输出")

    except Exception as e:
        _log(f"安装 patch 失败: {e}")


def _install_tool_hook() -> None:
    """注册 before_tool_call hook 打印传入工具的参数"""
    try:
        from crewai.hooks import register_before_tool_call_hook

        def debug_hook(context):
            _log(f"[Hook] 工具 {context.tool_name} 即将执行")
            _log(f"[Hook] tool_input = {context.tool_input}")
            return None  # 不阻止执行

        register_before_tool_call_hook(debug_hook)
        _log("已注册 before_tool_call hook")

    except Exception as e:
        _log(f"注册 hook 失败: {e}")


def _install_llm_hooks() -> None:
    """注册 before/after_llm_call hook，打印每次访问模型时的 prompt 和原始输出"""
    try:
        from crewai.hooks import (
            register_after_llm_call_hook,
            register_before_llm_call_hook,
        )

        def before_hook(context):
            _log("=" * 60)
            _log("[LLM] 即将调用模型 - prompt (messages):")
            for i, m in enumerate(context.messages or []):
                _log(f"  [{i}] {_serialize_message(m)}")
            _log("=" * 60)
            return None

        def after_hook(context):
            resp = context.response
            if resp is None:
                resp = "(None)"
            elif len(str(resp)) > _MAX_LOG_LEN:
                resp = str(resp)[:_MAX_LOG_LEN] + "...[truncated]"
            else:
                resp = str(resp)
            _log("-" * 60)
            _log("[LLM] 模型原始输出 (response):")
            _log(resp)
            _log("-" * 60)
            return None

        register_before_llm_call_hook(before_hook)
        register_after_llm_call_hook(after_hook)
        _log("已注册 before_llm_call / after_llm_call hook，将打印每次 LLM 调用的 prompt 与原始输出")

    except Exception as e:
        _log(f"注册 LLM hook 失败: {e}")


def enable() -> None:
    """启用调试（patch executor + LLM hooks + tool hook）"""
    _install_executor_patch()
    _install_llm_hooks()
    _install_tool_hook()
