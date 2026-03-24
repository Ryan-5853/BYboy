"""纯文本工具调用 Executor - 替代原生 tool_use

因 PackyAPI 的 tool_use 链路 input 始终为空，改用纯文本：
- 不传 tools 给 LLM，让模型输出文本
- 解析文本中的 JSON：{"tool": "工具名", "input": {...}}
- 严禁使用任何工具调用链路（tool_use/function_call/WebFetch/Write 等）
"""
import json

from crewai.agents.crew_agent_executor import CrewAgentExecutor
from crewai.agents.parser import AgentFinish
from crewai.utilities.agent_utils import (
    convert_tools_to_openai_schema,
    enforce_rpm_limit,
    get_llm_response,
    handle_context_length,
    handle_max_iterations_exceeded,
    has_reached_max_iterations,
    is_context_length_exceeded,
)
from pydantic import BaseModel

from tools.text_tool_parser import parse_tool_call_from_text


# 禁止工具调用链路的明确提示（注入到每次 LLM 调用前的 messages）
TOOL_FORMAT_INSTRUCTION = (
    "【严禁工具调用】本系统不允许使用任何工具调用链路（tool_use、function_call、WebFetch、Write 等）。"
    "你必须且只能输出纯文本。"
    "若需抓取网页，输出一行 JSON：{\"tool\": \"firecrawl_web_scrape_tool\", \"input\": {\"url\": \"https://完整地址\"}}，url 必填。"
    "若任务已完成，直接输出最终答案文本。"
    "任何 tool_use/WebFetch/Write 格式的输出均不合法，将导致重试或任务中止。"
)

# 模型误调用工具时的反馈，要求重新生成
TOOL_USE_INVALID_FEEDBACK = (
    "【输出不合法】你刚才的输出是工具调用格式（tool_use/WebFetch/Write 等），本系统禁止使用。"
    "请直接输出纯文本或 JSON 字符串，不要使用任何工具。重新生成你的回答。"
)


class ToolUseNotAllowedError(Exception):
    """模型多次返回工具调用格式，已重试仍失败，需上报总指挥"""

    def __init__(self, agent_role: str, retry_count: int):
        self.agent_role = agent_role
        self.retry_count = retry_count
        super().__init__(
            f"{agent_role} 连续 {retry_count + 1} 次返回工具调用格式，已重试仍失败"
        )


def _is_tool_use_response(answer) -> bool:
    """判断是否为 API 返回的 tool_use（非我们要求的纯文本格式）"""
    if isinstance(answer, list) and answer:
        first = answer[0]
        if hasattr(first, "type") and getattr(first, "type", None) == "tool_use":
            return True
        if hasattr(first, "name") and hasattr(first, "input"):
            return True
        if isinstance(first, dict) and first.get("type") == "tool_use":
            return True
    # 字符串形式（如 "[ToolUseBlock(...)]"），仅检测明确的结构化标识
    s = str(answer) if answer is not None else ""
    if "ToolUseBlock" in s or (s.strip().startswith("[") and "tool_use" in s):
        if '"tool":' in s and '"input":' in s:
            return False  # 纯文本 JSON 格式，合法
        return True
    return False


MAX_TOOL_USE_RETRIES = 2  # 检测到 tool_use 时最多重试次数


class TextToolCrewAgentExecutor(CrewAgentExecutor):
    """使用纯文本解析工具调用的 Executor。严禁使用 tool_use 链路，误用则反馈+重试，仍失败则上报。"""

    def _invoke_loop_native_tools(self) -> AgentFinish:
        """用纯文本模式替代原生 tool_use：不传 tools，解析模型输出的 JSON 并手动调用"""
        if not self.original_tools:
            return self._invoke_loop_native_no_tools()

        # CrewAI 1.x 返回 (schemas, callables, tool_name_mapping)；父类 _handle_native_tool_calls 依赖 _tool_name_mapping
        _converted = convert_tools_to_openai_schema(self.original_tools)
        available_functions = _converted[1]
        self._tool_name_mapping = (
            _converted[2] if len(_converted) > 2 else {}
        )

        if not any(
            "严禁工具调用" in str(m.get("content", ""))
            for m in self.messages
            if isinstance(m.get("content"), str)
        ):
            self._append_message(TOOL_FORMAT_INSTRUCTION, role="user")

        tool_use_retry_count = 0
        while True:
            try:
                if has_reached_max_iterations(self.iterations, self.max_iter):
                    formatted_answer = handle_max_iterations_exceeded(
                        None,
                        printer=self._printer,
                        i18n=self._i18n,
                        messages=self.messages,
                        llm=self.llm,
                        callbacks=self.callbacks,
                        verbose=self.agent.verbose,
                    )
                    self._show_logs(formatted_answer)
                    return formatted_answer

                enforce_rpm_limit(self.request_within_rpm_limit)

                answer = get_llm_response(
                    llm=self.llm,
                    messages=self.messages,
                    callbacks=self.callbacks,
                    printer=self._printer,
                    tools=None,
                    available_functions=None,
                    from_task=self.task,
                    from_agent=self.agent,
                    response_model=self.response_model,
                    executor_context=self,
                    verbose=self.agent.verbose,
                )

                # API 返回了 tool_use（如 WebFetch），不合法 -> 不猜测不补偿，反馈后重试
                if _is_tool_use_response(answer):
                    if tool_use_retry_count >= MAX_TOOL_USE_RETRIES:
                        raise ToolUseNotAllowedError(
                            agent_role=getattr(self.agent, "role", "unknown"),
                            retry_count=tool_use_retry_count,
                        )
                    self._append_message(TOOL_USE_INVALID_FEEDBACK, role="user")
                    tool_use_retry_count += 1
                    continue

                answer_text = (
                    answer if isinstance(answer, str) else str(answer)
                )
                if isinstance(answer, BaseModel):
                    answer_text = answer.model_dump_json()

                parsed = parse_tool_call_from_text(answer_text)
                if parsed and parsed.get("tool") in available_functions:
                    func_name = parsed["tool"]
                    args_dict = parsed.get("input") or {}
                    # 校验必填参数
                    if func_name in ("firecrawl_web_scrape_tool", "firecrawl_web_crawl_tool", "playwright_local_load"):
                        if not args_dict.get("url") and not args_dict.get("link"):
                            raise ValueError(
                                f"工具 {func_name} 缺少必填参数 url 或 link。"
                                f"正确格式：{{\"tool\": \"{func_name}\", \"input\": {{\"url\": \"https://...\"}}}}"
                            )
                    fake_tool_calls = [
                        {
                            "id": f"call_text_{id(parsed)}",
                            "type": "function",
                            "function": {
                                "name": func_name,
                                "arguments": json.dumps(args_dict),
                            },
                        }
                    ]
                    tool_finish = self._handle_native_tool_calls(
                        fake_tool_calls, available_functions
                    )
                    if tool_finish is not None:
                        return tool_finish
                    continue

                # 非工具调用，视为最终答案
                formatted_answer = AgentFinish(
                    thought="",
                    output=answer_text,
                    text=answer_text,
                )
                self._invoke_step_callback(formatted_answer)
                self._append_message(answer_text)
                self._show_logs(formatted_answer)
                return formatted_answer

            except (ValueError, ToolUseNotAllowedError):
                raise
            except Exception as e:
                if e.__class__.__module__.startswith("litellm"):
                    raise e
                if is_context_length_exceeded(e):
                    handle_context_length(
                        respect_context_window=self.respect_context_window,
                        printer=self._printer,
                        messages=self.messages,
                        llm=self.llm,
                        callbacks=self.callbacks,
                        i18n=self._i18n,
                        verbose=self.agent.verbose,
                    )
                    continue
                raise e
            finally:
                self.iterations += 1
