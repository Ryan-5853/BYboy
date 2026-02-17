"""运行日志 - 详细记录每轮每个 LLM 的输入输出，保存到本地文件"""
import json
from datetime import datetime
from pathlib import Path
from typing import Any

# 当前运行状态（由 BYCrewV2 设置）
_current_run_id: str | None = None
_current_round: int = 0
_log_file_handle = None
_call_index: int = 0


def _serialize_message(msg: Any) -> dict | str:
    """将单条 message 转为可序列化结构"""
    if isinstance(msg, dict):
        role = msg.get("role", "?")
        content = msg.get("content", msg)
        if isinstance(content, list):
            parts = []
            for c in content:
                if isinstance(c, dict):
                    t = c.get("type", "text")
                    v = c.get("text", c.get("input", str(c)))
                    parts.append({"type": t, "value": str(v)[:10000]})
                else:
                    parts.append({"type": "raw", "value": str(c)[:10000]})
            return {"role": role, "content": parts}
        return {"role": role, "content": str(content)[:20000]}
    if hasattr(msg, "role") and hasattr(msg, "content"):
        return {
            "role": getattr(msg, "role", "?"),
            "content": str(getattr(msg, "content", ""))[:20000],
        }
    return str(msg)[:20000]


def _serialize_response(resp: Any) -> str:
    """将 LLM 响应转为字符串"""
    if resp is None:
        return "(None)"
    s = str(resp)
    return s[:50000] + ("...[truncated]" if len(s) > 50000 else s)


def _ensure_log_dir(log_dir: str) -> Path:
    p = Path(log_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _before_hook(context) -> None:
    global _call_index
    if _current_run_id is None or _log_file_handle is None:
        return
    try:
        agent_role = getattr(context.agent, "role", None) if context.agent else None
        task_desc = (
            (context.task.description[:200] + "...")
            if context.task and hasattr(context.task, "description")
            else None
        )
        task_name = getattr(context.task, "name", None) or task_desc

        messages_serialized = []
        for m in (context.messages or []):
            messages_serialized.append(_serialize_message(m))

        entry = {
            "ts": datetime.now().isoformat(),
            "round": _current_round,
            "call_index": _call_index,
            "phase": "input",
            "agent_role": str(agent_role) if agent_role else None,
            "task_name": str(task_name)[:500] if task_name else None,
            "iterations": getattr(context, "iterations", 0),
            "messages_count": len(messages_serialized),
            "messages": messages_serialized,
        }
        _log_file_handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        _log_file_handle.flush()
        _call_index += 1
    except Exception as e:
        _log_file_handle.write(
            json.dumps(
                {
                    "ts": datetime.now().isoformat(),
                    "error": f"before_hook: {e}",
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        _log_file_handle.flush()


def _after_hook(context) -> None:
    if _current_run_id is None or _log_file_handle is None:
        return
    try:
        agent_role = getattr(context.agent, "role", None) if context.agent else None
        task_desc = (
            (context.task.description[:200] + "...")
            if context.task and hasattr(context.task, "description")
            else None
        )
        task_name = getattr(context.task, "name", None) or task_desc

        entry = {
            "ts": datetime.now().isoformat(),
            "round": _current_round,
            "phase": "output",
            "agent_role": str(agent_role) if agent_role else None,
            "task_name": str(task_name)[:500] if task_name else None,
            "response": _serialize_response(context.response),
        }
        _log_file_handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        _log_file_handle.flush()
    except Exception as e:
        _log_file_handle.write(
            json.dumps(
                {
                    "ts": datetime.now().isoformat(),
                    "error": f"after_hook: {e}",
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        _log_file_handle.flush()


class RunLogger:
    """运行日志记录器 - 记录每轮每个 LLM 调用的输入输出到本地文件"""

    def __init__(self, log_dir: str = "logs"):
        self.log_dir: Path = _ensure_log_dir(log_dir)
        self._run_id: str | None = None
        self._file = None

    def start_run(self, run_id: str | None = None) -> str:
        """开始一次运行，创建日志文件"""
        global _current_run_id, _current_round, _log_file_handle, _call_index
        register_llm_hooks()  # 确保 hooks 已注册（若 main 未提前调用）
        _current_run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        _current_round = 0
        _call_index = 0
        fpath = self.log_dir / f"run_{_current_run_id}.jsonl"
        self._file = open(fpath, "w", encoding="utf-8")
        _log_file_handle = self._file
        self._file.write(
            json.dumps(
                {
                    "ts": datetime.now().isoformat(),
                    "event": "run_start",
                    "run_id": _current_run_id,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        self._file.flush()
        return _current_run_id

    def set_round(self, round_num: int) -> None:
        """设置当前轮次"""
        global _current_round
        _current_round = round_num
        if self._file:
            self._file.write(
                json.dumps(
                    {
                        "ts": datetime.now().isoformat(),
                        "event": "round_start",
                        "round": round_num,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            self._file.flush()

    def end_run(self) -> None:
        """结束运行，关闭文件"""
        global _current_run_id, _log_file_handle
        if self._file:
            self._file.write(
                json.dumps(
                    {
                        "ts": datetime.now().isoformat(),
                        "event": "run_end",
                        "run_id": _current_run_id,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            self._file.close()
            self._file = None
        _current_run_id = None
        _log_file_handle = None

    def log_event(self, event: str, data: dict | None = None) -> None:
        """记录自定义事件"""
        if self._file:
            entry = {"ts": datetime.now().isoformat(), "event": event, **(data or {})}
            self._file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._file.flush()


# 全局 logger 实例
_run_logger: RunLogger | None = None

# 模块级：是否已注册 hooks（CrewAI executor 在创建时复制全局 hooks，必须提前注册）
_hooks_registered = False


def register_llm_hooks() -> None:
    """提前注册 LLM hooks。CrewAI 的 executor 在创建时从全局列表复制 hooks，
    因此必须在任何 executor 创建之前调用。建议在 main.py 入口处调用。"""
    global _hooks_registered
    if _hooks_registered:
        return
    try:
        from crewai.hooks import (
            register_after_llm_call_hook,
            register_before_llm_call_hook,
        )
        register_before_llm_call_hook(_before_hook)
        register_after_llm_call_hook(_after_hook)
        _hooks_registered = True
    except Exception:
        pass


def enable_run_logging(log_dir: str = "logs") -> RunLogger:
    """启用运行日志，返回 RunLogger 实例"""
    global _run_logger
    _run_logger = RunLogger(log_dir=log_dir)
    return _run_logger


def get_run_logger() -> RunLogger | None:
    """获取当前 RunLogger"""
    return _run_logger
