"""E2B 代码执行工具 - 在沙箱中运行 Agent 生成的代码"""
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type


class E2BCodeInput(BaseModel):
    """代码执行输入"""

    code: str = Field(
        ...,
        description="【必填】要执行的 Python 代码字符串，必须是完整可运行的代码",
    )


class E2BCodeExecutorTool(BaseTool):
    """在 E2B 沙箱中执行 Python 代码，用于数据处理、简单爬虫等"""

    name: str = "e2b_code_executor"
    description: str = (
        "在安全沙箱中执行 Python 代码。适用于：数据清洗、简单爬虫、表格解析、日期计算等。"
        "【必填】code：必须传入完整的 Python 代码字符串，调用格式为 {\"code\": \"你的代码\"}。不传 code 则无法执行。"
    )
    args_schema: Type[BaseModel] = E2BCodeInput

    def _run(self, code: str) -> str:
        try:
            from e2b_code_interpreter import Sandbox

            sandbox = Sandbox.create()
            execution = sandbox.run_code(code, timeout=60)
            logs = execution.logs
            results = getattr(execution, "results", [])
            err = getattr(execution, "error", None)

            out = []
            if logs:
                stdout = getattr(logs, "stdout", []) or []
                stderr = getattr(logs, "stderr", []) or []
                if stdout:
                    out.append("stdout:\n" + "\n".join(str(s) for s in stdout))
                if stderr:
                    out.append("stderr:\n" + "\n".join(str(s) for s in stderr))
            if results:
                for r in results:
                    txt = str(r) if r else ""
                    if txt:
                        out.append(f"result: {txt}")
            if err:
                out.append(f"error: {err}")
            return "\n".join(out) if out else "执行完成，无输出"
        except Exception as e:
            return f"执行失败: {e}"


e2b_code_executor_tool = E2BCodeExecutorTool()
