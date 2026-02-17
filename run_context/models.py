"""运行上下文数据模型"""
from pydantic import BaseModel, Field


class RunContext(BaseModel):
    """单次运行的持久化上下文，用于恢复与追问"""

    run_id: str = Field(description="运行 ID")
    saved_at: str = Field(description="保存时间 ISO 格式")
    target_school: str = Field(description="目标学校")
    urls: str = Field(default="", description="起始 URL")
    last_round: int = Field(default=0, description="上次执行到的轮次")
    is_done: bool = Field(default=False, description="是否已达成目标")
    final_summary: str = Field(default="", description="若已完成时的汇总")
    last_handoff: dict | None = Field(default=None, description="上一轮 CommanderHandoff（用于继续）")
    all_rounds_analyst_outputs: list[str] = Field(
        default_factory=list, description="各轮内容分析师产出"
    )
    task_navigate_output: str | None = Field(default=None, description="操作手上轮产出摘要")
    task_crawl_output: str | None = Field(default=None, description="工程师上轮产出摘要")
    task_analyze_output: str | None = Field(default=None, description="分析师上轮产出摘要")
    user_questions: list[str] = Field(
        default_factory=list, description="用户历次追问/新要求"
    )
