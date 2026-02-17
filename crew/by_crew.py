"""保研信息搜集 Crew - 定义 Agents 与 Tasks"""
import os

from crewai import Agent, Crew, LLM, Process, Task

from config import settings
from tools import e2b_code_executor_tool, firecrawl_crawl_tool, firecrawl_scrape_tool


def _create_llm() -> LLM:
    """创建 LLM 实例，优先级：PackyAPI > Claude > OpenAI 兼容
    PackyAPI: Claude 用 Anthropic 格式(base无/v1)，GPT/Codex 用 OpenAI 格式(base含/v1)
    """
    kwargs = {"model": settings.model, "temperature": 0.3}
    if settings.packyapi_api_key and settings.packyapi_base_url:
        base_url = settings.packyapi_base_url.rstrip("/")
        # Claude 模型：CrewAI Anthropic 提供方需从环境变量读取
        if settings.model.lower().startswith("claude"):
            os.environ["ANTHROPIC_API_KEY"] = settings.packyapi_api_key
            os.environ["ANTHROPIC_BASE_URL"] = base_url
            kwargs["model"] = f"anthropic/{settings.model}" if not settings.model.startswith("anthropic/") else settings.model
            return LLM(**kwargs)
        # GPT/Codex：OpenAI 格式
        kwargs["api_key"] = settings.packyapi_api_key
        kwargs["base_url"] = base_url
        return LLM(**kwargs)
    if settings.anthropic_api_key:
        kwargs["api_key"] = settings.anthropic_api_key
        return LLM(**kwargs)
    if settings.openai_api_key:
        kwargs["api_key"] = settings.openai_api_key
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return LLM(**kwargs)


def create_by_crew() -> Crew:
    """创建保研信息搜集 Crew"""

    llm = _create_llm()

    # 网页抓取工具（需配置 FIRECRAWL_API_KEY）
    web_tools = [t for t in (firecrawl_scrape_tool, firecrawl_crawl_tool) if t is not None]
    if not web_tools:
        import warnings
        warnings.warn("未配置 FIRECRAWL_API_KEY，网页抓取功能不可用。请在 .env 中设置。", UserWarning)

    # 信息搜集员：负责抓取网页、爬取站点
    researcher = Agent(
        role="保研信息搜集员",
        goal="搜集高校保研招生信息，包括夏令营、预推免、九推等通知公告",
        backstory="你熟悉各高校研究生招生网站结构，擅长定位保研相关页面并提取关键信息。",
        tools=web_tools or [e2b_code_executor_tool],
        llm=llm,
        verbose=True,
    )

    # 分析整理员：负责结构化、汇总信息，必要时用代码处理数据
    analyst = Agent(
        role="保研信息分析员",
        goal="将搜集到的保研信息整理成结构化报告，提取截止日期、申请条件等关键字段",
        backstory="你擅长从非结构化文本中提取关键信息，并能用代码进行数据清洗与汇总。",
        tools=(web_tools or []) + [e2b_code_executor_tool],
        llm=llm,
        verbose=True,
    )

    # 任务：搜集（inputs 中的 target_school、urls 会替换下方占位符）
    task_research = Task(
        description="目标学校：{target_school}。请抓取以下 URL 的保研相关网页内容：{urls}。"
        "使用 firecrawl 工具获取该页面的 Markdown 内容（夏令营、预推免、招生简章等）。"
        "若未配置 firecrawl，请用代码执行工具尝试获取页面内容。",
        expected_output="原始网页内容的 Markdown 汇总，包含来源 URL。",
        agent=researcher,
    )

    # 任务：分析整理
    task_analyze = Task(
        description="基于搜集员提供的网页内容，提取并整理：学校名称、项目类型（夏令营/预推免/九推）、"
        "截止日期、申请条件、联系方式等。若需数据清洗或表格解析，可使用代码执行工具。",
        expected_output="结构化的保研信息报告，包含各高校/项目的关键信息列表。",
        agent=analyst,
        context=[task_research],
    )

    crew = Crew(
        agents=[researcher, analyst],
        tasks=[task_research, task_analyze],
        process=Process.sequential,
        verbose=True,
    )

    return crew


class BYCrew:
    """保研信息搜集 Crew 封装"""

    def __init__(self):
        self._crew = create_by_crew()

    def run(self, inputs: dict | None = None) -> str:
        """执行 Crew，inputs 可包含 target_school、urls 等"""
        return self._crew.kickoff(inputs=inputs or {})
