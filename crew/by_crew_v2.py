"""保研信息搜集 Crew V2 - 四 Agent 架构

架构说明：
- 总指挥：协调所有 Agent，掌握进度与目标，评估任务进度，多轮发布指令直到达成目标
- 软件工程师：编写爬虫/脚本，代码能力强模型
- 操作手：网页交互（Browserbase）、Firecrawl 清洗、调用脚本，逻辑+上下文强模型
- 内容分析师：提取、查证、写入最终输出，逻辑+上下文强模型

多轮机制：总指挥每轮评估操作手/工程师/分析师产出，若未达目标则发布新一轮指令，循环直到总指挥认为完成。
"""
import json
import os
import re
import warnings
from datetime import datetime

from pydantic import BaseModel, Field, ValidationError

from crewai import Agent, Crew, LLM, Process, Task
from crewai.crews.utils import prepare_kickoff
from crewai.tasks.task_output import TaskOutput
from crewai.tasks.output_format import OutputFormat

from config import settings
from crew.text_tool_executor import TextToolCrewAgentExecutor, ToolUseNotAllowedError
from tools import (
    e2b_code_executor_tool,
    firecrawl_crawl_tool,
    firecrawl_scrape_tool,
    web_load_tool,
)

# 多轮循环最大轮数，防止无限循环
MAX_ROUNDS = 5


class CommanderHandoff(BaseModel):
    """总指挥给各 Agent 的明确指令，每个 Agent 只接收自己的部分"""

    instruction_for_operator: str = Field(
        description="给操作手的指令：要访问的完整地址（如 https://yz.tsinghua.edu.cn/）。"
        "操作手会以 JSON 格式调用工具：{\"tool\": \"firecrawl_web_scrape_tool\", \"input\": {\"url\": \"https://...\"}}"
    )
    instruction_for_engineer: str = Field(
        description="给工程师的指令：是否需要编写爬虫、目标 URL、页面结构说明；若无需爬虫则写「无需爬虫」"
    )
    instruction_for_analyst: str = Field(
        description="给内容分析师的指令：需提取的字段、信息分类（可靠/参考）、必须输出结构化 JSON 格式（每条导师一条记录，含 name/title/department/research_direction/academic_achievements/projects_funding/reliable_info/reference_info，每条信息需出处）"
    )


class CommanderEvaluation(BaseModel):
    """总指挥对当前轮次的评估：是否达成目标，若未达成则发布下一轮指令"""

    is_done: bool = Field(
        description="是否已达成搜集目标。若官网可靠信息、新闻补充、外部参考信息均已充分搜集并格式化输出，则为 true"
    )
    final_summary: str = Field(
        default="",
        description="若 is_done 为 true，此处写最终汇总说明；否则可留空",
    )
    next_handoff: CommanderHandoff | None = Field(
        default=None,
        description="若 is_done 为 false，此处写下一轮给操作手/工程师/分析师的指令；否则为 null",
    )
    abort_reason: str | None = Field(
        default=None,
        description="若认为逻辑链路有严重问题、无法继续，在此说明原因；否则留空。留空时系统会继续执行。",
    )


def _llm(model_key: str, temperature: float = 0.3) -> LLM:
    """根据配置创建 LLM，支持 PackyAPI/Claude/OpenAI"""
    model = getattr(settings, model_key, None) or settings.model
    kwargs = {"model": model, "temperature": temperature}
    if settings.packyapi_api_key and settings.packyapi_base_url:
        base_url = settings.packyapi_base_url.rstrip("/")
        if model.lower().startswith("claude") or "claude" in model.lower():
            os.environ["ANTHROPIC_API_KEY"] = settings.packyapi_api_key
            os.environ["ANTHROPIC_BASE_URL"] = base_url
            if not model.startswith("anthropic/"):
                kwargs["model"] = f"anthropic/{model}"
            return LLM(**kwargs)
        kwargs["api_key"] = settings.packyapi_api_key
        kwargs["base_url"] = base_url
        return LLM(**kwargs)
    if settings.anthropic_api_key:
        kwargs["api_key"] = settings.anthropic_api_key
        return LLM(**kwargs)
    kwargs["api_key"] = settings.openai_api_key
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return LLM(**kwargs)


def create_by_crew_v2():
    """创建四 Agent 保研信息搜集 Crew"""

    web_tools = [t for t in (firecrawl_scrape_tool, firecrawl_crawl_tool) if t is not None]
    if not web_tools:
        warnings.warn("未配置 FIRECRAWL_API_KEY，Firecrawl 不可用。", UserWarning)

    operator_tools = list(web_tools)
    operator_tools.append(web_load_tool)  # Browserbase 或本地 Playwright
    operator_tools.append(e2b_code_executor_tool)

    # 1. 总指挥 - 逻辑+上下文强（allow_delegation=False 避免 PackyAPI 返回 tool_use 导致解析失败）
    commander = Agent(
        role="总指挥",
        goal="协调导师信息搜集全流程：官网可靠信息→新闻补充→外部参考信息，掌握进度并验收",
        backstory="你是经验丰富的项目协调者，擅长拆解目标、分配任务、跟踪进度。"
        "你熟悉导师信息搜集的三阶段流程：学院官网师资页→学校新闻→百度/贴吧等外部平台，且要求所有信息均有出处。",
        llm=_llm("model_commander"),
        verbose=True,
        allow_delegation=False,
    )

    # 2. 软件工程师 - 代码能力强（纯文本工具调用，规避 PackyAPI tool_use 空 input）
    engineer = Agent(
        role="软件工程师",
        goal="根据需求编写爬虫、解析脚本等代码，在 E2B 沙箱中执行并交付可复用脚本",
        backstory="你是精通 Python 的工程师，擅长 requests、BeautifulSoup、正则等。"
        "你能根据操作手或总指挥的需求，快速编写可运行的爬虫脚本。",
        tools=[e2b_code_executor_tool],
        llm=_llm("model_engineer", temperature=0.2),
        verbose=True,
        executor_class=TextToolCrewAgentExecutor,
    )

    # 3. 操作手 - 逻辑+上下文强，具备网页交互（纯文本工具调用）
    operator = Agent(
        role="操作手",
        goal="根据总指挥指令，访问指定 URL，调用 Firecrawl 等工具清洗网页并交付下游",
        backstory="你负责与网页交互：加载 URL、判断是否需要点击/换页、决定何时退出。"
        "调用工具时用 JSON 格式输出 {\"tool\": \"工具名\", \"input\": {\"url\": \"https://...\"}}，支持 url 或 link 参数。"
        "当现成工具无法满足时，你会请求软件工程师编写爬虫。",
        tools=operator_tools or [e2b_code_executor_tool],
        llm=_llm("model_operator"),
        verbose=True,
        executor_class=TextToolCrewAgentExecutor,
    )

    # 4. 内容分析师 - 逻辑+上下文强（纯文本工具调用）
    analyst = Agent(
        role="内容分析师",
        goal="从上游网页数据中提取导师信息，区分可靠信息与参考信息，每条均注明出处",
        backstory="你擅长从非结构化文本中提取关键信息，并做交叉验证。"
        "你输出结构化的导师列表（JSON 格式）：每条导师一条记录，含 name、title、department、research_direction、academic_achievements、projects_funding、reliable_info、reference_info 等字段，可靠信息与参考信息均需标注出处。",
        tools=[e2b_code_executor_tool],
        llm=_llm("model_analyst"),
        verbose=True,
        executor_class=TextToolCrewAgentExecutor,
    )

    # 任务定义（inputs: target_school, urls）
    # 总指挥：输出结构化指令，分别下达给操作手、工程师、内容分析师
    task_plan = Task(
        description="""目标：搜集 {target_school} 自动化/机器人/人工智能/控制工程相关学科具有硕士和直博招生资格导师的信息。

【搜集流程与信息分层】

阶段一 - 学院官网（可靠信息）：
- 从学院官网获取完整导师名单，访问师资/导师介绍页
- 从官方介绍中总结信息，标记为「可靠信息」，分项详细记录：
  - 个人基本信息：姓名、职称、所属院系/研究所、招生类型（硕士/直博）
  - 研究方向
  - 学术成就：代表性论文、获奖、头衔等
  - 课题与经费：横向课题、纵向课题、获批经费等

阶段二 - 学校新闻（补充可靠信息）：
- 在学校新闻栏目中搜索导师姓名或相关活动
- 可从新闻中提取导师动态、项目进展等，注明来源
- 可尝试在官网站内搜索导师姓名，获取更多官方消息

阶段三 - 外部平台（参考信息）：
- 在百度、贴吧等搜索引擎或平台搜索「导师姓名+为人」「导师姓名+性格」「导师姓名+评价」等
- 收集学生/网友视角的评价、口碑、风格等，标记为「参考信息」
- 每一条参考信息必须注明出处和依据（来源 URL 或平台+时间）

【输出要求】
- 必须整理成结构化数据，每条导师一条记录
- 区分「可靠信息」与「参考信息」，所有信息均需有出处
- 结构化格式示例（JSON 数组）：
  {{"name":"导师姓名","title":"职称","department":"院系","admission_type":"硕士/直博","research_direction":"研究方向","academic_achievements":"学术成就","projects_funding":"课题与经费","reliable_info":[{{"content":"...","source":"出处"}}],"reference_info":[{{"content":"...","source":"出处"}}]}}

起始 URL：{urls}。请按 CommanderHandoff 格式输出，为三个 Agent 分别撰写明确指令：
1. instruction_for_operator：要访问的完整地址（学院官网师资页、新闻页、或需搜索的 URL）；
2. instruction_for_engineer：是否需要爬虫、目标 URL、页面结构；若无需则写「无需爬虫」；
3. instruction_for_analyst：本阶段需提取的字段、信息分类（可靠/参考）、必须输出上述结构化 JSON 格式、每条信息均需出处。

【JSON 格式要求】指令文本中若需引用，请用「」或单引号，勿在字符串内使用未转义的英文双引号。""",
        expected_output="CommanderHandoff 格式的 JSON，包含 instruction_for_operator、instruction_for_engineer、instruction_for_analyst 三个字段。",
        agent=commander,
        output_pydantic=CommanderHandoff,
    )

    # 操作手：只执行 instruction_for_operator，不参考其他信息
    task_navigate = Task(
        description="执行总指挥给你的指令。\n\n"
        "上下文中的 instruction_for_operator 就是你的唯一指令，只执行该部分，不要参考其他字段。\n\n"
        "调用工具时输出 JSON：{{\"tool\": \"工具名\", \"input\": {{\"url\": \"https://...\"}}}}，支持 url 或 link 参数。\n\n"
        "将清洗后的网页 Markdown 交给内容分析师。",
        expected_output="清洗后的网页 Markdown 内容，附来源 URL。",
        agent=operator,
        context=[task_plan],
    )

    # 工程师：只执行 instruction_for_engineer
    task_crawl = Task(
        description="执行总指挥给你的指令。\n\n"
        "上下文中的 instruction_for_engineer 就是你的唯一指令，只执行该部分。\n\n"
        "若指令为「无需爬虫」，直接输出「无需爬虫」；否则根据目标 URL 编写 Python 爬虫，在 E2B 沙箱执行。",
        expected_output="爬虫脚本及执行结果，或「无需爬虫」说明。",
        agent=engineer,
        context=[task_plan, task_navigate],
    )

    # 内容分析师：只执行 instruction_for_analyst
    task_analyze = Task(
        description="执行总指挥给你的指令。\n\n"
        "上下文中的 instruction_for_analyst 就是你的唯一指令，只执行该部分。\n\n"
        "基于操作手提供的网页数据（及工程师的爬虫结果若有），按指令提取字段并输出结构化数据（JSON 格式，每条导师一条记录，含可靠信息与参考信息及出处）。",
        expected_output="结构化 JSON 数据：导师列表，每条含 name、title、department、research_direction、academic_achievements、projects_funding、reliable_info、reference_info 等字段，所有信息均标注出处。",
        agent=analyst,
        context=[task_plan, task_navigate, task_crawl],
    )

    # 总指挥评估：判断是否达成目标，若未达成则发布下一轮指令
    task_evaluate = Task(
        description="""你已看到本轮的完整产出：操作手抓取的页面、工程师的爬虫结果、内容分析师的结构化报告。

目标：搜集 {target_school} 自动化/机器人/人工智能/控制工程相关学科导师信息，分三阶段：
- 阶段一：学院官网完整导师名单 + 官方介绍（可靠信息：研究方向、学术成就、课题经费等）
- 阶段二：学校新闻补充
- 阶段三：百度/贴吧等外部平台（参考信息：为人、性格、评价，每条需出处）

请评估当前进度并决定下一步：
1. 若尚未获取完整导师名单或官方介绍，则 is_done=false，在 next_handoff 中指定学院官网师资页、导师介绍页等 URL；
2. 若官网可靠信息已充分，但尚未补充新闻或外部参考，则 is_done=false，在 next_handoff 中指定新闻页、或要求操作手在百度/贴吧搜索「导师姓名+为人/性格/评价」；
3. 若需工程师编写爬虫批量抓取导师列表或详情页，在 next_handoff.instruction_for_engineer 中明确说明；
4. 若三阶段信息均已充分搜集并整理成结构化数据（每条导师一条 JSON 记录，可靠信息+参考信息均有出处），则 is_done=true，在 final_summary 中汇总；
5. 若认为逻辑链路有严重问题、无法继续，在 abort_reason 中说明原因，系统将中止。""",
        expected_output="CommanderEvaluation 格式：is_done、final_summary（若完成）、next_handoff（若未完成）、abort_reason（若需中止）。",
        agent=commander,
        output_pydantic=CommanderEvaluation,
        context=[task_plan, task_navigate, task_crawl, task_analyze],
    )

    crew = Crew(
        agents=[commander, engineer, operator, analyst],
        tasks=[task_plan, task_navigate, task_crawl, task_analyze, task_evaluate],
        process=Process.sequential,
        verbose=True,
    )

    return crew, task_plan, task_navigate, task_crawl, task_analyze, task_evaluate


def _finalize_result(crew, result, all_rounds_analyst_outputs: list[str], target_school: str):
    """完成运行后汇总多轮分析师产出为规范数据库"""
    output_dir = getattr(settings, "output_db_dir", "output")
    if output_dir and all_rounds_analyst_outputs:
        try:
            from output.consolidate import consolidate_to_database

            json_path, db = consolidate_to_database(
                all_rounds_analyst_outputs,
                target_school=target_school,
                output_dir=output_dir,
            )
            if json_path and crew.verbose:
                crew._logger.log(
                    "info",
                    f"导师信息已汇总至 {json_path}（含 JSON + CSV）",
                    color="green",
                )
        except Exception as e:
            if crew.verbose:
                crew._logger.log(
                    "warning",
                    f"汇总数据库失败: {e}",
                    color="yellow",
                )
    return result


def _report_tool_use_to_commander(
    commander,
    task_plan,
    task_navigate,
    task_crawl,
    task_analyze,
    tool_use_error: ToolUseNotAllowedError,
    target_school: str,
) -> CommanderEvaluation:
    """Agent 多次返回 tool_use 仍失败时，上报总指挥由其决定是否中止或继续。"""

    def _summary(task, max_len: int = 1500) -> str:
        out = getattr(task, "output", None) if task else None
        if not out:
            return "(无)"
        raw = getattr(out, "raw", None) or str(out)
        s = str(raw)[:max_len]
        return s + "..." if len(str(raw)) > max_len else s

    prompt = f"""你作为总指挥，以下 Agent 在执行时多次返回了工具调用格式（tool_use/WebFetch/Write），本系统禁止使用，已重试仍失败。

【违规 Agent】{tool_use_error.agent_role}
【重试次数】{tool_use_error.retry_count + 1} 次均返回不合法格式

【本轮已有产出摘要】
- 操作手: {_summary(task_navigate)}
- 工程师: {_summary(task_crawl)}
- 内容分析师: {_summary(task_analyze)}

目标：搜集 {target_school} 自动化/机器人/人工智能/控制工程相关学科导师信息（官网可靠信息、新闻补充、外部参考信息，均需出处）。

请决定：
1. 若认为无法继续（如该 Agent 无法纠正、或逻辑链路已断裂），在 abort_reason 中说明原因，系统将中止；
2. 若认为可尝试调整指令让其他 Agent 继续，在 next_handoff 中给出新指令，is_done=false。

请直接输出 CommanderEvaluation 格式的 JSON，不要使用任何工具：
{{"is_done": false, "final_summary": "", "next_handoff": {{...}} 或 null, "abort_reason": null 或 "中止原因"}}"""

    llm = commander.llm
    resp = llm.call([{"role": "user", "content": prompt}])
    text = str(resp) if not isinstance(resp, str) else resp

    json_match = re.search(r"\{[\s\S]*\}", text)
    if not json_match:
        raise ValueError(f"总指挥 tool_use 上报响应未返回有效 JSON: {text[:500]}")
    data = json.loads(json_match.group())
    nh = data.get("next_handoff")
    next_handoff = CommanderHandoff.model_validate(nh) if nh else None
    evaluation = CommanderEvaluation(
        is_done=data.get("is_done", False),
        final_summary=data.get("final_summary", ""),
        next_handoff=next_handoff,
        abort_reason=data.get("abort_reason"),
    )
    if evaluation.abort_reason:
        raise RuntimeError(
            f"总指挥判定 tool_use 违规无法继续，中止执行: {evaluation.abort_reason}"
        )
    return evaluation


def _retry_evaluate_with_feedback(
    commander,
    task_plan,
    task_navigate,
    task_crawl,
    task_analyze,
    error_feedback: str,
    target_school: str,
) -> CommanderEvaluation:
    """解析失败时反馈给总指挥，由其重新评估。直接调用 LLM 避免 tool_use。"""

    def _summary(task, max_len: int = 1500) -> str:
        out = getattr(task, "output", None) if task else None
        if not out:
            return "(无)"
        raw = getattr(out, "raw", None) or str(out)
        s = str(raw)[:max_len]
        return s + "..." if len(str(raw)) > max_len else s

    prompt = f"""你作为总指挥，上一轮评估时出现以下问题，请根据本轮产出重新评估。

【反馈】{error_feedback}

【本轮产出摘要】
- 操作手: {_summary(task_navigate)}
- 工程师: {_summary(task_crawl)}
- 内容分析师: {_summary(task_analyze)}

目标：搜集 {target_school} 自动化/机器人/人工智能/控制工程相关学科导师信息（官网可靠信息、新闻补充、外部参考信息，均需出处）。

请直接输出 CommanderEvaluation 格式的 JSON，不要使用任何工具。格式：
{{"is_done": true/false, "final_summary": "...", "next_handoff": {{...}} 或 null, "abort_reason": null 或 "原因"}}

若逻辑链路有严重问题（如分析师未收到数据且无法通过下一轮修复），在 abort_reason 中说明；否则 abort_reason 为 null。"""

    llm = commander.llm
    resp = llm.call([{"role": "user", "content": prompt}])
    text = str(resp) if not isinstance(resp, str) else resp

    json_match = re.search(r"\{[\s\S]*\}", text)
    if not json_match:
        raise ValueError(f"总指挥恢复评估未返回有效 JSON: {text[:500]}")
    data = json.loads(json_match.group())
    nh = data.get("next_handoff")
    next_handoff = CommanderHandoff.model_validate(nh) if nh else None
    evaluation = CommanderEvaluation(
        is_done=data.get("is_done", False),
        final_summary=data.get("final_summary", ""),
        next_handoff=next_handoff,
        abort_reason=data.get("abort_reason"),
    )
    if evaluation.abort_reason:
        raise RuntimeError(f"总指挥判定逻辑链路有问题，中止执行: {evaluation.abort_reason}")
    return evaluation


def _resume_with_user_feedback(
    commander,
    ctx,
    new_question: str,
) -> CommanderEvaluation:
    """恢复运行时，总指挥读取上下文并响应用户新要求，输出 CommanderEvaluation。"""

    def _truncate(s: str | None, n: int = 2000) -> str:
        if not s:
            return "(无)"
        return s[:n] + "..." if len(s) > n else s

    prompt = f"""你作为总指挥，以下是上次运行的上下文。用户提出了新的要求或问题，请阅读后决定下一步。

【上次运行上下文】
- 目标学校: {ctx.target_school}
- 起始 URL: {ctx.urls}
- 已执行轮次: {ctx.last_round}
- 是否已完成: {ctx.is_done}
- 上轮操作手产出摘要: {_truncate(ctx.task_navigate_output)}
- 上轮工程师产出摘要: {_truncate(ctx.task_crawl_output)}
- 上轮分析师产出摘要: {_truncate(ctx.task_analyze_output)}
- 已搜集的分析师报告轮数: {len(ctx.all_rounds_analyst_outputs)}

【用户新要求/问题】
{new_question}

请根据上下文与用户要求，输出 CommanderEvaluation 格式的 JSON：
- 若需继续搜集（按用户新要求调整指令），则 is_done=false，在 next_handoff 中给出操作手/工程师/分析师的指令；
- 若用户只是提问且可基于已有信息回答，或任务已完成，则 is_done=true，在 final_summary 中回答或汇总；
- abort_reason 仅在逻辑链路严重错误时填写。

只输出 JSON，勿使用工具。格式：
{{"is_done": true/false, "final_summary": "...", "next_handoff": {{...}} 或 null, "abort_reason": null}}"""

    llm = commander.llm
    resp = llm.call([{"role": "user", "content": prompt}])
    text = str(resp) if not isinstance(resp, str) else resp

    json_match = re.search(r"\{[\s\S]*\}", text)
    if not json_match:
        raise ValueError(f"总指挥恢复响应未返回有效 JSON: {text[:500]}")
    data = json.loads(json_match.group())
    nh = data.get("next_handoff")
    next_handoff = CommanderHandoff.model_validate(nh) if nh else None
    evaluation = CommanderEvaluation(
        is_done=data.get("is_done", False),
        final_summary=data.get("final_summary", ""),
        next_handoff=next_handoff,
        abort_reason=data.get("abort_reason"),
    )
    if evaluation.abort_reason:
        raise RuntimeError(f"总指挥判定逻辑链路有问题: {evaluation.abort_reason}")
    return evaluation


def _retry_plan_with_feedback(
    commander,
    task_plan: Task,
    error_feedback: str,
    target_school: str,
    urls: str,
) -> CommanderHandoff:
    """task_plan 的 JSON 解析失败时，反馈总指挥重新输出 CommanderHandoff。"""

    prompt = f"""你作为总指挥，上一轮输出的 CommanderHandoff JSON 解析失败。

【解析错误】{error_feedback}

常见原因：instruction 字符串内使用了未转义的英文双引号（如 "推免生招生"），导致 JSON 无效。
解决：引用时请用「」或单引号，例如「推免生招生」「通知公告」。

目标：搜集 {target_school} 自动化/机器人/人工智能/控制工程相关学科导师信息（官网可靠信息、新闻补充、外部参考信息，均需出处）。起始 URL：{urls}。

请重新输出 CommanderHandoff 格式的 JSON，确保是合法 JSON：
{{"instruction_for_operator": "...", "instruction_for_engineer": "...", "instruction_for_analyst": "..."}}

只输出 JSON，勿使用工具。"""

    llm = commander.llm
    resp = llm.call([{"role": "user", "content": prompt}])
    text = str(resp) if not isinstance(resp, str) else resp

    json_match = re.search(r"\{[\s\S]*\}", text)
    if not json_match:
        raise ValueError(f"总指挥 plan 重试未返回有效 JSON: {text[:500]}")
    data = json.loads(json_match.group())
    return CommanderHandoff.model_validate(data)


def _handoff_to_task_output(handoff: CommanderHandoff, task_plan: Task) -> TaskOutput:
    """将 CommanderHandoff 转为 TaskOutput，用于注入 task_plan.output"""
    raw = handoff.model_dump_json() if hasattr(handoff, "model_dump_json") else str(handoff)
    return TaskOutput(
        description=task_plan.description,
        name=task_plan.name,
        expected_output=task_plan.expected_output,
        raw=raw,
        pydantic=handoff,
        agent=task_plan.agent.role if task_plan.agent else "总指挥",
        output_format=OutputFormat.PYDANTIC,
    )


class BYCrewV2:
    """保研信息搜集 Crew V2 封装 - 总指挥多轮驱动直到达成目标"""

    def __init__(self):
        result = create_by_crew_v2()
        self._crew = result[0]
        (
            self._task_plan,
            self._task_navigate,
            self._task_crawl,
            self._task_analyze,
            self._task_evaluate,
        ) = result[1:]

    def run(
        self,
        inputs: dict | None = None,
        *,
        resume_from: str | None = None,
        new_question: str | None = None,
        save_context: bool = True,
    ):
        """运行保研信息搜集。

        Args:
            inputs: 初始输入 target_school, urls
            resume_from: 恢复运行的上下文文件路径（如 context/run_xxx.json）
            new_question: 恢复时用户的新要求或问题，总指挥读取上下文后据此继续
            save_context: 是否在运行结束后保存上下文
        """
        inputs = inputs or {}
        prepare_kickoff(self._crew, inputs)

        # 运行日志：记录每轮每个 LLM 的输入输出到本地文件
        run_logger = None
        log_dir = getattr(settings, "run_log_dir", "logs")
        if log_dir:
            try:
                from run_logging.run_logger import enable_run_logging

                run_logger = enable_run_logging(log_dir=log_dir)
                run_id = run_logger.start_run(
                    run_id=datetime.now().strftime("%Y%m%d_%H%M%S")
                )
                if self._crew.verbose:
                    self._crew._logger.log(
                        "info",
                        f"运行日志已启用，保存至 {log_dir}/run_{run_id}.jsonl",
                        color="green",
                    )
            except Exception as e:
                if self._crew.verbose:
                    self._crew._logger.log(
                        "warning",
                        f"运行日志启用失败: {e}",
                        color="yellow",
                    )

        all_rounds_analyst_outputs: list[str] = []
        target_school = inputs.get("target_school", "未知学校")
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        _user_questions: list[str] = []

        def _do_save_context(
            rnd: int,
            done: bool,
            summary: str,
            handoff: CommanderHandoff | None,
            extra_questions: list[str] | None = None,
        ) -> None:
            if not save_context or not getattr(settings, "context_dir", None):
                return
            try:
                from run_context import RunContext, save_context as save_ctx

                def _out_raw(t) -> str | None:
                    o = getattr(t, "output", None)
                    return str(getattr(o, "raw", "") or "")[:3000] if o else None

                ctx = RunContext(
                    run_id=run_id,
                    saved_at=datetime.now().isoformat(),
                    target_school=target_school,
                    urls=inputs.get("urls", ""),
                    last_round=rnd,
                    is_done=done,
                    final_summary=summary,
                    last_handoff=handoff.model_dump() if handoff else None,
                    all_rounds_analyst_outputs=list(all_rounds_analyst_outputs),
                    task_navigate_output=_out_raw(self._task_navigate),
                    task_crawl_output=_out_raw(self._task_crawl),
                    task_analyze_output=_out_raw(self._task_analyze),
                    user_questions=list(_user_questions) + (extra_questions or []),
                )
                path = save_ctx(ctx)
                if self._crew.verbose:
                    self._crew._logger.log(
                        "info", f"上下文已保存至 {path}", color="green"
                    )
            except Exception as e:
                if self._crew.verbose:
                    self._crew._logger.log(
                        "warning", f"保存上下文失败: {e}", color="yellow"
                    )

        try:
            if resume_from and new_question:
                from run_context import load_context

                ctx = load_context(resume_from)
                target_school = ctx.target_school
                inputs.setdefault("target_school", ctx.target_school)
                inputs.setdefault("urls", ctx.urls)
                all_rounds_analyst_outputs = list(ctx.all_rounds_analyst_outputs)
                _user_questions.extend(ctx.user_questions)
                _user_questions.append(new_question)
                if self._crew.verbose:
                    self._crew._logger.log(
                        "info",
                        f"恢复运行：读取 {resume_from}，用户要求: {new_question[:80]}...",
                        color="bold_blue",
                    )
                evaluation = _resume_with_user_feedback(
                    self._crew.agents[0], ctx, new_question
                )
                if evaluation.is_done:
                    _do_save_context(0, True, evaluation.final_summary, None)
                    return _finalize_result(
                        self._crew,
                        self._crew._create_crew_output([]),
                        all_rounds_analyst_outputs,
                        target_school,
                    )
                if evaluation.next_handoff:
                    self._task_plan.output = _handoff_to_task_output(
                        evaluation.next_handoff, self._task_plan
                    )
                    self._task_navigate.output = None
                    self._task_crawl.output = None
                    self._task_analyze.output = None
                else:
                    return _finalize_result(
                        self._crew,
                        self._crew._create_crew_output([]),
                        all_rounds_analyst_outputs,
                        target_school,
                    )

            # 第 1 轮：总指挥发布初始指令（恢复时已注入，跳过）
            if not (resume_from and new_question):
                if run_logger:
                    run_logger.set_round(0)
                try:
                    self._crew._execute_tasks([self._task_plan])
                except ValidationError as e:
                    if self._crew.verbose:
                        self._crew._logger.log(
                            "warning",
                            f"总指挥 plan JSON 解析失败，反馈后重试: {e}",
                            color="yellow",
                        )
                    handoff = _retry_plan_with_feedback(
                        self._crew.agents[0],
                        self._task_plan,
                        error_feedback=str(e),
                        target_school=target_school,
                        urls=inputs.get("urls", ""),
                    )
                    self._task_plan.output = _handoff_to_task_output(
                        handoff, self._task_plan
                    )

            for round_num in range(1, MAX_ROUNDS + 1):
                if run_logger:
                    run_logger.set_round(round_num)
                if self._crew.verbose:
                    self._crew._logger.log(
                        "info",
                        f"\n{'='*60}\n第 {round_num} 轮：操作手 -> 工程师 -> 内容分析师 -> 总指挥评估\n{'='*60}",
                        color="bold_blue",
                    )
                # 执行：操作手 -> 工程师 -> 内容分析师 -> 总指挥评估
                evaluation = None
                result = None
                try:
                    result = self._crew._execute_tasks(
                        [
                            self._task_navigate,
                            self._task_crawl,
                            self._task_analyze,
                            self._task_evaluate,
                        ]
                    )
                    eval_output = self._task_evaluate.output
                    if eval_output and eval_output.pydantic:
                        evaluation = eval_output.pydantic
                except ToolUseNotAllowedError as e:
                    if self._crew.verbose:
                        self._crew._logger.log(
                            "warning",
                            f"{e.agent_role} 多次返回工具调用格式，上报总指挥: {e}",
                            color="yellow",
                        )
                    evaluation = _report_tool_use_to_commander(
                        self._crew.agents[0],
                        self._task_plan,
                        self._task_navigate,
                        self._task_crawl,
                        self._task_analyze,
                        tool_use_error=e,
                        target_school=target_school,
                    )
                    result = self._crew._create_crew_output(
                        [
                            o
                            for o in (
                                self._task_plan.output,
                                self._task_navigate.output,
                                self._task_crawl.output,
                                self._task_analyze.output,
                            )
                            if o is not None
                        ]
                    )
                except ValidationError as e:
                    if self._crew.verbose:
                        self._crew._logger.log(
                            "warning",
                            f"评估解析失败，反馈总指挥重新评估: {e}",
                            color="yellow",
                        )
                    evaluation = _retry_evaluate_with_feedback(
                        self._crew.agents[0],
                        self._task_plan,
                        self._task_navigate,
                        self._task_crawl,
                        self._task_analyze,
                        error_feedback=str(e),
                        target_school=target_school,
                    )
                    result = self._crew._create_crew_output(
                        [
                            o
                            for o in (
                                self._task_plan.output,
                                self._task_navigate.output,
                                self._task_crawl.output,
                                self._task_analyze.output,
                            )
                            if o is not None
                        ]
                    )

                # 累积本轮分析师产出，用于最终汇总
                if self._task_analyze.output and self._task_analyze.output.raw:
                    all_rounds_analyst_outputs.append(
                        str(self._task_analyze.output.raw)
                    )

                if not evaluation:
                    _do_save_context(round_num, False, "", None)
                    return _finalize_result(
                        self._crew, result,
                        all_rounds_analyst_outputs, target_school,
                    )

                if evaluation.is_done:
                    _do_save_context(round_num, True, evaluation.final_summary, None)
                    return _finalize_result(
                        self._crew, result,
                        all_rounds_analyst_outputs, target_school,
                    )

                if not evaluation.next_handoff:
                    _do_save_context(round_num, False, "", None)
                    return _finalize_result(
                        self._crew, result,
                        all_rounds_analyst_outputs, target_school,
                    )

                # 注入下一轮指令，继续循环
                self._task_plan.output = _handoff_to_task_output(
                    evaluation.next_handoff, self._task_plan
                )
                # 清空本轮产出，下一轮将重新执行
                self._task_navigate.output = None
                self._task_crawl.output = None
                self._task_analyze.output = None

            outputs = [
                self._task_plan.output,
                self._task_navigate.output,
                self._task_crawl.output,
                self._task_analyze.output,
            ]
            last_eval = getattr(self._task_evaluate, "output", None)
            last_handoff = None
            if last_eval and last_eval.pydantic:
                last_handoff = last_eval.pydantic.next_handoff
            _do_save_context(MAX_ROUNDS, False, "", last_handoff)
            return _finalize_result(
                self._crew,
                self._crew._create_crew_output(
                    [o for o in outputs if o is not None]
                ),
                all_rounds_analyst_outputs,
                target_school,
            )
        finally:
            if run_logger:
                run_logger.end_run()
