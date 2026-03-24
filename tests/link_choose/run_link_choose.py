"""从 web_clean 产出的 Markdown 中分拣链接：导师主页（供下游分析）与下一轮 web_clean 目标。

用法（仓库根目录）:
    .\\.venv\\Scripts\\python.exe tests/link_choose/run_link_choose.py tests/web_clean/output/xxx.md
    .\\.venv\\Scripts\\python.exe tests/link_choose/run_link_choose.py xxx.md --school 东北大学 --college 机械工程与自动化学院

环境变量仅从 tests/link_choose/.env 加载（可复制 tests/web_clean/.env 或 .env.example）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parents[2]
_LINK_CHOOSE_DIR = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_env = _LINK_CHOOSE_DIR / ".env"
if not _env.is_file():
    print(
        "提示: 未找到 tests/link_choose/.env，将仅从进程环境变量读取。"
        "可复制 tests/web_clean/.env 或 tests/link_choose/.env.example。",
        file=sys.stderr,
    )
load_dotenv(_env)

from crewai import Agent, Crew, LLM, Process, Task  # noqa: E402

OUT_DIR = _LINK_CHOOSE_DIR / "output"
MAX_MARKDOWN_CHARS = 120_000


class FacultyProfileLink(BaseModel):
    """单条导师主页，供下游读取分析。"""

    url: str = Field(description="绝对 URL（http/https），相对链接需按来源页补全")
    school: str = Field(description="学校全称；未知则空字符串")
    college: str = Field(description="学院；未知则空字符串")
    department: str = Field(description="系/研究所/教研室；未知则空字符串")
    faculty_name: str = Field(description="导师姓名")


class NextCrawlTarget(BaseModel):
    """下一轮应对其执行 web_clean 的 URL（列表页、翻页、院系切换等）。"""

    url: str = Field(description="绝对 URL")
    reason: str = Field(
        description="分类原因，如：翻页、师资子栏目、教师名录、院系师资入口、分页下一页等"
    )


class LinkChooseResult(BaseModel):
    """链接分拣结果。"""

    faculty_profile_links: list[FacultyProfileLink] = Field(
        default_factory=list,
        description="指向具体某位导师个人介绍/详情页的链接，含学校学院系与姓名",
    )
    next_crawl_targets: list[NextCrawlTarget] = Field(
        default_factory=list,
        description="非个人主页、需继续爬取的列表或导航页（含翻页、不同系入口等），去重",
    )
    crawl_status: Literal["continue", "terminated"] = Field(
        description="continue：仍有 next_crawl_targets 待处理；terminated：本学院导师已穷尽且无后续列表入口"
    )
    termination_reason: str = Field(
        default="",
        description="crawl_status 为 terminated 时说明原因；continue 时可为空",
    )


def _link_choose_llm(temperature: float = 0.2) -> LLM:
    """与 tests/web_clean/run_web_clean.py 中逻辑一致；模型优先 MODEL_ANALYST。"""
    from config import settings

    model = (
        getattr(settings, "model_analyst", None)
        or getattr(settings, "model_operator", None)
        or settings.model
        or ""
    ).strip()
    if not model:
        raise RuntimeError("未配置 MODEL_ANALYST / MODEL_OPERATOR / MODEL（tests/link_choose/.env）")

    kwargs: dict = {"model": model, "temperature": temperature}

    if settings.packyapi_api_key and settings.packyapi_base_url:
        base_url = settings.packyapi_base_url.rstrip("/")
        if model.lower().startswith("claude") or "claude" in model.lower():
            os.environ["ANTHROPIC_API_KEY"] = settings.packyapi_api_key
            os.environ["ANTHROPIC_BASE_URL"] = base_url
            kwargs["model"] = (
                model.removeprefix("anthropic/")
                if model.startswith("anthropic/")
                else model
            )
            kwargs["provider"] = "anthropic"
            return LLM(**kwargs)
        kwargs["api_key"] = settings.packyapi_api_key
        kwargs["base_url"] = base_url
        kwargs["provider"] = "openai"
        return LLM(**kwargs)

    if settings.anthropic_api_key:
        kwargs["api_key"] = settings.anthropic_api_key
        kwargs["model"] = (
            model.removeprefix("anthropic/")
            if model.startswith("anthropic/")
            else model
        )
        kwargs["provider"] = "anthropic"
        return LLM(**kwargs)

    kwargs["api_key"] = settings.openai_api_key
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    kwargs["provider"] = "openai"
    return LLM(**kwargs)


def _effective_model_label() -> str:
    from config import settings

    m = (
        getattr(settings, "model_analyst", None)
        or getattr(settings, "model_operator", None)
        or settings.model
        or ""
    ).strip()
    if settings.packyapi_api_key and settings.packyapi_base_url and (
        m.lower().startswith("claude") or "claude" in m.lower()
    ):
        return m.removeprefix("anthropic/") if m.startswith("anthropic/") else m
    return m


def _parse_source_line(markdown: str) -> tuple[str, str]:
    """若首行为「来源: URL」，拆出来；返回 (source_url, 正文)。"""
    if markdown.startswith("来源:"):
        first, _, rest = markdown.partition("\n")
        return first.replace("来源:", "", 1).strip(), rest.lstrip("\n")
    if markdown.startswith("来源："):
        first, _, rest = markdown.partition("\n")
        return first.replace("来源：", "", 1).strip(), rest.lstrip("\n")
    return "", markdown


def _load_markdown(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    source_url, body = _parse_source_line(text)
    truncated = False
    if len(body) > MAX_MARKDOWN_CHARS:
        body = body[:MAX_MARKDOWN_CHARS]
        truncated = True
    return source_url, body + ("\n\n[系统提示: 正文已截断，仅保留前 %d 字符]\n" % MAX_MARKDOWN_CHARS if truncated else "")


def create_link_choose_crew() -> Crew:
    """单 Agent，结构化输出；无工具（不走 TextTool 协议）。"""
    analyst = Agent(
        role="链接分拣员",
        goal="从师资/学院列表类 Markdown 中拆分导师个人主页与下一轮列表爬取目标",
        backstory=(
            "你熟悉中国高校官网结构：个人主页多为详情页（锚文本为人名、URL 常含 page.htm、"
            "info、teacher 等）；栏目页、翻页、教师名录、分系所入口应作为下一轮 web_clean 目标。"
            "不要把导航栏「学院概况」等与当前师资采集无关的链接塞进 next，除非用户上下文表明需要。"
        ),
        tools=[],
        llm=_link_choose_llm(),
        verbose=True,
    )

    task = Task(
        description=(
            "你收到上一阶段 **web_clean** 得到的 Markdown（列表或导航页）。请解析其中所有可点击链接"
            "（Markdown 与裸 URL），完成分类。\n\n"
            "【页面来源 URL】{source_url}\n"
            "【用户提供的组织上下文】\n"
            "- 学校：{school}\n"
            "- 学院：{college}\n"
            "- 系/研究所：{department}\n"
            "（若某项为「未提供」或空，请结合正文与来源 URL 合理推断，推断不出则填空字符串。）\n\n"
            "【正文 Markdown】\n"
            "{page_markdown}\n\n"
            "【输出规则】\n"
            "1) faculty_profile_links：仅收录**单个导师**的个人介绍/详情页链接；每条必须含 faculty_name，"
            "并尽量填写 school、college、department（可与上下文一致）。\n"
            "2) next_crawl_targets：收录**仍需 web_clean 的列表或入口**——例如：翻页（下一页、page=）、"
            "「教师名录」「博士生导师」「硕士生导师」等子列表、不同系/研究所的师资入口；"
            "每条附 reason。相对 URL 一律按来源页补成绝对 URL。\n"
            "3) crawl_status：若仍存在未覆盖的列表/翻页/子栏目需继续爬，填 continue；若本页已能判断"
            "**本学院（或给定上下文中）全部导师个人页已列出且无更多列表入口**，填 terminated，"
            "并在 termination_reason 简要说明。\n"
            "4) 去重；不要编造不存在的 URL。\n"
            "5) 必须严格输出为任务要求的结构化格式（pydantic）。"
        ),
        expected_output="符合 LinkChooseResult 结构的 JSON 语义：导师链接列表、下一轮目标、状态与终止原因。",
        agent=analyst,
        output_pydantic=LinkChooseResult,
    )

    return Crew(
        agents=[analyst],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )


def _extract_result(raw_crew_output) -> LinkChooseResult:
    outputs = getattr(raw_crew_output, "tasks_output", None) or []
    for t in outputs:
        p = getattr(t, "pydantic", None)
        if isinstance(p, LinkChooseResult):
            return p
        if p is not None and hasattr(p, "model_dump"):
            try:
                return LinkChooseResult.model_validate(p.model_dump())
            except Exception:
                pass

    text_parts: list[str] = []
    for t in outputs:
        for attr in ("raw", "output", "result"):
            v = getattr(t, attr, None)
            if isinstance(v, str) and v.strip():
                text_parts.append(v)
    blob = "\n".join(text_parts) or str(raw_crew_output)

    for pattern in (
        r"```(?:json)?\s*(\{[\s\S]*?\})\s*```",
        r"(\{[\s\S]*\"crawl_status\"[\s\S]*\})",
    ):
        m = re.search(pattern, blob)
        if m:
            try:
                return LinkChooseResult.model_validate_json(m.group(1))
            except Exception:
                continue
    raise RuntimeError(
        "无法解析 LinkChooseResult。请确认模型支持 Task output_pydantic，或查看 Crew 终端原始输出。"
    )


def _is_llm_forbidden(exc: BaseException) -> bool:
    try:
        from anthropic import PermissionDeniedError

        if isinstance(exc, PermissionDeniedError):
            return True
    except ImportError:
        pass
    s = str(exc)
    return "403" in s and (
        "bad_response_status_code" in s or "PermissionDenied" in type(exc).__name__
    )


def _print_llm_forbidden_hint() -> None:
    print(
        "\n【LLM 403】请检查 tests/link_choose/.env 中 PACKYAPI_* / MODEL_*。\n",
        file=sys.stderr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="链接分拣 Agent（web_clean 下游）")
    parser.add_argument(
        "md_path",
        type=Path,
        help="web_clean 生成的 .md 文件路径",
    )
    parser.add_argument("--school", default="", help="学校（可选，辅助填字段）")
    parser.add_argument("--college", default="", help="学院（可选）")
    parser.add_argument("--department", default="", help="系/研究所（可选）")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="输出 JSON 路径（默认 tests/link_choose/output/）",
    )
    args = parser.parse_args()

    md_path = args.md_path.resolve()
    if not md_path.is_file():
        raise SystemExit(f"文件不存在: {md_path}")

    source_url, page_md = _load_markdown(md_path)
    school = args.school or "（未提供，请从正文推断）"
    college = args.college or "（未提供，请从正文推断）"
    department = args.department or "（未提供，请从正文推断）"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = args.output
    if out_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = OUT_DIR / f"{md_path.stem}_link_choose_{ts}.json"
    else:
        out_path = out_path.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[link_choose] LLM: {_effective_model_label()} | 来源: {source_url or '(无)'} | md: {md_path.name}"
    )

    crew = create_link_choose_crew()
    try:
        result = crew.kickoff(
            inputs={
                "source_url": source_url or "未知",
                "school": school,
                "college": college,
                "department": department,
                "page_markdown": page_md,
            }
        )
    except BaseException as e:
        if _is_llm_forbidden(e):
            _print_llm_forbidden_hint()
            sys.exit(1)
        raise

    parsed = _extract_result(result)
    out_path.write_text(
        json.dumps(parsed.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"已写入: {out_path}\n"
        f"  crawl_status={parsed.crawl_status} | "
        f"导师链接 {len(parsed.faculty_profile_links)} 条 | "
        f"下一轮目标 {len(parsed.next_crawl_targets)} 条"
    )
    if parsed.crawl_status == "terminated" and parsed.termination_reason:
        print(f"  终止说明: {parsed.termination_reason}")


if __name__ == "__main__":
    main()
