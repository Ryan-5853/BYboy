"""测试大模型驱动 Firecrawl 将网页清洗为 Markdown 并落盘。

用法（在仓库根目录执行）:
    python tests/web_clean/run_web_clean.py https://example.com
    python tests/web_clean/run_web_clean.py https://example.com -o tests/web_clean/output/custom.md
    # 仅 Firecrawl、不调用 LLM（LLM 403/欠费时排查用）:
    python tests/web_clean/run_web_clean.py --direct https://example.com

依赖: FIRECRAWL_API_KEY；Agent 模式还需 LLM。环境变量仅从本目录 tests/web_clean/.env 加载（示例见
tests/web_clean/.env.example）。LLM 由本文件内 _web_clean_llm 创建（不引用 crew/by_crew_v2）。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[2]
_WEB_CLEAN_DIR = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_web_clean_env = _WEB_CLEAN_DIR / ".env"
if not _web_clean_env.is_file():
    print(
        "提示: 未找到 tests/web_clean/.env，将仅从进程环境变量读取配置。"
        "请复制 tests/web_clean/.env.example 为 .env 并填写。",
        file=sys.stderr,
    )
load_dotenv(_web_clean_env)

from crewai import Agent, Crew, LLM, Process, Task  # noqa: E402

from crew.text_tool_executor import TextToolCrewAgentExecutor  # noqa: E402
from tools import firecrawl_scrape_tool  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "output"


def _web_clean_llm(temperature: float = 0.3) -> LLM:
    """本脚本专用 LLM：与 test_api.test_anthropic 一致，PackyAPI+Claude 传裸模型 id（去掉 anthropic/），
    避免 CrewAI 把带前缀的 model 原样发给 messages.create 导致代理 403。

    CrewAI 1.x 对不含「provider/」前缀的模型名会用内置表推断提供方；新模型 id（如 claude-sonnet-4-6）
    不在表中时会误走 OpenAI，故 Claude 路径必须显式传入 provider=anthropic。
    """
    from config import settings

    model = (getattr(settings, "model_operator", None) or settings.model or "").strip()
    if not model:
        raise RuntimeError("未配置 MODEL 或 MODEL_OPERATOR（tests/web_clean/.env）")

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
    """终端提示用：与 _web_clean_llm 传给 API 的模型 id 对齐（Packy+Claude 为裸 id）。"""
    from config import settings

    m = (getattr(settings, "model_operator", None) or settings.model or "").strip()
    if settings.packyapi_api_key and settings.packyapi_base_url and (
        m.lower().startswith("claude") or "claude" in m.lower()
    ):
        return m.removeprefix("anthropic/") if m.startswith("anthropic/") else m
    return m


def _default_md_path(url: str) -> Path:
    parsed = urlparse(url)
    host = (parsed.netloc or "page").replace(":", "_")
    short = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return OUT_DIR / f"{host}_{ts}_{short}.md"


def create_web_clean_crew() -> Crew:
    """单 Agent + Firecrawl 单页抓取，纯文本 JSON 工具调用（与 v2 操作手一致）。"""
    if firecrawl_scrape_tool is None:
        raise RuntimeError(
            "未配置 FIRECRAWL_API_KEY，无法使用 Firecrawl。请在 tests/web_clean/.env 中设置 FIRECRAWL_API_KEY。"
        )

    cleaner = Agent(
        role="网页清洗员",
        goal="按用户给定 URL 调用 Firecrawl 抓取页面，得到清洗后的 Markdown",
        backstory=(
            "你熟悉项目的纯文本工具协议：需要抓取时，只输出一行 JSON："
            '{"tool": "firecrawl_web_scrape_tool", "input": {"url": "https://完整地址"}}；'
            "也允许用 input.link 传 Base64 编码的 URL。"
            "拿到工具返回后，你的最终回答必须是工具返回的完整 Markdown 正文，不要删减或改写正文。"
        ),
        tools=[firecrawl_scrape_tool],
        llm=_web_clean_llm(),
        verbose=True,
        executor_class=TextToolCrewAgentExecutor,
    )

    task = Task(
        description=(
            "目标页面 URL：{target_url}\n\n"
            "步骤：\n"
            "1）输出 JSON 调用 firecrawl_web_scrape_tool，url 填上述完整地址（与 {target_url} 一致）。\n"
            "2）工具返回后，将你的最终回答设为【完整的】Firecrawl Markdown 结果；"
            "可在第一行单独写「来源: {target_url}」，随后空一行再接正文。"
        ),
        expected_output="Firecrawl 返回的完整 Markdown（可含首行来源标注）。",
        agent=cleaner,
    )

    return Crew(
        agents=[cleaner],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )


def _is_llm_forbidden(exc: BaseException) -> bool:
    """Anthropic 403 / 代理返回的权限错误（与 Firecrawl 无关）。"""
    try:
        from anthropic import PermissionDeniedError

        if isinstance(exc, PermissionDeniedError):
            return True
    except ImportError:
        pass
    s = str(exc)
    if "403" in s and (
        "bad_response_status_code" in s
        or "PermissionDenied" in type(exc).__name__
    ):
        return True
    return False


def _print_llm_forbidden_hint() -> None:
    from config import settings

    print(
        "\n【LLM 403】大模型接口拒绝访问（与 Firecrawl 无关）。请检查：\n"
        "  • PackyAPI + Claude：PACKYAPI_BASE_URL 不要带 /v1；密钥分组需支持 Claude（见 tests/web_clean/.env.example）。\n"
        "  • MODEL / MODEL_OPERATOR 是否与当前渠道、套餐一致。\n"
        "  • 仅验证网页清洗可先绕过 LLM：\n"
        f'    .\\.venv\\Scripts\\python.exe tests/web_clean/run_web_clean.py --direct "<你的URL>"\n'
        "  • 连通性：.\\.venv\\Scripts\\python.exe test_api.py 或 test_tools.py llm\n",
        file=sys.stderr,
    )
    if settings.packyapi_api_key and settings.packyapi_base_url:
        print(
            "  （当前已配置 PACKYAPI_*，若仍 403 多为 base URL、分组或模型名与渠道不匹配。）\n",
            file=sys.stderr,
        )


def _kickoff_text(result) -> str:
    raw = getattr(result, "raw", None)
    if isinstance(raw, str) and raw.strip():
        return raw
    outputs = getattr(result, "tasks_output", None) or []
    if outputs:
        last = outputs[-1]
        t = getattr(last, "raw", None) or getattr(last, "output", None) or str(last)
        if isinstance(t, str) and t.strip():
            return t
    return str(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent + Firecrawl 网页转 Markdown")
    parser.add_argument(
        "--direct",
        action="store_true",
        help="跳过 Agent，直接调用 Firecrawl 写 md（不依赖 LLM，用于排查 403 等）",
    )
    parser.add_argument("url", help="要抓取的 https?:// 地址")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="输出 .md 路径（默认写入 tests/web_clean/output/）",
    )
    args = parser.parse_args()
    url = args.url.strip()
    if not url.startswith(("http://", "https://")):
        parser.error("url 须以 http:// 或 https:// 开头")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = args.output.resolve() if args.output else _default_md_path(url)
    if out_path.is_dir():
        parser.error(f"--output 不能是目录: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.direct:
        if firecrawl_scrape_tool is None:
            raise SystemExit("未配置 FIRECRAWL_API_KEY，无法使用 --direct。请在 tests/web_clean/.env 中设置。")
        text = firecrawl_scrape_tool._run(url)
    else:
        print(
            f"[web_clean] LLM 模型（发往 API）: {_effective_model_label()}\n"
            "  （本脚本内 _web_clean_llm：Packy+Claude 使用裸 id，与 test_api.py 一致；"
            "配置见 tests/web_clean/.env）"
        )
        crew = create_web_clean_crew()
        try:
            result = crew.kickoff(inputs={"target_url": url})
        except BaseException as e:
            if _is_llm_forbidden(e):
                _print_llm_forbidden_hint()
                sys.exit(1)
            raise
        text = _kickoff_text(result)
    out_path.write_text(text, encoding="utf-8")
    print(f"已写入: {out_path}（约 {len(text)} 字符）")


if __name__ == "__main__":
    main()
