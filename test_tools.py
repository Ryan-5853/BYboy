"""工具链测试脚本 - 验证各 Agent 所需工具是否可用

用法（请在仓库根目录使用虚拟环境里的 Python）:
    .\\.venv\\Scripts\\python.exe test_tools.py              # 运行全部测试
    .\\.venv\\Scripts\\python.exe test_tools.py llm          # 仅测 LLM 连通性
    .\\.venv\\Scripts\\python.exe test_tools.py firecrawl    # 仅测 Firecrawl
    …
"""
import sys
from typing import Callable

from dotenv import load_dotenv

load_dotenv()

try:
    import pydantic_settings  # noqa: F401 — config.settings 依赖，用于判断是否用了 .venv
except ImportError:
    print(
        "[错误] 当前解释器缺少项目依赖（例如 pydantic-settings），通常是因为用了系统 python 而非 .venv。\n"
        "请在仓库根目录执行：\n"
        "  .\\.venv\\Scripts\\python.exe test_tools.py llm\n"
        "若尚未安装依赖：\n"
        "  .\\.venv\\Scripts\\pip install -r requirements.txt\n",
        file=sys.stderr,
    )
    raise SystemExit(1)

# 测试用 URL
TEST_URL = "https://www.example.com"


def _ok(msg: str) -> None:
    print(f"  [OK] {msg}")


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def test_e2b() -> bool:
    """测试 E2B 代码执行（软件工程师、操作手、内容分析师共用）"""
    print("\n[E2B 代码执行]")
    try:
        from tools import e2b_code_executor_tool
        result = e2b_code_executor_tool._run("print('hello'); 1+1")
        if "hello" in result and ("2" in result or "result:" in result):
            _ok("E2B 执行成功")
            return True
        _fail(f"输出异常: {result[:200]}")
        return False
    except Exception as e:
        _fail(f"E2B 失败: {e}")
        return False


def test_firecrawl_scrape() -> bool:
    """测试 Firecrawl 单页抓取（操作手）"""
    print("\n[Firecrawl 单页抓取]")
    try:
        from tools import firecrawl_scrape_tool
        if firecrawl_scrape_tool is None:
            _fail("未配置 FIRECRAWL_API_KEY，跳过")
            return False
        result = firecrawl_scrape_tool._run(TEST_URL)
        # Firecrawl 返回 Document 对象，含 markdown 等属性
        content = getattr(result, "markdown", None) or getattr(result, "html", None) or str(result)
        if isinstance(content, str) and len(content) > 50:
            _ok(f"Firecrawl scrape 成功，约 {len(content)} 字符")
            return True
        _fail(f"输出过短或为空: {str(content)[:100] if content else 'None'}")
        return False
    except Exception as e:
        _fail(f"Firecrawl scrape 失败: {e}")
        return False


def test_firecrawl_crawl() -> bool:
    """测试 Firecrawl 整站爬取（操作手）- 仅做轻量测试"""
    print("\n[Firecrawl 整站爬取]")
    try:
        from tools import firecrawl_crawl_tool
        if firecrawl_crawl_tool is None:
            _fail("未配置 FIRECRAWL_API_KEY，跳过")
            return False
        # crawl 耗时长，仅验证工具可调用
        _ok("Firecrawl crawl 工具已加载（完整爬取耗时长，此处仅验证可用）")
        return True
    except Exception as e:
        _fail(f"Firecrawl crawl 失败: {e}")
        return False


def test_web_load() -> bool:
    """测试 web_load_tool（操作手）- Playwright 或 Requests 回退"""
    print("\n[web_load 网页加载]")
    try:
        from tools import web_load_tool
        name = getattr(web_load_tool, "name", "unknown")
        result = web_load_tool._run(TEST_URL)
        if result and ("Example" in result or "example" in result.lower()):
            _ok(f"{name} 成功，约 {len(result)} 字符")
            return True
        if "失败" in result or "错误" in result or "Error" in result:
            _fail(f"加载失败: {result[:150]}")
            return False
        _ok(f"{name} 返回内容，约 {len(result)} 字符")
        return True
    except Exception as e:
        _fail(f"web_load 失败: {e}")
        return False


def test_requests_scrape() -> bool:
    """测试 Requests 静态抓取（web_load 回退方案）"""
    print("\n[Requests 静态抓取]")
    try:
        from tools import requests_scrape_tool
        result = requests_scrape_tool._run(TEST_URL)
        if result and ("Example" in result or "example" in result.lower()):
            _ok(f"Requests 抓取成功，约 {len(result)} 字符")
            return True
        _fail(f"输出异常: {result[:150] if result else 'None'}")
        return False
    except Exception as e:
        _fail(f"Requests 抓取失败: {e}")
        return False


def test_llm() -> bool:
    """测试 LLM API 连通性（所有 Agent 依赖）"""
    print("\n[LLM API]")
    try:
        from config import settings

        if settings.packyapi_api_key and settings.packyapi_base_url:
            from test_api import test_anthropic, test_openai_compatible
            if settings.model.lower().startswith("claude") or "claude" in settings.model.lower():
                ok = test_anthropic(
                    settings.packyapi_api_key,
                    settings.model,
                    base_url=settings.packyapi_base_url,
                )
            else:
                ok = test_openai_compatible(
                    settings.packyapi_api_key,
                    settings.packyapi_base_url,
                    settings.model,
                )
        elif settings.anthropic_api_key:
            from test_api import test_anthropic
            ok = test_anthropic(settings.anthropic_api_key, settings.model, base_url=None)
        elif settings.openai_api_key:
            from test_api import test_openai_compatible
            base = settings.openai_base_url or "https://api.openai.com/v1"
            ok = test_openai_compatible(
                settings.openai_api_key, base, settings.model
            )
        else:
            _fail("未配置任何 LLM API Key (PACKYAPI_*, ANTHROPIC_*, OPENAI_*)")
            return False
        if ok:
            _ok(f"LLM 连通成功，模型: {settings.model}")
        return ok
    except Exception as e:
        _fail(f"LLM 失败: {e}")
        return False


def print_agent_tool_summary() -> None:
    """打印各 Agent 工具链概览"""
    print("\n" + "=" * 60)
    print("Agent 工具链概览 (V2 四 Agent)")
    print("=" * 60)
    print("""
  总指挥 (commander)     : 无工具，仅 LLM，协调任务
  软件工程师 (engineer)  : [e2b_code_executor_tool]
  操作手 (operator)      : [firecrawl_scrape, firecrawl_crawl, web_load, e2b_code_executor]
  内容分析师 (analyst)   : [e2b_code_executor_tool]

  web_load 回退顺序: Browserbase > Playwright > Requests
""")
    print("=" * 60)


def main() -> None:
    print_agent_tool_summary()

    tests: list[tuple[str, Callable[[], bool]]] = [
        ("llm", test_llm),
        ("e2b", test_e2b),
        ("firecrawl", lambda: test_firecrawl_scrape() and test_firecrawl_crawl()),
        ("web_load", test_web_load),
        ("requests", test_requests_scrape),
    ]

    args = [a.lower() for a in sys.argv[1:]] if len(sys.argv) > 1 else []
    if args:
        tests = [(n, f) for n, f in tests if n in args]

    results: list[tuple[str, bool]] = []
    for name, fn in tests:
        try:
            ok = fn()
            results.append((name, ok))
        except Exception as e:
            _fail(f"{name} 异常: {e}")
            results.append((name, False))

    print("\n" + "-" * 40)
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    print(f"结果: {passed}/{total} 通过")
    for name, ok in results:
        print(f"  {name}: {'[OK]' if ok else '[FAIL]'}")


if __name__ == "__main__":
    main()
