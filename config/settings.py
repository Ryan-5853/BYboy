"""项目配置 - 支持通过环境变量或 .env 自定义"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM 配置（按优先级：PackyAPI > Claude > OpenAI）
    packyapi_api_key: str = ""
    packyapi_base_url: str = ""
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str | None = None
    model: str = "anthropic/claude-sonnet-4-5-20250929"

    # 多 Agent 分模型配置（未配置时用 model）
    # 总指挥、操作手、内容分析师：逻辑+上下文强（如 claude-opus-4）
    model_commander: str = "anthropic/claude-sonnet-4-5-20250929"
    model_operator: str = "anthropic/claude-sonnet-4-5-20250929"
    model_analyst: str = "anthropic/claude-sonnet-4-5-20250929"
    # 软件工程师：代码能力强
    model_engineer: str = "anthropic/claude-sonnet-4-5-20250929"

    # Firecrawl
    firecrawl_api_key: str = ""

    # E2B
    e2b_api_key: str = ""

    # Browserbase（操作手网页交互）
    browserbase_api_key: str = ""
    browserbase_project_id: str = ""

    # 调试：设为 true 时打印工具调用的 LLM 原始输出与参数
    debug_tool_calls: bool = False

    # 运行日志：记录每轮每个 LLM 的输入输出到本地文件，目录名
    run_log_dir: str = "logs"

    # 汇总数据库：多轮保研信息合并后的输出目录，空字符串表示不输出数据库
    output_db_dir: str = "output"

    # 运行上下文：保存目录，用于恢复运行与用户追问，空字符串表示不保存
    context_dir: str = "context"


settings = Settings()
