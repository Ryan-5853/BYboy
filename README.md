# BYboy - 保研信息搜集 Agent

基于 CrewAI 构建的保研信息搜集全流程 Agent，支持网页抓取、信息整理与代码执行。

## 技术栈

- **CrewAI**：多智能体编排框架
- **E2B**：代码执行沙箱（运行 Agent 生成的 Python 代码）
- **Firecrawl**：网页抓取与 Markdown 转译（供 LLM 理解）
- **LLM**：支持 OpenAI 兼容 API，可接入自有模型

## 项目结构

```
BYboy/
├── config/           # 配置
│   └── settings.py   # 环境变量与 LLM 配置
├── crew/             # Crew 定义
│   └── by_crew.py    # 保研信息搜集 Agents 与 Tasks
├── tools/            # 自定义工具
│   ├── e2b_tool.py   # E2B 代码执行
│   └── __init__.py   # Firecrawl + E2B 工具导出
├── main.py           # 主入口
├── requirements.txt
├── .env.example
└── README.md
```

## 快速开始

### 1. 创建虚拟环境并安装依赖

```powershell
# 方式一：使用脚本
.\setup_venv.ps1

# 方式二：手动
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env` 并填写：

```bash
# LLM - PackyAPI（详见仓库根目录 .env.example）：
# Claude 模型：Anthropic 格式，base 不要带 /v1，令牌需选支持 Claude 的分组
# PACKYAPI_API_KEY=sk-...
# PACKYAPI_BASE_URL=https://www.packyapi.com
# MODEL=claude-sonnet-4-5-20250929
# GPT 兼容模型：base 需含 /v1
# PACKYAPI_BASE_URL=https://www.packyapi.com/v1
# MODEL=gpt-4o

# 官方 Claude：ANTHROPIC_API_KEY=sk-ant-xxx，MODEL=anthropic/claude-3-5-sonnet-20241022

# Firecrawl（https://firecrawl.dev）
FIRECRAWL_API_KEY=fc-your-key

# E2B（https://e2b.dev）
E2B_API_KEY=your-e2b-key
```

### 3. 逐个测试工具链路

```powershell
python test_tools.py              # 运行全部
python test_tools.py llm          # 仅 LLM
python test_tools.py e2b          # 仅 E2B
python test_tools.py firecrawl    # 仅 Firecrawl
python test_tools.py web_load     # 仅 web_load（Playwright/Requests）
python test_tools.py requests     # 仅 Requests 静态抓取
```

### 4. 运行主流程

```powershell
# 激活虚拟环境后运行
.\.venv\Scripts\Activate.ps1
python main.py
python test_api.py

# 或使用 run 脚本（无需手动激活）
.\run.ps1 main.py
.\run.ps1 test_api.py
.\run.ps1 test_tools.py
```

## 工作流程

### V1（双 Agent）
1. **信息搜集员**：使用 Firecrawl 抓取目标高校招生页面
2. **分析整理员**：从网页内容中提取结构化信息

### V2（四 Agent 架构，默认）
1. **总指挥**：协调全流程，制定执行计划（逻辑+上下文强模型）
2. **操作手**：Playwright/Browserbase 加载网页、Firecrawl 清洗、调用爬虫（逻辑+上下文强模型）
3. **软件工程师**：编写爬虫/脚本，E2B 执行（代码能力强模型）
4. **内容分析师**：提取、查证、写入最终报告（逻辑+上下文强模型）

## 自定义 LLM

- **PackyAPI**：Claude 用 `PACKYAPI_BASE_URL=https://www.packyapi.com`（无 /v1），GPT/Codex 用 `.../v1`
- **多 Agent 分模型**：`MODEL_COMMANDER`、`MODEL_OPERATOR`、`MODEL_ANALYST`、`MODEL_ENGINEER`（未配置时用 `MODEL`）
- **Claude**：设置 `ANTHROPIC_API_KEY` 和 `MODEL=anthropic/claude-3-5-sonnet-20241022`
- **OpenAI 兼容**：设置 `OPENAI_API_KEY`、`OPENAI_BASE_URL`（可选），可接入 DeepSeek、通义千问等

## 常见问题

### Playwright 安装失败（ECONNRESET）

`playwright install chromium` 从国际 CDN 下载时出现 `Error: read ECONNRESET`，通常由国内网络不稳定导致。

**解决方案：**

1. **使用国内镜像（推荐）**：
   ```powershell
   .\scripts\install_playwright_mirror.ps1
   ```
   或手动设置环境变量后安装：
   ```powershell
   $env:PLAYWRIGHT_CHROMIUM_DOWNLOAD_HOST = "https://registry.npmmirror.com/-/binary/chrome-for-testing"
   python -m playwright install chromium
   ```

2. **使用代理**：若有 HTTP/HTTPS 代理，设置 `HTTPS_PROXY` 后再执行 `playwright install chromium`。

3. **跳过 Playwright**：项目已内置 Requests 静态抓取作为备选。当 Playwright 不可用时，`web_load_tool` 会自动回退到 `requests_scrape_tool`，仍可抓取静态 HTML 页面。

---

## 改进建议

1. **搜索能力**：可增加 SerperDevTool 或类似搜索工具，用于发现招生页面 URL
2. **任务细化**：将「夏令营」「预推免」「九推」拆成独立任务，便于并行
3. **输出持久化**：将结构化结果写入 JSON/数据库，便于后续查询
4. **异步执行**：对大批量 URL 使用 `crew.kickoff_async()` 提升效率
