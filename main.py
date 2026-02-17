#!/usr/bin/env python
"""保研信息搜集 Agent 主入口"""
from dotenv import load_dotenv

load_dotenv()

# 调试模式：DEBUG_TOOL_CALLS=true 时打印 LLM 工具调用的原始输出
from config import settings
if getattr(settings, "debug_tool_calls", False):
    from debug.debug_tool_calls import enable as enable_debug
    enable_debug()

# 运行日志：必须在任何 Crew/executor 创建之前注册 LLM hooks，否则日志无法记录 input/output
if getattr(settings, "run_log_dir", None):
    from run_logging.run_logger import register_llm_hooks
    register_llm_hooks()


def run(
    use_v2: bool = True,
    resume_from: str | None = None,
    new_question: str | None = None,
):
    """运行保研信息搜集 Crew。

    Args:
        use_v2: 使用四 Agent 架构
        resume_from: 恢复运行的上下文文件路径（如 context/run_xxx.json）
        new_question: 恢复时用户的新要求或问题，总指挥读取上下文后据此继续
    """
    from crew import BYCrew, BYCrewV2

    runner = BYCrewV2() if use_v2 else BYCrew()

    inputs = {
        "target_school": "清华大学",
        "urls": "https://yz.tsinghua.edu.cn/",
    }

    result = runner.run(
        inputs=inputs,
        resume_from=resume_from,
        new_question=new_question,
        save_context=True,
    )
    print("\n" + "=" * 60 + "\n最终输出:\n" + "=" * 60)
    print(result)
    return result


if __name__ == "__main__":
    import sys

    # 支持恢复运行：
    #   python main.py                          # 新运行
    #   python main.py -r "请重点关注计算机系"   # 从最新上下文恢复
    #   python main.py context/run_xxx.json "请继续"  # 从指定上下文恢复
    if len(sys.argv) >= 2 and sys.argv[1] == "-r":
        from run_context import list_contexts

        ctxs = list_contexts()
        if not ctxs:
            print("无已保存的上下文，请先运行一次")
            sys.exit(1)
        q = sys.argv[2] if len(sys.argv) >= 3 else "请继续搜集"
        run(resume_from=str(ctxs[0]), new_question=q)
    elif len(sys.argv) >= 3:
        run(resume_from=sys.argv[1], new_question=sys.argv[2])
    elif len(sys.argv) == 2:
        run(resume_from=sys.argv[1], new_question="请继续搜集")
    else:
        run()
