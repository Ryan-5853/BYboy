"""上下文存储 - 保存与加载"""
import json
from pathlib import Path

from run_context.models import RunContext


def _context_dir() -> Path:
    from config import settings

    d = getattr(settings, "context_dir", "context")
    return Path(d)


def save_context(ctx: RunContext, filename: str | None = None) -> Path:
    """保存上下文到 JSON 文件"""
    d = _context_dir()
    d.mkdir(parents=True, exist_ok=True)
    name = filename or f"run_{ctx.run_id}.json"
    path = d / name
    path.write_text(json.dumps(ctx.model_dump(), ensure_ascii=False), encoding="utf-8")
    return path


def load_context(path: str | Path) -> RunContext:
    """从文件加载上下文"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"上下文文件不存在: {path}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return RunContext.model_validate(data)


def list_contexts() -> list[Path]:
    """列出所有已保存的上下文文件"""
    d = _context_dir()
    if not d.exists():
        return []
    return sorted(d.glob("run_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
