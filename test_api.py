#!/usr/bin/env python
"""快速测试 LLM API 是否可用"""
from dotenv import load_dotenv

load_dotenv()


def test_openai_compatible(api_key: str, base_url: str, model: str) -> bool:
    """测试 OpenAI 兼容 API（PackyAPI、OpenAI 等）"""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url.rstrip("/"))
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            max_tokens=20,
        )
        text = r.choices[0].message.content
        print(f"  Response: {text}")
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


def test_anthropic(api_key: str, model: str, base_url: str | None = None) -> bool:
    """测试 Claude (Anthropic) API，支持 PackyAPI 等自定义 base_url"""
    import anthropic

    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url.rstrip("/")
    client = anthropic.Anthropic(**kwargs)
    try:
        r = client.messages.create(
            model=model.replace("anthropic/", ""),
            max_tokens=20,
            messages=[{"role": "user", "content": "Say hello in one word."}],
        )
        text = r.content[0].text
        print(f"  Response: {text}")
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


def main():
    from config import settings

    print("Testing LLM API...\n")

    if settings.packyapi_api_key and settings.packyapi_base_url:
        print(f"[PackyAPI] base_url={settings.packyapi_base_url}, model={settings.model}")
        # Claude 模型用 Anthropic 格式，GPT/Codex 用 OpenAI 格式
        if settings.model.lower().startswith("claude"):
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
        print(f"[Claude] model={settings.model}")
        ok = test_anthropic(settings.anthropic_api_key, settings.model, base_url=None)
    elif settings.openai_api_key:
        base = settings.openai_base_url or "https://api.openai.com/v1"
        print(f"[OpenAI] base_url={base}, model={settings.model}")
        ok = test_openai_compatible(
            settings.openai_api_key,
            base,
            settings.model,
        )
    else:
        print("No API configured. Set PACKYAPI_*, ANTHROPIC_*, or OPENAI_* in .env")
        return 1

    print("\n" + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    exit(main())
