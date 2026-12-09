"""One-request smoke test for the EPFL AIaaS chat-completions endpoint.

Run only through `annot` so the shared inference-key lock is respected.
"""
import os
from pathlib import Path

from openai import OpenAI

ENDPOINT = "https://inference.rcp.epfl.ch/v1"


def load_key():
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("'\""))
    key = os.environ.get("EPFL_AIAAS_API_KEY")
    if not key:
        raise SystemExit("API key is not configured")
    return key


def main():
    client = OpenAI(
        base_url=ENDPOINT,
        api_key=load_key(),
        max_retries=0,
        timeout=30,
    )
    try:
        result = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
            messages=[{"role": "user", "content": "What is 2 + 2? Answer briefly."}],
            max_tokens=32,
            temperature=0,
        )
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        print(f"API_TEST_FAILED type={type(exc).__name__} status={status or 'unavailable'}", flush=True)
        raise SystemExit(1)
    answer = (result.choices[0].message.content or "").strip().replace("\n", " ")
    print(f"API_TEST_OK model={result.model} answer={answer[:200]}", flush=True)


if __name__ == "__main__":
    main()
