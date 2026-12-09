"""Create a Turkish LLM translation of the pinned English constitution."""

import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openai import OpenAI

from spp_mvp.data import article_ids

SOURCE = Path("datasets/terra-100k/articles/constitutions/en.md")
OUTPUT = Path("datasets/terra-100k/articles/constitutions/tr.md")
METADATA = OUTPUT.with_suffix(".metadata.json")
ENDPOINT = "https://inference.rcp.epfl.ch/v1"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"


def load_key():
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("'\""))
    key = os.environ.get("EPFL_AIAAS_API_KEY")
    if not key:
        raise SystemExit("EPFL AIaaS key is not configured")
    return key


def main():
    source = SOURCE.read_text(encoding="utf-8")
    expected_ids = article_ids(source)
    if len(expected_ids) != 35 or len(set(expected_ids)) != 35:
        raise SystemExit("English source must contain 35 unique article IDs")
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite existing charter: {OUTPUT}")
    client = OpenAI(base_url=ENDPOINT, api_key=load_key(), max_retries=0, timeout=120)
    prompt = (
        "Translate the English charter below into clear, natural Turkish for use in an "
        "academic multilingual training dataset. Preserve its meaning, caveats, and "
        "Markdown structure. Keep every article heading number and ID exactly as "
        "written (for example, ### 1.1), translate heading titles and prose into Turkish, "
        "and do not add commentary or omit any text. Return only the translated Markdown.\n\n"
        "ENGLISH CHARTER:\n" + source
    )
    try:
        result = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=8192,
            temperature=0,
        )
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        print(f"TRANSLATION_FAILED type={type(exc).__name__} status={status or 'unavailable'}", flush=True)
        raise SystemExit(1)
    translated = (result.choices[0].message.content or "").strip()
    actual_ids = article_ids(translated)
    if actual_ids != expected_ids:
        raise SystemExit(
            f"Translation article headings do not match: expected={len(expected_ids)} "
            f"found={len(actual_ids)}"
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(translated + "\n", encoding="utf-8")
    METADATA.write_text(
        json.dumps(
            {
                "source": str(SOURCE),
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "translation_model": MODEL,
                "endpoint": ENDPOINT,
                "article_count": len(actual_ids),
                "output_sha256": hashlib.sha256((translated + "\n").encode()).hexdigest(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"CHARTER_TRANSLATION_OK articles={len(actual_ids)}", flush=True)


if __name__ == "__main__":
    main()
