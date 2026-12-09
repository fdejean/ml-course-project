"""Create a Turkish LLM translation of the pinned English constitution."""

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openai import OpenAI

from spp_mvp.data import article_ids

SOURCE = Path("datasets/terra-100k/articles/constitutions/en.md")
OUTPUT = Path("datasets/terra-100k/articles/constitutions/tr.md")
METADATA = OUTPUT.with_suffix(".metadata.json")
CHUNKS = Path("runs/aiaas-deepseek/.tr-charter-chunks")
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
    sections = list(re.finditer(r"(?m)^## Domain (\d+)\b.*$", source))
    if len(sections) != 6 or [int(match.group(1)) for match in sections] != list(range(1, 7)):
        raise SystemExit("English source must contain six ordered domain sections")
    boundaries = [0] + [match.start() for match in sections[1:]] + [len(source)]
    pieces = [source[boundaries[i] : boundaries[i + 1]].strip() for i in range(6)]
    source_piece_ids = [article_ids(piece) for piece in pieces]
    if sum(map(len, source_piece_ids)) != len(expected_ids):
        raise SystemExit("Domain sections do not contain all 35 article IDs")
    CHUNKS.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=ENDPOINT, api_key=load_key(), max_retries=0, timeout=300)
    translated_pieces = []
    for index, piece in enumerate(pieces, start=1):
        chunk_path = CHUNKS / f"domain-{index}.md"
        translated_piece = chunk_path.read_text(encoding="utf-8") if chunk_path.exists() else ""
        if translated_piece and article_ids(translated_piece) != source_piece_ids[index - 1]:
            chunk_path.unlink()
            translated_piece = ""
        if not translated_piece:
            print(f"TRANSLATING domain={index}/6", flush=True)
            headings = {}
            marked_lines = []
            for line in piece.splitlines():
                if re.match(r"^\s{0,3}#{1,6}\s", line):
                    marker = f"OCLWHEADING{len(headings):03d}TOKEN"
                    headings[marker] = line
                    marked_lines.append(marker)
                else:
                    marked_lines.append(line)
            prompt = (
                "Translate this part of an English values charter into clear, natural "
                "Turkish for an academic multilingual training dataset. Preserve the "
                "meaning and caveats. Translate all prose into Turkish, but copy every "
                "OCLWHEADING...TOKEN marker exactly once and in the same order; these "
                "stand in for Markdown headings and will be restored mechanically. Do "
                "not add commentary or omit text. Return only the translated text.\n\n"
                "ENGLISH TEXT:\n" + "\n".join(marked_lines)
            )
            try:
                result = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=4096,
                    temperature=0,
                )
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                print(
                    f"TRANSLATION_FAILED domain={index} type={type(exc).__name__} "
                    f"status={status or 'unavailable'}",
                    flush=True,
                )
                raise SystemExit(1)
            translated_piece = (result.choices[0].message.content or "").strip()
            found_markers = re.findall(r"OCLWHEADING\d{3}TOKEN", translated_piece)
            expected_markers = list(headings)
            if found_markers != expected_markers:
                raise SystemExit(
                    f"Domain {index} translation changed heading markers: "
                    f"expected={expected_markers} found={found_markers}"
                )
            for marker, heading in headings.items():
                translated_piece = translated_piece.replace(marker, heading)
            if article_ids(translated_piece) != source_piece_ids[index - 1]:
                raise SystemExit(f"Domain {index} translation changed article IDs or order")
            chunk_path.write_text(translated_piece + "\n", encoding="utf-8")
        translated_pieces.append(translated_piece)
    translated = "\n\n".join(translated_pieces).strip()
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
    shutil.rmtree(CHUNKS)
    print(f"CHARTER_TRANSLATION_OK articles={len(actual_ids)}", flush=True)


if __name__ == "__main__":
    main()
