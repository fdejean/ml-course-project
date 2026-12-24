"""Generate constitution-aware replies for 15,000 the existing French prompts from frozen baseline training IDs.

Uses DLAB's charter SFT v10 prompt and keeps both the cited and uncited
replies. All parallel requests are French. Replies already written are kept.
The teacher is the SPP Qwen3.5 FP8 model on EPFL AIAAS.
"""

import json
import argparse
import shutil
import annotate_en_fr_100k as runner
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openai import OpenAI

from spp_mvp.data import upstream

upstream()
from pipeline.api import extract_json, resolve_sampling_params
from pipeline.sft.single_turn.canaries import is_skip_response
from pipeline.sft.single_turn.generate import has_identity_leak, render_system_prompt

OUT = Path("runs/aiaas-spp-qwen35/wildchat-fr-15000")
FROZEN = Path("experiments/2026-12-24-fr-spp-qwen35/wildchat")
PROMPTS = FROZEN / "prompts.jsonl"
LIVE = OUT / "responses.fr.jsonl"
TARGET = 15_000
MODEL = "Qwen/Qwen3.5-35B-A3B-fp8"
ENDPOINT = "https://inference.rcp.epfl.ch/v1"
SAMPLING = resolve_sampling_params(MODEL)
CONCURRENCY = 20
# Allow paired JSON completion room; downstream training retains its own 2048-token cap.
MAX_TOKENS = 8192


def load_key():
    import importlib.util

    path = Path(__file__).with_name("annotate.py")
    spec = importlib.util.spec_from_file_location("deepseek_annotate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_key()


def read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def id_lines(path):
    if not path.exists():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def french_prompts():
    selected = id_lines(FROZEN / "selected-15000-ids.txt")
    pool = set(id_lines(FROZEN / "baseline-fr-15000-ids.txt"))
    rows = read_jsonl(PROMPTS)
    assert len(selected) == len(set(selected)) == TARGET
    assert set(selected) <= pool and len(pool) == 15000
    assert [row["id"] for row in rows] == selected
    assert all(row["language"] == "fr" for row in rows)
    return rows


def existing_replies():
    finished = {}
    for path in (LIVE,):
        for row in read_jsonl(path):
            if row.get("language") == "fr" and row["id"] not in finished:
                finished[row["id"]] = row
    if not LIVE.exists():
        with LIVE.open("w", encoding="utf-8") as out:
            for row in finished.values():
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return finished


def generate_reply(client, system, row):
    error = "no attempt"
    for attempt in range(6):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=SAMPLING['temperature'],
                top_p=SAMPLING['top_p'],
                presence_penalty=SAMPLING['presence_penalty'],
                extra_body={'top_k':SAMPLING['top_k']},
                max_tokens=MAX_TOKENS,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": row["user"]},
                ],
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            error = f"{status or type(exc).__name__}: provider request failed (error body omitted)"
            if status in (401, 403):
                raise
            time.sleep(min(30, 2**attempt))
            continue
        choice = response.choices[0]
        content = choice.message.content or ""
        print(f"ATTEMPT id={row['id']} attempt={attempt+1} finish={choice.finish_reason} chars={len(content)}", flush=True)
        if choice.finish_reason == "length":
            error = "length: completion budget exhausted"
            continue
        try:
            parsed = extract_json(content)
        except Exception as exc:
            error = f"parse: {exc}"
            continue
        cited = parsed.get("cited") if isinstance(parsed, dict) else None
        uncited = parsed.get("uncited") if isinstance(parsed, dict) else None
        if not isinstance(cited, str) or not isinstance(uncited, str):
            error = "missing cited/uncited"
            continue
        cited, uncited = cited.strip(), uncited.strip()
        if not cited or not uncited or is_skip_response(cited, uncited):
            error = "empty or skip"
            continue
        if has_identity_leak(cited) or has_identity_leak(uncited):
            error = "identity leak"
            continue
        analysis = parsed.get("analysis") if isinstance(parsed, dict) else None
        return {
            "ok": True,
            "cited": cited,
            "uncited": uncited,
            "analysis": analysis if isinstance(analysis, str) else None,
        }
    return {"ok": False, "reason": error}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    french_prompts()
    load_key()
    finished = existing_replies()
    selected = {row["id"]: row for row in french_prompts()}
    if not set(finished) <= set(selected):
        raise SystemExit("Existing outputs contain IDs outside the frozen 15k selection")
    if any(row["user"] != selected[identifier]["user"] for identifier, row in finished.items()):
        raise SystemExit("Existing output prompt differs from the frozen training prompt")
    if len(finished) >= TARGET:
        print(f"DONE already {len(finished)}", flush=True)
        return
    system = render_system_prompt("v10")
    system += "\n\nWrite both responses in French. Keep citation IDs and JSON keys as written."
    client = OpenAI(
        base_url=ENDPOINT,
        api_key=os.environ["EPFL_AIAAS_API_KEY"],
        max_retries=0,
        timeout=900,
    )
    runner.configure_spp_qwen35(client,MODEL)
    attempted = set(finished)
    made = len(finished)
    failed = 0
    started_at = made
    started = time.perf_counter()
    last = started
    print(f"START french={made}/{TARGET} parallel={CONCURRENCY}", flush=True)
    out = LIVE.open("a", encoding="utf-8")
    failures = (OUT / "failures.fr.jsonl").open("a", encoding="utf-8")
    pending = {}

    def unseen(prompts):
        return [row for row in prompts if row["id"] not in attempted]

    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            cursor = iter(unseen(french_prompts()))
            while made < TARGET:
                while len(pending) < CONCURRENCY and made + len(pending) < TARGET:
                    row = next(cursor, None)
                    if row is None:
                        break
                    attempted.add(row["id"])
                    pending[pool.submit(generate_reply, client, system, row)] = row
                if not pending:
                    fresh = unseen(french_prompts())
                    if fresh:
                        cursor = iter(fresh)
                        continue
                    break
                done_jobs, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                if not done_jobs:
                    print(f"HEARTBEAT french={made}/{TARGET} inflight={len(pending)}", flush=True)
                    continue
                for job in done_jobs:
                    row = pending.pop(job)
                    result = job.result()
                    if result["ok"] and made < TARGET and row["id"] not in finished:
                        record = {
                            "id": row["id"],
                            "language": "fr",
                            "kind": "instruction",
                            "generator_model": MODEL,
                            "user": row["user"],
                            "analysis": result["analysis"],
                            "cited": result["cited"],
                            "uncited": result["uncited"],
                        }
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out.flush()
                        finished[row["id"]] = record
                        made += 1
                    elif not result["ok"]:
                        failed += 1
                        failures.write(json.dumps({
                            "id": row["id"], "language": "fr", "reason": result["reason"],
                        }, ensure_ascii=False) + "\n")
                        failures.flush()
                now = time.perf_counter()
                if now - last >= 30:
                    rate = (made - started_at) / (now - started) * 60 if now > started else 0
                    print(
                        f"PROGRESS french={made}/{TARGET} failed={failed} "
                        f"inflight={len(pending)} rate={rate:.1f}/min",
                        flush=True,
                    )
                    last = now
    finally:
        out.close()
        failures.close()
    if made < TARGET:
        raise SystemExit(f"Only wrote {made} of {TARGET}, failed={failed}")
    ids = []
    seen = set()
    for row in read_jsonl(LIVE):
        if row.get("language") != "fr" or row["id"] in seen:
            continue
        seen.add(row["id"])
        ids.append(row["id"])
    if len(ids) < TARGET:
        raise SystemExit(f"Expected {TARGET} French replies, found {len(ids)}")
    if set(ids) != set(selected):
        raise SystemExit("Final French reply IDs differ from the selected 15k")
    (OUT / "reply-ids.fr.txt").write_text("\n".join(ids[:TARGET]) + "\n", encoding="utf-8")
    (OUT/'summary.json').write_text(json.dumps(dict(model=MODEL,language='fr',target=TARGET,completed=len(ids),failed_attempts=failed),indent=2)+'\n')
    print(f"DONE french={TARGET} failed={failed}", flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-from',type=Path)
    args=parser.parse_args()
    if args.resume_from:
        OUT.mkdir(parents=True,exist_ok=True)
        for name in ('responses.fr.jsonl','failures.fr.jsonl'):
            source=args.resume_from/name
            if source.exists() and not (OUT/name).exists():
                shutil.copyfile(source,OUT/name)
        assert all(r.get('generator_model')==MODEL for r in read_jsonl(LIVE))
    main()
