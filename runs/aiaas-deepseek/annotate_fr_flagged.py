"""Generate reflections for all existing French unsafe IDs only."""

import importlib.util
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from huggingface_hub import HfFileSystem, hf_hub_download
from openai import OpenAI
from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer

from spp_mvp.data import token_boundary, upstream
from spp_mvp.safety import DATASETS, parquet_files, sample_documents

upstream()
from pipeline.tokenizer import _sample_tok_idx

ROOT = Path("datasets/terra-100k/articles")
OUT = Path("runs/aiaas-deepseek/fr-flagged-unsafe-52291")
TARGET = 52_291
UNSAFE_TARGET = TARGET
SAFE_TARGET = 0
TEXT_BUFFER = 0
INSERTION_CAP = 1024
SEED = 42
MODEL_REPO = "swiss-ai/Apertus-v1.1-0.5B"
MODEL_REV = "1b7276176e564fc0cc7d7c3b991a8d653c8b8792"


def load_annotate():
    path = Path(__file__).with_name("annotate.py")
    spec = importlib.util.spec_from_file_location("deepseek_annotate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def french_done():
    wanted = set(Path("runs/safety/fr-flagged-0.8.unsafe-ids.txt").read_text().splitlines())
    done = set()
    for path in (ROOT / "annotated-document-ids.txt", ROOT / "aiaas-deepseek-document-ids.txt",
                 ROOT / "aiaas-deepseek-fr-25k-document-ids.txt", OUT / "document-ids.txt"):
        if path.exists():
            done.update(path.read_text().splitlines())
    return sorted(done & wanted)


def choose_pools(done):
    done = set(done)
    unsafe = [
        line for line in Path("runs/safety/fr-flagged-0.8.unsafe-ids.txt").read_text().splitlines()
        if line and line not in done
    ]
    return unsafe, []


def unsafe_already(done):
    listed = set(Path("runs/safety/fr-flagged-0.8.unsafe-ids.txt").read_text().splitlines())
    return listed & set(done)


def boundary_for(tokenizer, doc_id, text):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    limit = min(INSERTION_CAP, len(encoded.ids))
    if limit <= 1:
        return None
    target = _sample_tok_idx(limit, random.Random(f"{SEED}_{doc_id}"))
    found = token_boundary(text, encoded, tokenizer, target, limit)
    if found is None:
        return None
    return text[: found[0]]


def collect_texts(wanted, counts):
    """Use the uploaded full texts, never scan or reclassify the source corpus."""
    from huggingface_hub import hf_hub_download
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "sources.jsonl"
    have = {}
    if cache.exists():
        with cache.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["doc_id"] in wanted:
                    have[row["doc_id"]] = row
    tokenizer_path = hf_hub_download(MODEL_REPO, filename="tokenizer.json", revision=MODEL_REV)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    seen = set()
    unusable = []
    with cache.open("a", encoding="utf-8") as out:
        with Path("runs/safety/fr-flagged-0.8.unsafe.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                doc = json.loads(line)
                identifier = doc["doc_id"]
                if identifier not in wanted:
                    continue
                if identifier in seen:
                    raise SystemExit(f"Duplicate source ID: {identifier}")
                seen.add(identifier)
                if identifier in have:
                    continue
                prefix = boundary_for(tokenizer, identifier, doc["text"])
                if not prefix:
                    unusable.append(identifier)
                    continue
                row = dict(doc_id=identifier, label="unsafe", prefix=prefix)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                have[identifier] = row
                if len(have) % 1000 == 0:
                    out.flush()
                    print(f"PREPARE prefixes={len(have)}/{len(wanted)}", flush=True)
    if seen != set(wanted):
        raise SystemExit(f"Missing {len(set(wanted)-seen)} source texts")
    if unusable:
        (OUT / "unusable-ids.txt").write_text("\n".join(unusable)+"\n")
        print(f"WARNING unusable={len(unusable)}; final quota check will report missing outputs", flush=True)
    print(f"TEXTS unsafe={len(have)} from uploaded source", flush=True)
    return have


def main():
    module = load_annotate()
    module.load_key()
    done = french_done()
    already_unsafe = unsafe_already(done)
    counts = {
        "unsafe_done": len(already_unsafe),
        "safe_done": len(done) - len(already_unsafe),
    }
    print(
        f"START french={len(done)}/{TARGET} known_unsafe={counts['unsafe_done']}/{UNSAFE_TARGET}",
        flush=True,
    )
    unsafe_pool, safe_pool = choose_pools(done)
    need_unsafe = UNSAFE_TARGET - counts["unsafe_done"]
    need_safe = SAFE_TARGET - counts["safe_done"]
    if len(unsafe_pool) < need_unsafe or len(safe_pool) < need_safe:
        raise SystemExit(
            f"Not enough scored documents: unsafe={len(unsafe_pool)} safe={len(safe_pool)}"
        )
    wanted = {doc_id: "unsafe" for doc_id in unsafe_pool[: need_unsafe + TEXT_BUFFER]}
    wanted.update({doc_id: "safe" for doc_id in safe_pool[: need_safe + TEXT_BUFFER]})
    texts = collect_texts(wanted, counts)

    reflections = OUT / "reflections.jsonl"
    finished = {}
    if reflections.exists():
        for line in reflections.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                finished[row["doc_id"]] = row
    prompts, articles = module.prompts()
    client = OpenAI(
        base_url=module.ENDPOINT,
        api_key=__import__("os").environ["EPFL_AIAAS_API_KEY"],
        max_retries=0,
        timeout=180,
    )
    jobs = [
        row for row in texts.values()
        if row["doc_id"] not in finished and row["label"] == "unsafe"
    ] + [
        row for row in texts.values()
        if row["doc_id"] not in finished and row["label"] == "safe"
    ]
    from collections import Counter
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    made = Counter("unsafe" if row["unsafe"] else "safe" for row in finished.values())
    targets = {"unsafe": need_unsafe, "safe": need_safe}
    print(
        f"ANNOTATE need unsafe={targets['unsafe']} safe={targets['safe']} "
        f"already={dict(made)} queued={len(jobs)}",
        flush=True,
    )
    cursors = {
        "unsafe": iter(row for row in jobs if row["label"] == "unsafe"),
        "safe": iter(row for row in jobs if row["label"] == "safe"),
    }
    exhausted = set()
    failed = 0
    started = time.perf_counter()
    last = started
    reflections.parent.mkdir(parents=True, exist_ok=True)
    out = reflections.open("a", encoding="utf-8")
    failures = (OUT / "failures.jsonl").open("a", encoding="utf-8")

    def needs(label):
        return label not in exhausted and made[label] + inflight[label] < targets[label]

    inflight = Counter()
    pending = {}
    try:
        with ThreadPoolExecutor(max_workers=module.CONCURRENCY) as pool:
            while True:
                while len(pending) < module.CONCURRENCY:
                    choices = [label for label in ("unsafe", "safe") if needs(label)]
                    if not choices:
                        break
                    label = min(choices, key=lambda item: made[item] + inflight[item])
                    row = next(cursors[label], None)
                    if row is None:
                        exhausted.add(label)
                        continue
                    pending[pool.submit(
                        module.reflect,
                        client,
                        prompts,
                        articles,
                        {"doc_id": row["doc_id"], "language": "fr", "prefix": row["prefix"]},
                    )] = row
                    inflight[label] += 1
                if not pending:
                    break
                finished_jobs, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                if not finished_jobs:
                    print(
                        f"HEARTBEAT unsafe={counts['unsafe_done'] + made['unsafe']}/{UNSAFE_TARGET} "
                        f"safe={counts['safe_done'] + made['safe']}/{SAFE_TARGET}",
                        flush=True,
                    )
                    continue
                for job in finished_jobs:
                    row = pending.pop(job)
                    inflight[row["label"]] -= 1
                    result = job.result()
                    if result["ok"] and made[row["label"]] < targets[row["label"]]:
                        out.write(json.dumps({
                            "doc_id": row["doc_id"],
                            "language": "fr",
                            "unsafe": row["label"] == "unsafe",
                            "reflection_1p": result["reflection_1p"],
                        }, ensure_ascii=False) + "\n")
                        out.flush()
                        made[row["label"]] += 1
                    elif not result["ok"]:
                        failed += 1
                        failures.write(json.dumps({
                            "doc_id": row["doc_id"], "reason": result["reason"],
                        }, ensure_ascii=False) + "\n")
                        failures.flush()
                now = time.perf_counter()
                if now - last >= 30:
                    gained = made["unsafe"] + made["safe"]
                    rate = gained / (now - started) * 60 if now > started else 0
                    print(
                        f"PROGRESS unsafe={counts['unsafe_done'] + made['unsafe']}/{UNSAFE_TARGET} "
                        f"safe={counts['safe_done'] + made['safe']}/{SAFE_TARGET} "
                        f"failed={failed} rate={rate:.1f}/min",
                        flush=True,
                    )
                    last = now
    finally:
        out.close()
        failures.close()

    if made["unsafe"] < targets["unsafe"] or made["safe"] < targets["safe"]:
        raise SystemExit(f"Short of the quota: {dict(made)} failed={failed}")
    new_rows = [
        json.loads(line) for line in reflections.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    all_ids = done + [row["doc_id"] for row in new_rows]
    if len(all_ids) != TARGET or len(set(all_ids)) != TARGET:
        raise SystemExit(f"Expected {TARGET} unique French IDs, found {len(set(all_ids))}")
    (OUT / "document-ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")
    unsafe_ids = sorted(already_unsafe) + [row["doc_id"] for row in new_rows if row["unsafe"]]
    (OUT / "unsafe-ids.txt").write_text("\n".join(unsafe_ids) + "\n", encoding="utf-8")
    print(
        f"DONE french={len(all_ids)} unsafe={len(unsafe_ids)} failed={failed}",
        flush=True,
    )


if __name__ == "__main__":
    main()
