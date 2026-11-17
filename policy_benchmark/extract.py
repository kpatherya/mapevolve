"""Turn each answer into a verdict that can be compared with the labels.

Cross-view matching: the router's task prompt makes answers start with
"Yes", "No" or "Uncertain", so a regex reads the verdict. Only answers that do
not start that way go to the reader.

Time comparison: answers are paragraphs, so a fixed reader model fills in a
two-field form. The reader is blind: it sees only the answer text. It never sees
the images, the labels, or which model wrote the answer. It does not judge
correctness; the labels do that (metrics.py). Every reading is cached, so it
happens once per answer and reruns are identical.

    python -m policy_benchmark read --dry-run
    python -m policy_benchmark read
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

from dotenv import load_dotenv

from policy_benchmark.common import JsonlCache, ROOT, load_cases, load_config, stable_hash

READER_PROMPT_V1 = """You read one answer that a vision model wrote about two photos, Image A and Image B.
You do not see the photos. Do not judge whether the answer is right. Record only what the answer itself says.

The answer:
<<<
{answer}
>>>

Fill in two fields.

same_place:
  "yes"         the answer says both images show the same building or place
  "no"          the answer says they show different buildings or places
  "uncertain"   the answer says it cannot tell whether they show the same place
  "not_stated"  the answer never says either way (for example it only describes differences)

changed:
  "yes"             the answer claims at least one lasting physical change to the building or site:
                    construction, demolition, renovation, added or removed structures, artwork or signage,
                    or deliberate landscaping (new or removed beds, paths, plantings)
  "no"              the answer says there is no such change; any differences it mentions are only lighting,
                    weather, season, blooming or dried plants, people, vehicles, framing, viewpoint,
                    image quality or temporary objects
  "uncertain"       the answer says it cannot determine whether anything changed (for example because the
                    views do not overlap)
  "not_applicable"  the answer says the images show different places, so it does not compare them

Reason in at most two short sentences, then put the JSON on the last line:
{{"same_place": "...", "changed": "..."}}"""

CROSS_VIEW_PROMPT_V1 = """You read one answer that a vision model wrote about whether two photos show the same building.
You do not see the photos. Do not judge whether the answer is right. Record only the answer's verdict.

The answer:
<<<
{answer}
>>>

verdict: "yes" (it says same building), "no" (it says different buildings), "uncertain" (it says it cannot tell).
Reason in at most two short sentences, then put the JSON on the last line: {{"verdict": "..."}}"""

SAME = ("yes", "no", "uncertain", "not_stated")
CHANGED = ("yes", "no", "uncertain", "not_applicable")
_LEAD = re.compile(r"^\W*(yes|no|uncertain)\b", re.I)


def answer_text(result: dict[str, Any]) -> str:
    """What the reader sees: the answer plus anything the model said it could not determine."""
    s = result.get("structured") or {}
    text = (s.get("answer") or result.get("answer") or result.get("raw_text") or "").strip()
    cannot = [c for c in (s.get("cannot_determine") or []) if isinstance(c, str) and c.strip()]
    if cannot:
        text += "\nThe answer also lists what it cannot determine: " + "; ".join(cannot)
    return text


def lead_verdict(result: dict[str, Any]) -> Optional[str]:
    """Cross-view verdict from the first word, as the task prompt requires."""
    s = result.get("structured") or {}
    for text in (s.get("answer"), result.get("answer"), result.get("raw_text")):
        if text:
            m = _LEAD.match(text)
            if m:
                return m.group(1).lower()
    return None


def parse_json(text: str) -> Optional[dict[str, Any]]:
    """The last flat JSON object in the text (the reader may reason before it)."""
    for chunk in reversed(re.findall(r"\{[^{}]*\}", text or "")):
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


class Reader:
    def __init__(self, cfg: dict[str, Any]):
        r = cfg["reader"]
        self.model_id, self.version = r["model_id"], r["prompt_version"]
        self.temperature, self.max_tokens = r["temperature"], r["max_tokens"]
        self.cache = JsonlCache(cfg["cache_dir"] / "readings.jsonl")
        self._chat = None

    def key(self, kind: str, text: str) -> str:
        return stable_hash("reader", self.version, self.model_id, self.temperature, kind, text)

    def cached(self, kind: str, text: str) -> Optional[dict[str, Any]]:
        return self.cache.get(self.key(kind, text))

    def chat(self):
        if self._chat is None:
            from langchain_openrouter import ChatOpenRouter
            self._chat = ChatOpenRouter(model=self.model_id, temperature=self.temperature,
                                        max_tokens=self.max_tokens, timeout=60_000, max_retries=2)
        return self._chat

    def read(self, kind: str, text: str) -> dict[str, Any]:
        prompt = (READER_PROMPT_V1 if kind == "temporal" else CROSS_VIEW_PROMPT_V1).format(answer=text)
        msg = self.chat().invoke(prompt)
        content = msg.content if isinstance(msg.content, str) else "".join(
            b.get("text", "") for b in msg.content if isinstance(b, dict))
        form = parse_json(content) or {}
        if kind == "temporal":
            form = {"same_place": form.get("same_place") if form.get("same_place") in SAME else "invalid",
                    "changed": form.get("changed") if form.get("changed") in CHANGED else "invalid"}
        else:
            form = {"verdict": form.get("verdict") if form.get("verdict") in ("yes", "no", "uncertain") else "invalid"}
        cost = (getattr(msg, "response_metadata", {}) or {}).get("cost")
        row = {"key": self.key(kind, text), "kind": kind, "model_id": self.model_id, "prompt_version": self.version,
               "form": form, "raw": content, "cost_usd": cost}
        self.cache.put(row)
        return row


def reading_jobs(cfg: dict[str, Any], reader: Reader) -> list[tuple[str, str]]:
    """(kind, answer text) pairs that still need a reading."""
    responses = JsonlCache(cfg["cache_dir"] / "responses.jsonl").rows.values()
    qtype = {c.case_id: c.query_type for c in load_cases(cfg)}
    jobs = {}
    for r in responses:
        qt = qtype.get(r["case_id"])
        res = r["result"]
        if qt == "temporal_comparison":
            kind = "temporal"
        elif qt == "cross_view_matching" and lead_verdict(res) is None:
            kind = "cross_view"
        else:
            continue
        text = answer_text(res)
        if text and reader.cached(kind, text) is None:
            jobs[(kind, text)] = None
    return list(jobs)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(prog="python -m policy_benchmark read")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    cfg = load_config()
    reader = Reader(cfg)
    jobs = reading_jobs(cfg, reader)
    est = len(jobs) * (750 * 2 + 120 * 10) / 1e6  # ~750 input / 120 output tokens at $2 / $10 per M
    print(f"{len(jobs)} answers to read with {reader.model_id} (estimated ${est:.2f})")
    if args.dry_run or not jobs:
        return 0
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("error: OPENROUTER_API_KEY is not set (put it in .env)", file=sys.stderr)
        return 2
    reader.chat()  # create the client once, before threads share it
    lock, done = threading.Lock(), 0
    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        futs = {ex.submit(reader.read, kind, text): kind for kind, text in jobs}
        for fut in as_completed(futs):
            try:
                row = fut.result()
            except Exception as exc:  # retried on the next run
                print(f"reader failed: {type(exc).__name__}: {exc}"[:300])
                continue
            with lock:
                done += 1
            print(f"[{done}/{len(jobs)}] {row['kind']:<10} {row['form']}")
    return 0
