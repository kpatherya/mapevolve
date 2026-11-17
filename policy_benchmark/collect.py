"""Classify every case with Jev, then run every pool model on every case.

Each model gets exactly the input the router would give it: the same system
prompt, the task block for Jev's query type and the action note (e.g. the
pair-check note). Only the model differs, so every policy is later scored on
identical answers. The router code is called, never modified.

Everything is cached under policy_benchmark/cache/:
  classifications.jsonl  one Jev classification per case input
  responses.jsonl        one successful answer per (model, exact prompt, images, settings)
  errors.jsonl           failed calls (retried on the next run)
A rerun only calls APIs for what is missing.

    python -m policy_benchmark collect --dry-run        # plan + estimated cost, no API calls
    python -m policy_benchmark collect                  # run (stops at max_cost_usd)
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from jev_router.actions import decide_action
from jev_router.classifier import JevQueryClassifier
from jev_router.registry import ModelRegistry, load_routing_config
from jev_router.schemas import QueryClassification
from jev_router.vlm import VLMExecutor
from policy_benchmark.common import (Case, JsonlCache, ROOT, filter_cases, load_cases, load_config, load_images,
                                     stable_hash)
from policy_benchmark.prepare import prepared_paths

CLS_VERSION = "cls-v1"
VLM_VERSION = "vlm-v1"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pool_keys(cfg: dict[str, Any], registry: ModelRegistry) -> list[str]:
    keys = cfg.get("pool") or [k for k in registry.keys() if registry.is_listed(k)]
    return [k for k in keys if registry.supports_images(k, 2)]


def classification_key(case: Case, img_hashes: list[str], mode: str, image_aware: bool, jev_model: str) -> str:
    return stable_hash(CLS_VERSION, mode, image_aware, jev_model, case.question, None, img_hashes)


def response_key(model: dict[str, Any], generation: dict[str, Any], system: str, question: str,
                 note: Optional[str], img_hashes: list[str]) -> str:
    settings = {"temperature": generation["temperature"],
                "max_tokens": model.get("max_output_tokens") or generation["max_output_tokens"],
                "chat_kwargs": model.get("chat_kwargs") or {}, "structured": generation.get("structured_output")}
    return stable_hash(VLM_VERSION, model["model_id"], model["backend"], settings, system, question, note, None,
                       img_hashes)


class Context:
    """Everything needed to rebuild the exact prompt for a (case, model)."""

    def __init__(self, cfg: dict[str, Any], classifier_mode: str, need_images: bool = True):
        self.cfg = cfg
        self.sha = {p: r.sha256 for p, r in load_images(cfg).items()}
        self.routing = load_routing_config()
        self.registry = ModelRegistry.load(routing=self.routing)
        self.executor = VLMExecutor(self.registry, self.routing["generation"])
        self.pool = pool_keys(cfg, self.registry)
        self.mode = classifier_mode
        jev = self.routing.get("jev", {})
        self.image_aware = bool(jev.get("image_aware", False)) if classifier_mode == "jev" else False
        self.jev_model = jev.get("model", "jev-latest")
        self.cache_dir: Path = cfg["cache_dir"]
        self.cls_cache = JsonlCache(self.cache_dir / "classifications.jsonl")
        self.resp_cache = JsonlCache(self.cache_dir / "responses.jsonl")
        self.err_cache = JsonlCache(self.cache_dir / "errors.jsonl")
        # Image files are only needed to make calls; cache keys use the hashes in images.csv,
        # so the report can be rebuilt from the committed caches without the Box folder.
        self.paths = prepared_paths(cfg) if need_images else None

    def images(self, case: Case) -> list[Path]:
        return [self.paths[p] for p in case.images]

    def img_hashes(self, case: Case) -> list[str]:
        return [self.sha[p] for p in case.images]  # SHA-256 of the originals (verified by prepare)

    def cls_key(self, case: Case) -> str:
        return classification_key(case, self.img_hashes(case), self.mode, self.image_aware, self.jev_model)

    def classification(self, case: Case) -> Optional[dict[str, Any]]:
        return self.cls_cache.get(self.cls_key(case))

    def prompt(self, case: Case, cls_row: dict[str, Any]) -> tuple[str, Optional[str], str, dict[str, Any]]:
        cls = QueryClassification.from_dict(cls_row["classification"])
        action = decide_action(cls, self.routing, None)
        task = cls.query_type.label
        return task, action.prompt_note, self.executor.system_for(task), action.to_dict()

    def resp_key(self, case: Case, key: str, cls_row: dict[str, Any]) -> str:
        _, note, system, _ = self.prompt(case, cls_row)
        return response_key(self.registry.get(key), self.routing["generation"], system, case.question, note,
                            self.img_hashes(case))


def classify(ctx: Context, cases: list[Case], workers: int) -> int:
    todo = [c for c in cases if ctx.classification(c) is None]
    if not todo:
        return 0
    clf = JevQueryClassifier(model=ctx.jev_model, timeout=ctx.routing.get("jev", {}).get("timeout_seconds", 20),
                             image_aware=ctx.image_aware, use_jev=(ctx.mode == "jev"))
    expected = "jev" if ctx.mode == "jev" else "heuristic_fallback"
    lock = threading.Lock()
    failures = []

    def one(case: Case):
        t0 = time.perf_counter()
        cls = clf.classify(case.question, ctx.images(case), image_aware=ctx.image_aware)
        return case, cls, round(time.perf_counter() - t0, 3)

    with ThreadPoolExecutor(max(1, min(workers, 4))) as ex:
        for fut in as_completed([ex.submit(one, c) for c in todo]):
            case, cls, wall = fut.result()
            if cls.source != expected:
                failures.append(f"{case.case_id}: {cls.error}")
                continue
            with lock:
                ctx.cls_cache.put({"key": ctx.cls_key(case), "case_id": case.case_id, "mode": ctx.mode,
                                   "image_aware": ctx.image_aware, "wall_seconds": wall,
                                   "classification": cls.to_dict(), "timestamp_utc": now()})
            print(f"classified {case.case_id:<12} -> {cls.query_type.label} / {cls.difficulty.label} ({wall}s)")
    for f in failures:
        print("Jev failed (not cached, retried next run):", f)
    return len(todo) - len(failures)


def plan_calls(ctx: Context, cases: list[Case]) -> list[tuple[Case, str, str]]:
    out = []
    for case in cases:
        row = ctx.classification(case)
        if row is None:
            continue
        for key in ctx.pool:
            rk = ctx.resp_key(case, key, row)
            if ctx.resp_cache.get(rk) is None:
                out.append((case, key, rk))
    return out


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(prog="python -m policy_benchmark collect")
    ap.add_argument("--dry-run", action="store_true", help="show the plan and estimated cost; no API calls")
    ap.add_argument("--split", choices=("all", "dev", "heldout"), default="all")
    ap.add_argument("--cases", nargs="*", default=None, help="only these case IDs")
    ap.add_argument("--models", nargs="*", default=None, help="only these registry keys (default: whole pool)")
    ap.add_argument("--classifier", choices=("jev", "heuristic"), default=None)
    ap.add_argument("--max-cost", type=float, default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)

    cfg = load_config()
    mode = args.classifier or cfg["router"]["classifier"]
    if mode == "jev" and not args.dry_run and not os.environ.get("TYPESAFE_API_KEY"):
        print("error: TYPESAFE_API_KEY is not set (put it in .env). Use --classifier heuristic only for testing;"
              " heuristic results are not the system under test.", file=sys.stderr)
        return 2
    ctx = Context(cfg, mode)
    if args.models:
        unknown = set(args.models) - set(ctx.pool)
        if unknown:
            print(f"error: not in pool: {sorted(unknown)}", file=sys.stderr)
            return 2
        ctx.pool = list(args.models)
    cases = filter_cases(load_cases(cfg), args.split, ids=args.cases)
    cap = args.max_cost if args.max_cost is not None else cfg["max_cost_usd"]

    n_cls = sum(ctx.classification(c) is None for c in cases)
    if args.dry_run:
        known = [c for c in cases if ctx.classification(c) is not None]
        calls = plan_calls(ctx, known)
        unknown_calls = n_cls * len(ctx.pool)
        est = sum(ctx.registry.estimate_cost(k, 2)[0] or 0 for _, k, _ in calls)
        est += unknown_calls * sum(ctx.registry.estimate_cost(k, 2)[0] or 0 for k in ctx.pool) / len(ctx.pool)
        print(f"{len(cases)} cases, pool of {len(ctx.pool)} models: {', '.join(ctx.pool)}")
        print(f"to classify: {n_cls}; VLM calls still needed: {len(calls) + unknown_calls} "
              f"(cached: {len(cases) * len(ctx.pool) - len(calls) - unknown_calls})")
        print(f"estimated VLM cost ${est:.2f} (registry prices x benchmark token counts; cap ${cap:.2f})")
        return 0

    needed = {"openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY"}
    missing = sorted({needed[ctx.registry.get(k)["backend"]] for k in ctx.pool
                      if not os.environ.get(needed[ctx.registry.get(k)["backend"]])})
    if missing:
        print(f"error: missing {', '.join(missing)} in .env", file=sys.stderr)
        return 2
    if "OPENROUTER_API_KEY" in os.environ:
        from scripts.run_live_benchmark import check_openrouter_key
        problem = check_openrouter_key(os.environ["OPENROUTER_API_KEY"])
        if problem:
            print(f"error: OpenRouter key check failed: {problem}", file=sys.stderr)
            return 2

    classify(ctx, cases, args.workers)
    calls = plan_calls(ctx, cases)
    print(f"{len(calls)} VLM calls to make (cap ${cap:.2f})")
    spent, lock, stop = 0.0, threading.Lock(), threading.Event()

    def one(case: Case, key: str, rk: str):
        if stop.is_set():
            return None
        row = ctx.classification(case)
        task, note, _, action = ctx.prompt(case, row)
        res = ctx.executor.run(key, case.question, ctx.images(case), task=task, evidence=None, note=note)
        return case, key, rk, task, note, action, res

    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        futs = [ex.submit(one, *c) for c in calls]
        for fut in as_completed(futs):
            out = fut.result()
            if out is None:
                continue
            case, key, rk, task, note, action, res = out
            cost = res.cost_usd if res.cost_usd is not None else (ctx.registry.estimate_cost(key, 2)[0] or 0)
            row = {"key": rk, "case_id": case.case_id, "model_key": key, "task": task, "action": action["action"],
                   "note": note, "result": res.to_dict(), "timestamp_utc": now()}
            with lock:
                spent += cost
                (ctx.resp_cache if res.status in ("ok", "truncated") else ctx.err_cache).put(row)
                if spent >= cap and not stop.is_set():
                    stop.set()
                    print(f"stopping: spent ${spent:.4f} >= cap ${cap:.2f}; rerun to continue")
            print(f"{res.status:<9} {case.case_id:<12} {key:<24} {res.latency_seconds}s ${res.cost_usd}")
    left = len(plan_calls(ctx, cases))
    print(f"done: spent ~${spent:.4f}; {left} call(s) still missing" + (" (errors are retried on rerun)" if left else ""))
    return 0
