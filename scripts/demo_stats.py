"""Demo statistics: latency, throughput, Jev confidence, per-model easy/hard, frontier comparison.

    python -m scripts.demo_stats            # writes results/demo/stats.json and stats.md

No API calls. Times the local steps (pair features, action rule, router) on
this machine and reads Jev and VLM latencies from the saved runs.
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
from collections import defaultdict

from jev_router.actions import decide_action
from jev_router.dataset import ROOT, load_all
from jev_router.graded import load_graded
from jev_router.pair_features import pair_features
from jev_router.policy import RoutingPolicy
from jev_router.registry import ModelRegistry, load_routing_config
from jev_router.schemas import QueryClassification
from jev_router.walkthrough import (DIFF_ORDER, frontier_comparison, jev_confidence_stats, load_bundle)

OUT = ROOT / "results" / "demo"


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def describe(xs: list[float]) -> dict[str, float]:
    return {"n": len(xs), "median": round(statistics.median(xs), 4), "p90": round(pct(xs, 0.9), 4),
            "mean": round(statistics.fmean(xs), 4)}


def main() -> int:
    cases = {c.case_id: c for c in load_all()}
    cfg = load_routing_config()
    bundle = load_bundle()

    # Local step 1: pair features on every two-image case
    pair_t = []
    for c in cases.values():
        if len(c.images) == 2:
            t = time.perf_counter()
            pair_features(c.image_paths())
            pair_t.append(time.perf_counter() - t)

    # Jev: recorded latency and tokens per call
    jev_t = [d["latency_seconds"] for d in bundle.classifications.values() if d.get("latency_seconds")]
    jev_tok = [d["usage"]["input_tokens"] for d in bundle.classifications.values() if d.get("usage")]

    # Local step 2+3: action rule and router, all cases x 3 modes, repeated
    registry = ModelRegistry.load(routing=cfg)
    policy = RoutingPolicy(registry, cfg, use_quality_model=False)
    clss = [(QueryClassification.from_dict(d), len(cases[cid].images))
            for cid, d in bundle.classifications.items() if cid in cases]
    reps, decisions = 20, 0
    t = time.perf_counter()
    for _ in range(reps):
        for cls, n_img in clss:
            decide_action(cls, cfg)
            for mode in ("economy", "balanced", "accuracy"):
                policy.route(cls, n_img, mode)
                decisions += 1
    route_total = time.perf_counter() - t
    route_per = route_total / decisions

    # VLM latency and output speed per model (round 1 live answers)
    per_model = defaultdict(lambda: {"lat": [], "tps": [], "cost": [], "by_diff": defaultdict(list),
                                     "by_dataset": defaultdict(list)})
    for g in load_graded():
        case = cases.get(g.case_id)
        if not case:
            continue
        m = per_model[g.model_key]
        if g.latency_seconds:
            m["lat"].append(g.latency_seconds)
            if g.output_tokens:
                m["tps"].append(g.output_tokens / g.latency_seconds)
        if g.cost_usd is not None:
            m["cost"].append(g.cost_usd)
        m["by_diff"][case.difficulty].append(g.score)
        m["by_dataset"][case.dataset].append(g.score)
    models = {}
    for k, m in per_model.items():
        n = sum(len(v) for v in m["by_diff"].values())
        if n < 40:          # pilot-only models with a handful of cases are left out
            continue
        models[k] = {
            "n_cases": n,
            "latency_s": describe(m["lat"]) if m["lat"] else None,
            "output_tokens_per_s": round(statistics.median(m["tps"]), 1) if m["tps"] else None,
            "mean_cost_usd": statistics.fmean(m["cost"]) if m["cost"] else None,
            "mean_score_by_difficulty": {d: round(statistics.fmean(m["by_diff"][d]), 2)
                                         for d in DIFF_ORDER if m["by_diff"][d]},
            "mean_score_by_dataset": {d: round(statistics.fmean(v), 2) for d, v in sorted(m["by_dataset"].items())},
            "mean_score": round(statistics.fmean([s for v in m["by_diff"].values() for s in v]), 2),
        }

    # End-to-end (sequential, one query at a time): local + Jev + the VLM balanced mode picked
    bal_lat = [float(r["latency_seconds"]) for (cid, s), r in bundle.rows.items()
               if s == "jev_adaptive_balanced" and r["latency_seconds"]]
    e2e = statistics.median(pair_t) + statistics.median(jev_t) + route_per + statistics.median(bal_lat)
    stats = {
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "latency_s": {
            "pair_features_local": describe(pair_t),
            "jev_call": describe(jev_t),
            "action_rule_plus_router_local": {"mean": round(route_per, 6), "n": decisions},
            "vlm_call_balanced_pick": describe(bal_lat),
            "end_to_end_median_estimate": round(e2e, 2),
        },
        "throughput": {
            "routing_decisions_per_s_local": round(1 / route_per),
            "pair_feature_pairs_per_s_local": round(1 / statistics.median(pair_t), 1),
            "end_to_end_queries_per_min_sequential": round(60 / e2e, 1),
            "note": "VLM calls are network-bound; with N parallel requests end-to-end throughput scales up to "
                    "roughly N times (not measured).",
        },
        "jev_input_tokens": describe([float(x) for x in jev_tok]) if jev_tok else None,
        "jev_confidence": jev_confidence_stats(bundle, cases),
        "models": dict(sorted(models.items(), key=lambda kv: -kv[1]["mean_score"])),
        "frontier": frontier_comparison(bundle, cases),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (OUT / "stats.md").write_text(to_markdown(stats), encoding="utf-8")
    print(to_markdown(stats))
    return 0


def to_markdown(s: dict) -> str:
    L = s["latency_s"]
    T = s["throughput"]
    lines = ["# Demo statistics", "", f"Machine: {s['machine']}. No API calls; Jev and VLM times are from saved runs.",
             "", "## Latency per step (seconds)", "", "| step | median | p90 | n |", "|---|---|---|---|"]
    for name, key in (("Pair features (local)", "pair_features_local"), ("Jev call", "jev_call"),
                      ("VLM call (balanced pick)", "vlm_call_balanced_pick")):
        d = L[key]
        lines.append(f"| {name} | {d['median']:.3f} | {d['p90']:.3f} | {d['n']} |")
    lines.append(f"| Action rule + router (local) | {L['action_rule_plus_router_local']['mean']:.6f} | – | "
                 f"{L['action_rule_plus_router_local']['n']} |")
    lines += ["", f"End-to-end median estimate: **{L['end_to_end_median_estimate']} s** per query.", "",
              "## Throughput", "",
              f"- Routing decisions (action + router, local): **{T['routing_decisions_per_s_local']:,}/s**",
              f"- Pair features: **{T['pair_feature_pairs_per_s_local']} pairs/s**",
              f"- End-to-end, one query at a time: **{T['end_to_end_queries_per_min_sequential']} queries/min**",
              f"- {T['note']}", "", "## Jev confidence", "",
              "| head | accuracy | top-1 conf. when right | when wrong | mass on other classes |",
              "|---|---|---|---|---|"]
    for head, d in s["jev_confidence"].items():
        lines.append(f"| {head} | {d['accuracy']} | {d['mean_top1_when_right']} | {d['mean_top1_when_wrong']} | "
                     f"{d['mean_mass_on_other_classes']} |")
    lines += ["", "## Models: mean judge score (0–4) by difficulty", "",
              "| model | easy | moderate | hard | all | median latency s | output tok/s |", "|---|---|---|---|---|---|---|"]
    for k, m in s["models"].items():
        bd = m["mean_score_by_difficulty"]
        lines.append(f"| {k} | {bd.get('easy', '–')} | {bd.get('moderate', '–')} | {bd.get('hard', '–')} | "
                     f"{m['mean_score']} | {(m['latency_s'] or {}).get('median', '–')} | {m['output_tokens_per_s']} |")
    lines += ["", "## Routing vs the frontier model (GPT-5.1), leave-one-case-out", "",
              "| strategy | mean score | full marks | mean cost $ | latency s | score vs GPT-5.1 | cost vs GPT-5.1 |",
              "|---|---|---|---|---|---|---|"]
    for r in s["frontier"]["summary"]:
        lines.append(f"| {r['strategy']} | {r['mean_score']} | {r['full_marks_rate']:.0%} | {r['mean_cost_usd']:.5f} | "
                     f"{r['mean_latency_s']} | {r['score_vs_frontier']:.0%} | {r['cost_vs_frontier']:.1%} |")
    lines += ["", "Per case against GPT-5.1 (win / tie / loss):", ""]
    for name, d in s["frontier"]["head_to_head"].items():
        o = d["overall"]
        lines.append(f"- {name}: {o.get('win', 0)} / {o.get('tie', 0)} / {o.get('loss', 0)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
