"""Give GPT-5.1 Jev's exact job and compare the two as the router's judge.

    python -m scripts.frontier_judge --dry-run          # cost estimate, no calls
    python -m scripts.frontier_judge --max-cost 1.0     # run (resumes from cache)
    python -m scripts.frontier_judge --report-only      # re-score cached answers

GPT-5.1 receives the same state Jev received (question, image metadata, pair
features, supplied evidence, the two images re-encoded the same way) and the
same seven questions with the same criteria text, and must return a probability
for every option as JSON. Everything downstream is unchanged: the same action
thresholds (calibrated for Jev) and the same leave-one-case-out router, so the
only thing that differs is who judged the query.

Writes results/classifications/gpt51_img.jsonl (cache) and
results/frontier_judge/{report.md,summary.json}.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from collections import Counter
from typing import Any

from dotenv import load_dotenv

from jev_router.actions import decide_action
from jev_router.classifier import (DIFFICULTY_CRITERIA, EXPERTISE_CRITERIA, QUERY_TYPE_CRITERIA, build_state,
                                   input_features)
from jev_router.dataset import ROOT, load_all, routing_inputs
from jev_router.offline import load_offline, route_all, score_choices
from jev_router.schemas import DIFFICULTIES, LabelDistribution, QueryClassification

CACHE = ROOT / "results" / "classifications" / "gpt51_img.jsonl"
OUT = ROOT / "results" / "frontier_judge"
MODEL = "gpt-5.1"
PRICE_IN, PRICE_OUT = 1.25, 10.0          # USD per million tokens (registry reference price)
EST_IN, EST_OUT = 3500, 350               # per-call estimate for the dry run

NOULS = {
    "needs_image_retrieval": "Does answering require retrieving additional images that the user did not supply "
                             "(for example a historical or reference view)? yes = the supplied images are "
                             "insufficient; no = they are sufficient to attempt an answer.",
    "needs_pair_verification": "Must the system first verify that two images show the same place and a comparable "
                               "viewpoint before answering?",
    "needs_external_tools": "Does the question need external records, coordinates, maps, search, or calculation "
                            "tools beyond looking at the images and supplied evidence?",
    "answerable_from_inputs": "Can the question be answered from the supplied images and any supplied evidence "
                              "alone, without outside knowledge or records? yes = everything needed is visible or "
                              "supplied; no = a correct answer needs facts that are neither visible nor supplied.",
}

SYSTEM = (
    "You are the routing judge of a visual question answering system. You do not answer the user's question. "
    "You read the query and return calibrated probabilities for seven questions about it, which a router uses to "
    "pick an action and a model. Return only JSON."
)


def prompt_text(state: dict[str, Any]) -> str:
    facts = {k: v for k, v in state.items() if k != "images"}
    diff = {lab: text.split(": ", 1)[1] for lab, text in zip(DIFFICULTIES, DIFFICULTY_CRITERIA)}
    q = {
        "query_type": {"instructions": "What kind of visual question is the user asking?",
                       "options": QUERY_TYPE_CRITERIA},
        "difficulty": {"instructions": "How difficult is this query for a vision-language model to answer correctly "
                                       "without inventing unsupported claims?", "options": diff},
        "visual_expertise": {"instructions": "Which visual expertise is most required to answer well?",
                             "options": EXPERTISE_CRITERIA},
        **{k: {"instructions": v, "answer": "probability of yes"} for k, v in NOULS.items()},
    }
    schema = {
        "query_type": {k: "probability" for k in QUERY_TYPE_CRITERIA},
        "difficulty": {k: "probability" for k in diff},
        "visual_expertise": {k: "probability" for k in EXPERTISE_CRITERIA},
        **{k: "P(yes), 0..1" for k in NOULS},
    }
    return ("Facts about the query (computed from the user's inputs only):\n" + json.dumps(facts, indent=1)
            + "\n\nQuestions:\n" + json.dumps(q, indent=1)
            + "\n\nReturn JSON exactly in this shape; each distribution must sum to 1:\n" + json.dumps(schema, indent=1))


def _norm(d: dict[str, Any], labels) -> dict[str, float]:
    p = {k: max(0.0, float(d.get(k, 0) or 0)) for k in labels}
    s = sum(p.values()) or 1.0
    return {k: round(v / s, 4) for k, v in p.items()}


def _dist(probs: dict[str, float]) -> LabelDistribution:
    label = max(probs, key=probs.get)
    return LabelDistribution(label=label, probabilities=probs, confidence=probs[label])


def classify(llm: Any, case) -> tuple[QueryClassification, dict[str, Any]]:
    from langchain_core.messages import HumanMessage, SystemMessage

    inp = routing_inputs(case)
    state = build_state(inp["question"], inp["images"], None, image_aware=True, evidence=inp["supplied_evidence"])
    content: list[dict[str, Any]] = []
    for label, block in zip(["Image A", "Image B"] if len(state["images"]) == 2 else ["Image"], state["images"]):
        content.append({"type": "text", "text": f"{label}:"})
        content.append({"type": "image_url", "image_url": {
            "url": f"data:{block['mime_type']};base64,{block['base64']}", "detail": "high"}})
    content.append({"type": "text", "text": prompt_text(state)})
    t = time.perf_counter()
    msg = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=content)])
    latency = time.perf_counter() - t
    data = json.loads(msg.content)
    usage = msg.usage_metadata or {}
    cls = QueryClassification(
        query_type=_dist(_norm(data["query_type"], QUERY_TYPE_CRITERIA)),
        difficulty=_dist(_norm(data["difficulty"], DIFFICULTIES)),
        visual_expertise=_dist(_norm(data["visual_expertise"], EXPERTISE_CRITERIA)),
        needs_image_retrieval=float(data["needs_image_retrieval"]),
        needs_pair_verification=float(data["needs_pair_verification"]),
        needs_external_tools=float(data["needs_external_tools"]),
        answerable_from_inputs=float(data["answerable_from_inputs"]),
        source="gpt-5.1", jev_model=MODEL,
        usage={"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")},
        latency_seconds=round(latency, 3), image_aware=True, raw=data,
    )
    cls.input_features = input_features(state)
    return cls, usage


def make_llm() -> Any:
    """GPT-5.1 through OpenRouter's OpenAI-compatible endpoint (same model as the direct API,
    priced at the registry's OpenRouter reference rate)."""
    import os

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=f"openai/{MODEL}", base_url="https://openrouter.ai/api/v1",
                      api_key=os.environ["OPENROUTER_API_KEY"], temperature=0, max_tokens=1200, timeout=90,
                      max_retries=2, reasoning_effort="none",
                      model_kwargs={"response_format": {"type": "json_object"}})


def call_cost(c: QueryClassification) -> float:
    u = c.usage or {}
    return ((u.get("input_tokens") or 0) * PRICE_IN + (u.get("output_tokens") or 0) * PRICE_OUT) / 1e6


def load_cache() -> dict[str, QueryClassification]:
    out = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            out[d["case_id"]] = QueryClassification.from_dict(d["classification"])
    return out


def as_jev_source(c: QueryClassification) -> QueryClassification:
    """Same action thresholds as Jev (by_source.jev), so only the judge differs."""
    c2 = copy.copy(c)
    c2.source = "jev"
    return c2


def report(cases: dict, gpt: dict[str, QueryClassification]) -> dict[str, Any]:
    data = load_offline("jev", image_aware=True)
    jev = data.classifications
    ids = [cid for cid in data.case_ids if cid in gpt]
    cfg = data.cfg
    order = {d: i for i, d in enumerate(DIFFICULTIES)}

    def heads(cls_map, src_fix=lambda c: c):
        n = len(ids)
        t = sum(cls_map[c].query_type.label == cases[c].query_type for c in ids)
        d = sum(cls_map[c].difficulty.label == cases[c].difficulty for c in ids)
        d1 = sum(abs(order[cls_map[c].difficulty.label] - order[cases[c].difficulty]) <= 1 for c in ids)
        a = sum(decide_action(src_fix(cls_map[c]), cfg, cases[c].supplied_evidence).action
                == cases[c].expected_action for c in ids)
        lat = [cls_map[c].latency_seconds for c in ids if cls_map[c].latency_seconds]
        top_diff = [cls_map[c].difficulty.probabilities[cls_map[c].difficulty.label] for c in ids]
        return {"n": n, "type_acc": round(t / n, 3), "difficulty_acc": round(d / n, 3),
                "difficulty_within_one": round(d1 / n, 3), "action_acc": round(a / n, 3),
                "median_latency_s": round(statistics.median(lat), 3) if lat else None,
                "mean_difficulty_top1_conf": round(statistics.fmean(top_diff), 3)}

    res = {"Jev (jev-1.14, image-aware)": heads(jev), "GPT-5.1 as judge": heads(gpt, as_jev_source)}
    jev_tok = [jev[c].usage["input_tokens"] for c in ids if jev[c].usage]
    gpt_cost = [call_cost(gpt[c]) for c in ids]
    res["Jev (jev-1.14, image-aware)"]["cost_per_call_usd"] = round(statistics.fmean(jev_tok) * 0.042 / 1e6, 7)
    res["GPT-5.1 as judge"]["cost_per_call_usd"] = round(statistics.fmean(gpt_cost), 6)

    agree = {"query_type": sum(jev[c].query_type.label == gpt[c].query_type.label for c in ids),
             "difficulty": sum(jev[c].difficulty.label == gpt[c].difficulty.label for c in ids),
             "action": sum(decide_action(jev[c], cfg, cases[c].supplied_evidence).action ==
                           decide_action(as_jev_source(gpt[c]), cfg, cases[c].supplied_evidence).action for c in ids)}
    confusion = Counter((cases[c].difficulty, gpt[c].difficulty.label) for c in ids)

    # Downstream: route with each judge's output; same LOO registry, same grades
    routing, picks = {}, {}
    judge_cost = {"Jev": res["Jev (jev-1.14, image-aware)"]["cost_per_call_usd"],
                  "GPT-5.1 judge": res["GPT-5.1 as judge"]["cost_per_call_usd"]}
    judge_lat = {"Jev": res["Jev (jev-1.14, image-aware)"]["median_latency_s"],
                 "GPT-5.1 judge": res["GPT-5.1 as judge"]["median_latency_s"]}
    for name, cmap in (("Jev", jev), ("GPT-5.1 judge", {c: as_jev_source(gpt[c]) for c in ids})):
        d2 = copy.copy(data)
        d2.case_ids = ids
        d2.classifications = cmap
        for mode in ("economy", "balanced", "accuracy"):
            picks[(name, mode)] = route_all(d2, cfg, mode)
            sc = score_choices(d2, picks[(name, mode)])
            sc["cost_incl_judge_usd"] = round(sc["avg_cost_usd"] + judge_cost[name], 6)
            sc["latency_incl_judge_s"] = round(sc["avg_latency_s"] + judge_lat[name], 2)
            routing[f"{name} · {mode}"] = sc

    # Paired per-case difference (GPT-5.1 judge minus Jev) with a bootstrap 95% interval
    import random
    paired = {}
    for mode in ("economy", "balanced", "accuracy"):
        a, b = picks[("Jev", mode)], picks[("GPT-5.1 judge", mode)]
        diff = [data.by_case[c][b[c]].score - data.by_case[c][a[c]].score for c in ids]
        rng = random.Random(0)
        boot = sorted(sum(rng.choice(diff) for _ in diff) / len(diff) for _ in range(5000))
        paired[mode] = {"gpt_judge_better": sum(x > 0 for x in diff), "worse": sum(x < 0 for x in diff),
                        "same": sum(x == 0 for x in diff), "mean_diff": round(sum(diff) / len(diff), 3),
                        "ci95": [round(boot[125], 3), round(boot[4874], 3)]}
    return {"n_cases": len(ids), "judges": res, "agreement": {k: f"{v}/{len(ids)}" for k, v in agree.items()},
            "gpt_difficulty_confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
            "routing": routing, "paired": paired, "total_gpt_cost_usd": round(sum(gpt_cost), 4)}


def to_md(r: dict[str, Any]) -> str:
    L = [f"# Jev vs GPT-5.1 as the router's judge ({r['n_cases']} cases)", "",
         "Same input state, same seven questions, same action thresholds and the same leave-one-case-out router; "
         "only the judge differs.", "", "## Judging the query", "",
         "| judge | query type | difficulty exact | difficulty ±1 | action | median latency s | cost per call $ |",
         "|---|---|---|---|---|---|---|"]
    for name, h in r["judges"].items():
        L.append(f"| {name} | {h['type_acc']:.0%} | {h['difficulty_acc']:.0%} | {h['difficulty_within_one']:.0%} | "
                 f"{h['action_acc']:.0%} | {h['median_latency_s']} | {h['cost_per_call_usd']:.6f} |")
    L += ["", f"Agreement Jev vs GPT-5.1: {', '.join(f'{k} {v}' for k, v in r['agreement'].items())}.", "",
          "GPT-5.1 difficulty (label -> predicted): " + ", ".join(f"{k} {v}" for k, v in
                                                                 r["gpt_difficulty_confusion"].items()), "",
          "## What the router does with each judge's output", "",
          "| judge · mode | mean score /4 | full marks | answer cost $ | cost incl. judge $ | latency incl. judge s |"
          " regret |", "|---|---|---|---|---|---|---|"]
    for name, s in r["routing"].items():
        L.append(f"| {name} | {s['mean_score_0_4']:.2f} | {s['correct_rate']:.0%} | {s['avg_cost_usd']:.5f} | "
                 f"{s['cost_incl_judge_usd']:.5f} | {s['latency_incl_judge_s']} | {s['mean_regret']:.2f} |")
    L += ["", "Per case, GPT-5.1 judge vs Jev judge (better / worse / same; mean score difference, bootstrap 95% CI):", ""]
    for mode, d in r["paired"].items():
        L.append(f"- {mode}: {d['gpt_judge_better']} / {d['worse']} / {d['same']}; {d['mean_diff']:+.2f} "
                 f"[{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]")
    L += ["", f"Total GPT-5.1 judging spend: ${r['total_gpt_cost_usd']}.",
          "Jev cost per call uses the listed $0.042 per million input tokens. The action thresholds were "
          "calibrated on Jev's validation outputs, which may favour Jev on the action column."]
    return "\n".join(L) + "\n"


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--max-cost", type=float, default=1.0)
    args = ap.parse_args()

    cases = {c.case_id: c for c in load_all()}
    done = load_cache()
    todo = [c for cid, c in cases.items() if cid not in done]
    est = len(todo) * (EST_IN * PRICE_IN + EST_OUT * PRICE_OUT) / 1e6
    print(f"{len(done)} cached, {len(todo)} to run; estimated cost ${est:.2f} (cap ${args.max_cost:.2f})")
    if args.dry_run:
        return 0
    if not done and args.report_only:
        print("nothing cached yet")
        return 1
    if todo and not args.report_only:
        llm = make_llm()
        spent = sum(call_cost(c) for c in done.values())
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a", encoding="utf-8") as fh:
            for i, case in enumerate(todo, 1):
                if spent >= args.max_cost:
                    print(f"cost cap reached at ${spent:.3f}; stopping")
                    break
                try:
                    cls, _ = classify(llm, case)
                except Exception as exc:
                    print(f"  {case.case_id}: failed ({type(exc).__name__}: {str(exc)[:120]})")
                    continue
                spent += call_cost(cls)
                done[case.case_id] = cls
                fh.write(json.dumps({"case_id": case.case_id, "classification": cls.to_dict()}, default=str) + "\n")
                fh.flush()
                print(f"  [{i}/{len(todo)}] {case.case_id}: {cls.query_type.label} / {cls.difficulty.label} "
                      f"{cls.latency_seconds}s ${call_cost(cls):.4f} (total ${spent:.3f})")
    if not done:
        print("no successful calls; nothing to report")
        return 1
    r = report(cases, done)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    (OUT / "report.md").write_text(to_md(r), encoding="utf-8")
    print(to_md(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
