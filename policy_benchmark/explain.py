"""Walk chosen cases through the whole pipeline and write what happened at each step.

    python -m policy_benchmark explain CV-H05 TC-D01          # specific cases
    python -m policy_benchmark explain --examples             # the cases shown in the deck

For each case: the input and labels, the stage-1 pixel features, Jev's seven
answers, the action rule, each router mode's scoring table (expected quality,
risk, cost, latency for every model) and pick, what every policy answered and
whether it was right, and every pool model's answer. Everything comes from the
committed caches through the same code as `report`, so no model is called and
the numbers match results/per_case.csv.

Writes results/examples/<case_id>.md, results/examples/README.md (all cases) and
results/examples/examples.json (the same data, for slides and tables).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Any, Optional

from jev_router.actions import decide_action
from jev_router.policy import RoutingPolicy
from jev_router.schemas import QueryClassification
from policy_benchmark.common import Case
from policy_benchmark.policies import POLICY_LABELS, ModelAnswer, Pick
from policy_benchmark.report import Evaluation, evaluate

# Cases shown in the midterm deck (slides 21-24).
DECK_EXAMPLES = ["CV-H05", "TC-D01", "CV-X04", "TC-D05"]
TOP_N = 6  # candidates shown per router mode


def _verdict(case: Case, o) -> str:
    if o is None:
        return "-"
    if o.status in ("declined", "error", "missing", "unread", "abstained"):
        return o.status
    if case.query_type == "cross_view_matching":
        return "same" if o.pred_same else "different"
    if o.pred_same is False:
        return "different place"
    return "same place, " + ("changed" if o.pred_changed else "unchanged")


def _truth(case: Case) -> str:
    if case.expected_behavior == "abstain":
        return "should abstain"
    if case.query_type == "cross_view_matching":
        return "same" if case.same_building else "different"
    if case.same_building is False:
        return "different place"
    return "same place, " + ("changed" if case.changed else "unchanged")


def _money(x: Optional[float]) -> str:
    return "-" if x is None else f"${x:.5f}"


def _secs(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.1f}s"


def case_record(ev: Evaluation, case: Case) -> dict[str, Any]:
    i = ev.cases.index(case)
    ctx = ev.ctx
    cls_row = ctx.classification(case)
    cls = QueryClassification.from_dict(cls_row["classification"])
    raw = cls_row["classification"]
    action = decide_action(cls, ctx.routing, None)
    policy = RoutingPolicy(ctx.registry, ctx.routing)
    answers: dict[str, ModelAnswer] = ev.answers[case.case_id]
    budget = ev.cfg["router"].get("budget_usd")

    modes = {}
    for m in ev.cfg["router"]["modes"]:
        d = policy.route(cls, len(case.images), m, budget)
        ranked_keys = [k for k in [d.selected_key, *d.fallback_keys] if k]
        elig = sorted((c for c in d.candidates if c.eligible),
                      key=lambda c: (c.key not in ranked_keys, ranked_keys.index(c.key) if c.key in ranked_keys else 0,
                                     -(c.utility if c.utility is not None else c.adjusted_quality or 0)))
        rows = []
        for c in elig[:TOP_N]:
            a = answers.get(c.key)
            rows.append({"model": c.key, "expected_quality": c.expected_quality, "unsupported_rate": c.unsupported_rate,
                         "adjusted_quality": c.adjusted_quality, "utility": c.utility, "est_cost_usd": c.est_cost_usd,
                         "est_latency_s": c.est_latency_seconds, "actual": _verdict(case, a.outcome if a else None),
                         "actual_correct": bool(a and a.outcome and a.outcome.correct)})
        modes[m] = {"selected": d.selected_key, "fallbacks": d.fallback_keys, "rationale": d.rationale,
                    "warnings": d.warnings, "n_eligible": sum(c.eligible for c in d.candidates),
                    "n_candidates": len(d.candidates), "table": rows}

    policies = []
    for name, picks in ev.picks.items():
        p: Pick = picks[i]
        policies.append({"policy": name, "label": POLICY_LABELS.get(name, name), "model": p.model,
                         "action": p.action, "attempts": p.attempts, "verdict": _verdict(case, p.outcome),
                         "correct": p.outcome.correct, "cost_usd": p.cost, "latency_s": p.latency})

    models = []
    for k, a in sorted(answers.items(), key=lambda kv: (kv[1].cost or 0)):
        models.append({"model": k, "model_id": ctx.registry.get(k)["model_id"] if k in ctx.registry.keys() else k,
                       "verdict": _verdict(case, a.outcome), "correct": bool(a.outcome and a.outcome.correct),
                       "cost_usd": a.cost, "latency_s": a.latency, "answer": a.text})
    ok = [m for m in models if m["verdict"] not in ("error", "missing", "unread")]
    right = [m for m in ok if m["correct"]]
    return {
        "case_id": case.case_id, "query_type": case.query_type, "split": case.split, "difficulty": case.difficulty,
        "buildings": case.buildings, "images": case.images, "question": case.question, "truth": _truth(case),
        "labels": case.labels, "rationale": case.meta.get("rationale", ""),
        "features": (raw.get("input_features") or {}).get("pair", {}),
        "jev": {"query_type": raw["query_type"]["label"], "query_type_p": raw["query_type"]["probabilities"],
                "difficulty": raw["difficulty"]["label"], "difficulty_p": raw["difficulty"]["probabilities"],
                "visual_expertise": raw["visual_expertise"]["label"],
                "needs_image_retrieval": raw["needs_image_retrieval"], "needs_pair_verification": raw["needs_pair_verification"],
                "needs_external_tools": raw["needs_external_tools"], "answerable_from_inputs": raw["answerable_from_inputs"],
                "latency_s": cls_row.get("wall_seconds")},
        "action": {"action": action.action, "reasons": action.reasons, "prompt_note": action.prompt_note},
        "modes": modes, "policies": policies, "models": models,
        "agreement": {"n_models": len(ok), "n_correct": len(right),
                      "verdicts": dict(Counter(m["verdict"] for m in ok)),
                      "cheapest_correct": min(right, key=lambda m: m["cost_usd"] or 0)["model"] if right else None},
    }


def to_markdown(r: dict[str, Any]) -> str:
    L = [f"## {r['case_id']} ({r['query_type']}, {r['split']}, labelled {r['difficulty']})", "",
         f"**Question:** {r['question']}", "",
         f"**Images:** {' | '.join(r['images'])}  ", f"**Buildings:** {', '.join(r['buildings'])}  ",
         f"**Correct answer:** {r['truth']}" + (f"  \n**Why it is hard:** {r['rationale']}" if r['rationale'] else ""), ""]
    f = r["features"]
    if f:
        kp = f.get("keypoints") or {}
        L += ["### 1. Pixel features (local, free)", "",
              f"colour-histogram similarity {f.get('histogram_similarity')}, perceptual-hash similarity "
              f"{f.get('dhash_similarity')}, SIFT {kp.get('good_matches')} good matches -> {kp.get('inliers')} "
              f"geometric inliers (ratio {kp.get('inlier_ratio')}), viewpoint **{f.get('viewpoint_alignment')}**, "
              f"brightness gap {f.get('brightness_gap')}, EXIF year gap {f.get('exif_year_gap')}.", ""]
    j = r["jev"]
    dp = ", ".join(f"{k} {v:.2f}" for k, v in j["difficulty_p"].items())
    L += ["### 2. Jev classification", "",
          f"query type **{j['query_type']}** (p={j['query_type_p'][j['query_type']]:.2f}); difficulty **{j['difficulty']}** ({dp}); "
          f"expertise {j['visual_expertise']}; P(needs pair verification)={j['needs_pair_verification']:.2f}, "
          f"P(needs retrieval)={j['needs_image_retrieval']:.2f}, P(needs tools)={j['needs_external_tools']:.2f}, "
          f"P(answerable)={j['answerable_from_inputs']:.2f}. Jev + features took {j['latency_s']}s.", "",
          "### 3. Action", "", f"**{r['action']['action']}**: " + " ".join(r["action"]["reasons"]), ""]
    L += ["### 4. Router: scoring table per mode", "",
          "Expected quality is the registry's score for this query type, weighted by Jev's difficulty probabilities. "
          "'Actual' is what that model really answered on this case.", ""]
    for m, d in r["modes"].items():
        L += [f"**{m}** -> picks **{d['selected']}** (fallbacks: {', '.join(d['fallbacks']) or 'none'}; "
              f"{d['n_eligible']} of {d['n_candidates']} models eligible)", "",
              "| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |",
              "|---|---|---|---|---|---|---|---|"]
        for t in d["table"]:
            mark = "✓" if t["actual_correct"] else "✗"
            util = "-" if t["utility"] is None else f"{t['utility']:.3f}"
            L.append(f"| {t['model']} | {t['expected_quality']:.3f} | {t['unsupported_rate']:.3f} | {t['adjusted_quality']:.3f} | "
                     f"{util} | {_money(t['est_cost_usd'])} | {_secs(t['est_latency_s'])} | {t['actual']} {mark} |")
        L.append("")
    L += ["### 5. Every policy on this case", "", "| policy | model | answer | right? | cost | latency |", "|---|---|---|---|---|---|"]
    for p in r["policies"]:
        tried = f" (tried {', '.join(p['attempts'])})" if len(p["attempts"]) > 1 else ""
        L.append(f"| {p['label']} | {p['model'] or '-'}{tried} | {p['verdict']} | {'✓' if p['correct'] else '✗'} | "
                 f"{_money(p['cost_usd'])} | {_secs(p['latency_s'])} |")
    a = r["agreement"]
    L += ["", f"### 6. All {a['n_models']} pool models (cheapest first)", "",
          f"{a['n_correct']} of {a['n_models']} right; verdicts: " + ", ".join(f"{k} {v}" for k, v in a["verdicts"].items())
          + f"; cheapest right model: {a['cheapest_correct'] or 'none'}.", "",
          "| model | answer | right? | cost | latency | first words |", "|---|---|---|---|---|---|"]
    for m in r["models"]:
        txt = " ".join(m["answer"].split())[:160].replace("|", "/")
        L.append(f"| {m['model']} | {m['verdict']} | {'✓' if m['correct'] else '✗'} | {_money(m['cost_usd'])} | "
                 f"{_secs(m['latency_s'])} | {txt} |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m policy_benchmark explain")
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--examples", action="store_true", help="the cases shown in the deck: " + " ".join(DECK_EXAMPLES))
    args = ap.parse_args(argv)
    ids = list(dict.fromkeys(args.cases + (DECK_EXAMPLES if args.examples or not args.cases else [])))
    ev = evaluate()
    by_id = {c.case_id: c for c in ev.cases}
    missing = [c for c in ids if c not in by_id]
    if missing:
        raise SystemExit(f"unknown or unclassified case(s): {', '.join(missing)}")
    out = ev.cfg["results_dir"] / "examples"
    out.mkdir(parents=True, exist_ok=True)
    records = [case_record(ev, by_id[c]) for c in ids]
    parts = []
    for r in records:
        md = to_markdown(r)
        (out / f"{r['case_id']}.md").write_text(md, encoding="utf-8")
        parts.append(md)
    (out / "README.md").write_text("# Example cases, step by step\n\nGenerated by `python -m policy_benchmark explain`; "
                                   "do not edit by hand.\n\n" + "\n".join(parts), encoding="utf-8")
    (out / "examples.json").write_text(json.dumps(records, indent=1, default=str), encoding="utf-8")
    print(f"wrote {len(records)} case(s) to {out}")
    return 0
