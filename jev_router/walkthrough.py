"""Per-case decision walkthrough and comparison with a frontier model, from saved results only.

Everything here is read from files the offline evaluation already wrote, so it
costs nothing and needs no API key:

  * results/classifications/<tag>.jsonl   Jev's cached answers per case
  * results/offline_routing_traces.jsonl  the router's table per case and mode,
                                          built leave-one-case-out (the case's
                                          own grades were hidden when routing it)
  * results/offline_eval_rows.csv         what each strategy's pick scored
  * results/graded/*.jsonl                every model's graded answer per case

`case_walkthrough` turns one case into a list of steps (input -> pair features
-> Jev -> action rule -> router -> outcome), each with the numbers behind the
decision, plus a plain-language analysis. `frontier_comparison` aggregates the
per-case comparison against the frontier model (GPT-5.1) over all cases.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional

from jev_router.actions import action_thresholds, decide_action, recognition_probability, verify_probability
from jev_router.dataset import ROOT, Case
from jev_router.graded import load_graded
from jev_router.schemas import QueryClassification

RESULTS = ROOT / "results"
FRONTIER_KEY = "OPENAI_FRONTIER_VISION"     # GPT-5.1: the frontier ("SOTA") baseline in our pool
STRATEGY_LABELS = {
    "jev_adaptive_economy": "Jev · economy",
    "jev_adaptive_balanced": "Jev · balanced",
    "jev_adaptive_accuracy": "Jev · accuracy",
    "always_strongest": "Always GPT-5.1 (frontier)",
    "always_cheapest": "Always cheapest (Gemma 3 4B)",
    "fixed_task": "Fixed model per task",
    "oracle": "Oracle (hindsight best)",
}
DIFF_ORDER = ("easy", "moderate", "hard")


@dataclass
class OfflineBundle:
    classifications: dict[str, dict[str, Any]]
    traces: dict[tuple[str, str], dict[str, Any]]         # (case_id, mode) -> routing
    rows: dict[tuple[str, str], dict[str, Any]]           # (case_id, strategy) -> eval row
    graded: dict[str, list[Any]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def case_ids(self) -> list[str]:
        return sorted({cid for cid, _ in self.rows})


def load_bundle(tag: str = "jev_img") -> OfflineBundle:
    cls = {}
    path = RESULTS / "classifications" / f"{tag}.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            cls[d["case_id"]] = d["classification"]
    traces = {}
    tpath = RESULTS / "offline_routing_traces.jsonl"
    if tpath.exists():
        for line in tpath.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            if not d.get("learned"):
                traces[(d["case_id"], d["mode"])] = d["routing"]
    rows = {}
    rpath = RESULTS / "offline_eval_rows.csv"
    if rpath.exists():
        with rpath.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows[(r["case_id"], r["strategy"])] = r
    graded = defaultdict(list)
    for g in load_graded():
        graded[g.case_id].append(g)
    mpath = RESULTS / "offline_eval_meta.json"
    meta = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    return OfflineBundle(cls, traces, rows, dict(graded), meta)


def _f(x: Any) -> Optional[float]:
    try:
        return float(x) if x not in (None, "") else None
    except ValueError:
        return None


def entropy_bits(probs: dict[str, float]) -> float:
    return -sum(p * math.log2(p) for p in probs.values() if p > 0)


def _top(probs: dict[str, float]) -> tuple[str, float, Optional[str], float]:
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    first = ranked[0]
    second = ranked[1] if len(ranked) > 1 else (None, 0.0)
    return first[0], first[1], second[0], second[1]


def action_rule_table(c: QueryClassification, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Every rule the action step checks, in order, with the value Jev gave and whether it fired."""
    th = action_thresholds(cfg, c.source)
    p_recog = recognition_probability(c, th)
    p_verify, verify_name = verify_probability(c, th)
    n_images = (c.input_features or {}).get("n_images", 0)
    recognition = p_recog >= th["recognition_threshold"]
    rows = [
        {"rule": "recognition exemption", "condition": f"P(type in {', '.join(th['recognition_types'])}) ≥ "
                                                        f"{th['recognition_threshold']}",
         "value": round(p_recog, 3), "met": recognition,
         "effect": "never decline; no 'outside facts' note"},
        {"rule": "decline", "condition": f"P(answerable) < {th['decline_if_answerable_below']} and "
                                          f"P(tools) < {th['tools_threshold']}",
         "value": f"{c.answerable_from_inputs:.2f} / {c.needs_external_tools:.2f}",
         "met": c.answerable_from_inputs < th["decline_if_answerable_below"]
         and c.needs_external_tools < th["tools_threshold"] and not recognition,
         "effect": "refuse with an explanation; no VLM call"},
        {"rule": "use tools", "condition": f"P(tools) ≥ {th['tools_threshold']}",
         "value": round(c.needs_external_tools, 3), "met": c.needs_external_tools >= th["tools_threshold"],
         "effect": "run the coordinate tool if coordinates were supplied"},
        {"rule": "retrieve", "condition": f"P(retrieval) ≥ {th['retrieval_threshold']}",
         "value": round(c.needs_image_retrieval, 3), "met": c.needs_image_retrieval >= th["retrieval_threshold"],
         "effect": "prompt note (retrieval not built yet)"},
        {"rule": "verify", "condition": f"2 images and {verify_name} ≥ {th['verify_threshold']}",
         "value": round(p_verify, 3), "met": n_images == 2 and p_verify >= th["verify_threshold"],
         "effect": "add the geometric-check note to the prompt"},
        {"rule": "answer", "condition": "no earlier rule fired", "value": "", "met": None,
         "effect": "plain answer"},
    ]
    return rows


def case_walkthrough(case: Case, bundle: OfflineBundle, cfg: dict[str, Any]) -> dict[str, Any]:
    cid = case.case_id
    raw = bundle.classifications.get(cid)
    if raw is None:
        return {"case_id": cid, "available": False}
    c = QueryClassification.from_dict(raw)

    # Step: Jev vs the hidden labels
    qt, qt_p, qt2, qt2_p = _top(c.query_type.probabilities)
    df, df_p, df2, df2_p = _top(c.difficulty.probabilities)
    diff_gap = abs(DIFF_ORDER.index(df) - DIFF_ORDER.index(case.difficulty)) if df in DIFF_ORDER else None
    action = decide_action(c, cfg, case.supplied_evidence)

    # Step: router table per mode (leave-one-case-out traces)
    modes = {}
    for mode in ("economy", "balanced", "accuracy"):
        r = bundle.traces.get((cid, mode))
        if r is None:
            continue
        cands = [x for x in r["candidates"] if x.get("eligible")]
        cands.sort(key=lambda x: -(x.get("adjusted_quality") or -1))
        modes[mode] = {"selected": r["selected_key"], "rationale": r["rationale"], "candidates": cands,
                       "excluded": [x for x in r["candidates"] if not x.get("eligible")]}

    # Step: outcomes per strategy
    outcomes = {}
    for strat in STRATEGY_LABELS:
        row = bundle.rows.get((cid, strat))
        if row:
            outcomes[strat] = {"model": row["model"], "score": _f(row["score"]), "label": row["label"],
                               "unsupported": row["unsupported_claim"] == "True",
                               "cost_usd": _f(row["cost_usd"]), "latency_s": _f(row["latency_seconds"]),
                               "regret": _f(row["regret"])}
    answers = sorted(({"model": g.model_key, "score": g.score, "label": g.label, "unsupported": g.unsupported,
                       "cost_usd": g.cost_usd, "latency_s": g.latency_seconds, "answer": g.response_text}
                      for g in bundle.graded.get(cid, [])), key=lambda a: (-a["score"], a["cost_usd"] or 9))

    analysis = _analyse(case, c, qt, qt_p, qt2, qt2_p, df, df_p, diff_gap, action.action, modes, outcomes, answers)
    return {
        "case_id": cid, "available": True, "classification": c, "action": action,
        "rules": action_rule_table(c, cfg),
        "jev_check": {"type_pred": qt, "type_p": qt_p, "type_runner_up": qt2, "type_runner_up_p": qt2_p,
                      "type_label": case.query_type, "type_correct": qt == case.query_type,
                      "diff_pred": df, "diff_p": df_p, "diff_label": case.difficulty, "diff_gap": diff_gap,
                      "diff_entropy_bits": round(entropy_bits(c.difficulty.probabilities), 2),
                      "action_label": case.expected_action, "action_correct": action.action == case.expected_action},
        "modes": modes, "outcomes": outcomes, "answers": answers, "analysis": analysis,
    }


def _analyse(case, c, qt, qt_p, qt2, qt2_p, df, df_p, diff_gap, action, modes, outcomes, answers) -> list[str]:
    out: list[str] = []
    # 1. Did Jev read the query right?
    if qt == case.query_type:
        out.append(f"Jev read the task correctly: {qt} with P={qt_p:.2f}"
                   + (f" (runner-up {qt2} at {qt2_p:.2f})." if qt2_p >= 0.05 else "."))
    else:
        out.append(f"Jev misread the task: {qt} (P={qt_p:.2f}) but the label is {case.query_type}. The router "
                   f"therefore looked up the wrong cells; see whether the pick still scored well below.")
    if diff_gap == 0:
        out.append(f"Difficulty matched the label ({df}, P={df_p:.2f}).")
    elif diff_gap is not None:
        spread = ", ".join(f"{k} {v:.2f}" for k, v in c.difficulty.probabilities.items())
        out.append(f"Difficulty was {'one level' if diff_gap == 1 else 'two levels'} off ({df} vs label "
                   f"{case.difficulty}; spread {spread}). Because Q(m) averages over the whole spread, a "
                   f"near-miss only shifts weight between neighbouring cells instead of switching models outright.")
    out.append(f"Action: {action}" + (" — matches the labelled action." if action == case.expected_action
                                       else f" — the label expected {case.expected_action}."))

    # 2. Router pick vs frontier vs oracle
    bal, acc, sota, orc = (outcomes.get(k) for k in ("jev_adaptive_balanced", "jev_adaptive_accuracy",
                                                    "always_strongest", "oracle"))
    if bal and sota and bal["score"] is not None and sota["score"] is not None:
        cost_ratio = (sota["cost_usd"] / bal["cost_usd"]) if bal["cost_usd"] and sota["cost_usd"] else None
        verdict = ("matched" if bal["score"] == sota["score"] else
                   "beat" if bal["score"] > sota["score"] else "fell short of")
        msg = (f"Balanced mode picked {bal['model']} (score {bal['score']:.0f}/4), which {verdict} GPT-5.1 "
               f"({sota['score']:.0f}/4)")
        if cost_ratio:
            msg += f" at {'1/' + format(cost_ratio, '.0f') if cost_ratio >= 1.5 else format(1 / cost_ratio, '.1f') + '×'} of its cost"
        if bal["latency_s"] and sota["latency_s"]:
            msg += f" and {bal['latency_s']:.1f}s vs {sota['latency_s']:.1f}s latency"
        out.append(msg + ".")
    if acc and sota and acc["score"] is not None and acc["model"] != (bal or {}).get("model"):
        out.append(f"Accuracy mode picked {acc['model']} ({acc['score']:.0f}/4).")
    if answers:
        n_full = sum(1 for a in answers if a["score"] >= 4)
        cheapest_full = min((a for a in answers if a["score"] >= 4 and a["cost_usd"]), key=lambda a: a["cost_usd"],
                            default=None)
        out.append(f"{n_full} of {len(answers)} models got full marks"
                   + (f"; the cheapest of them was {cheapest_full['model']} (${cheapest_full['cost_usd']:.5f})."
                      if cheapest_full else "; none did, so this case is hard for every model."))
    if orc and bal and orc["score"] is not None and bal["score"] is not None and orc["score"] > bal["score"]:
        out.append(f"Headroom: a perfect router would have reached {orc['score']:.0f}/4 with {orc['model']}; "
                   f"the gap comes from the score table ({_why_gap(modes, orc['model'])}).")
    return out


def _why_gap(modes, oracle_model) -> str:
    bal = modes.get("balanced")
    if not bal:
        return "no trace"
    for rank, cand in enumerate(bal["candidates"], 1):
        if cand["key"] == oracle_model:
            return (f"its expected quality there was {cand.get('adjusted_quality', 0):.2f}, rank {rank} of "
                    f"{len(bal['candidates'])} — past grades on similar cases undersold it")
    return "it was not eligible in balanced mode"


# ---------------------------------------------------------------- aggregate

def frontier_comparison(bundle: OfflineBundle, cases: dict[str, Case]) -> dict[str, Any]:
    """Per-strategy summary and per-case win/tie/loss against always-GPT-5.1."""
    summary = []
    for strat, label in STRATEGY_LABELS.items():
        rs = [bundle.rows[(cid, strat)] for cid in bundle.case_ids if (cid, strat) in bundle.rows]
        if not rs:
            continue
        scores = [_f(r["score"]) for r in rs]
        costs = [_f(r["cost_usd"]) or 0.0 for r in rs]
        lats = [_f(r["latency_seconds"]) for r in rs if _f(r["latency_seconds"]) is not None]
        summary.append({"strategy": label, "key": strat, "n": len(rs),
                        "mean_score": round(sum(scores) / len(scores), 3),
                        "full_marks_rate": round(sum(s >= 4 for s in scores) / len(scores), 3),
                        "total_cost_usd": round(sum(costs), 5), "mean_cost_usd": sum(costs) / len(costs),
                        "mean_latency_s": round(sum(lats) / len(lats), 2) if lats else None})
    sota = {r["key"]: r for r in summary}.get("always_strongest")
    for r in summary:
        r["score_vs_frontier"] = round(r["mean_score"] / sota["mean_score"], 3) if sota else None
        r["cost_vs_frontier"] = round(r["mean_cost_usd"] / sota["mean_cost_usd"], 4) if sota else None

    h2h = {}
    for strat in ("jev_adaptive_economy", "jev_adaptive_balanced", "jev_adaptive_accuracy"):
        tally = Counter()
        by = defaultdict(Counter)
        for cid in bundle.case_ids:
            a, b = bundle.rows.get((cid, strat)), bundle.rows.get((cid, "always_strongest"))
            if not a or not b:
                continue
            sa, sb = _f(a["score"]), _f(b["score"])
            res = "win" if sa > sb else "loss" if sa < sb else "tie"
            tally[res] += 1
            case = cases.get(cid)
            if case:
                by[f"difficulty: {case.difficulty}"][res] += 1
                by[f"type: {case.query_type}"][res] += 1
        h2h[STRATEGY_LABELS[strat]] = {"overall": dict(tally), "by_group": {k: dict(v) for k, v in sorted(by.items())}}
    return {"summary": summary, "head_to_head": h2h, "meta": bundle.meta}


def jev_confidence_stats(bundle: OfflineBundle, cases: dict[str, Case]) -> dict[str, Any]:
    """Top-1 confidence and the mass left on the other classes, split by right/wrong, plus calibration bins."""
    out = {}
    for head, label_of in (("query_type", lambda c: c.query_type), ("difficulty", lambda c: c.difficulty)):
        right, wrong, rest = [], [], []
        bins = defaultdict(lambda: [0, 0])          # bin -> [n, n_correct]
        for cid, raw in bundle.classifications.items():
            case = cases.get(cid)
            if not case:
                continue
            probs = raw[head]["probabilities"]
            top, p, _, _ = _top(probs)
            ok = top == label_of(case)
            (right if ok else wrong).append(p)
            rest.append(1 - p)
            b = min(int(p * 5), 4)                  # 0-0.2, ..., 0.8-1.0
            bins[b][0] += 1
            bins[b][1] += ok
        n = len(right) + len(wrong)
        out[head] = {
            "n": n, "accuracy": round(len(right) / n, 3) if n else None,
            "mean_top1_when_right": round(sum(right) / len(right), 3) if right else None,
            "mean_top1_when_wrong": round(sum(wrong) / len(wrong), 3) if wrong else None,
            "mean_mass_on_other_classes": round(sum(rest) / len(rest), 3) if rest else None,
            "calibration": [{"confidence_bin": f"{b / 5:.1f}–{(b + 1) / 5:.1f}", "n": v[0],
                             "accuracy": round(v[1] / v[0], 2)} for b, v in sorted(bins.items())],
        }
    return out
