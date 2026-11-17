"""Score every policy from the caches and write the results.

    python -m policy_benchmark report

Needs no API keys and no image folder: everything comes from the committed
caches. Writes to policy_benchmark/results/:
  summary.csv      one row per policy x query type x split
  per_case.csv     what each policy picked for each case, and whether it was right
  paired.csv       headline policy minus each other policy, same cases, with 95% intervals
  report.md        the tables for the presentation, examples and limitations
  run_meta.json    what was run (pool, config hashes, counts)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from jev_router.policy import RoutingPolicy
from jev_router.registry import REGISTRY_PATH, ROUTING_PATH
from policy_benchmark.collect import Context
from policy_benchmark.common import QUERY_TYPES, Case, JsonlCache, load_cases, load_config, read_csv, write_csv
from policy_benchmark.extract import Reader
from policy_benchmark.metrics import correctness_vector, cost_vector, paired_diff_ci, summarize
from policy_benchmark.policies import (POLICY_LABELS, ModelAnswer, Pick, baseline_models, model_answers,
                                       oracle_pick, router_pick, _fixed)


@dataclass
class Evaluation:
    cfg: dict[str, Any]
    ctx: Context
    cases: list[Case]                              # cases with a classification
    picks: dict[str, list[Pick]]                   # policy -> aligned with cases
    answers: dict[str, dict[str, ModelAnswer]]     # case_id -> model -> answer
    baselines: dict[str, Optional[str]]
    skipped: list[str]                             # case IDs without a classification


def evaluate(cfg: Optional[dict[str, Any]] = None) -> Evaluation:
    cfg = cfg or load_config()
    ctx = Context(cfg, cfg["router"]["classifier"], need_images=False)
    reader = Reader(cfg)
    policy = RoutingPolicy(ctx.registry, ctx.routing)
    base = baseline_models(policy, ctx.pool)
    budget = cfg["router"].get("budget_usd")
    modes = cfg["router"]["modes"]
    cases, skipped = [], []
    picks: dict[str, list[Pick]] = {f"jev_{m}": [] for m in modes}
    picks.update({k: [] for k in base})
    picks["oracle"] = []
    answers: dict[str, dict[str, ModelAnswer]] = {}
    for case in load_cases(cfg):
        cls_row = ctx.classification(case)
        if cls_row is None:
            skipped.append(case.case_id)
            continue
        resp, err = {}, {}
        for key in ctx.pool:
            rk = ctx.resp_key(case, key, cls_row)
            if ctx.resp_cache.get(rk):
                resp[key] = ctx.resp_cache.get(rk)
            elif ctx.err_cache.get(rk):
                err[key] = ctx.err_cache.get(rk)
        ans = model_answers(case, resp, err, reader)
        answers[case.case_id] = ans
        cases.append(case)
        for m in modes:
            picks[f"jev_{m}"].append(router_pick(m, case, cls_row, policy, ctx.routing, ans, budget))
        for name, key in base.items():
            picks[name].append(_fixed(name, key, ans, case))
        picks["oracle"].append(oracle_pick(case, ans))
    return Evaluation(cfg, ctx, cases, picks, answers, base, skipped)


def _sel(ev: Evaluation, qt: str, split: str, metrics_only: bool = True) -> list[int]:
    return [i for i, c in enumerate(ev.cases) if c.query_type == qt and (split == "all" or c.split == split)
            and (c.in_metrics or not metrics_only)]


def _file_hash(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _fmt(x, pct=True, nd=0) -> str:
    if x is None or x == "":
        return "–"
    return f"{x * 100:.{nd}f}%" if pct else f"{x}"


def _usd(x) -> str:
    return "–" if x is None else (f"${x:.5f}" if x < 0.01 else f"${x:.4f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m policy_benchmark report")
    ap.parse_args(argv)
    cfg = load_config()
    ev = evaluate(cfg)
    out = cfg["results_dir"]
    out.mkdir(parents=True, exist_ok=True)
    seed, nb = cfg["seed"], cfg["bootstrap_resamples"]
    headline = f"jev_{cfg['router']['headline_mode']}"
    policies = list(ev.picks)

    # ------------------------------------------------------------ per case
    rows = []
    for i, c in enumerate(ev.cases):
        for p in policies:
            pk = ev.picks[p][i]
            o = pk.outcome
            rows.append({"case_id": c.case_id, "query_type": c.query_type, "split": c.split,
                         "in_metrics": c.in_metrics, "expected_behavior": c.expected_behavior,
                         "same_building": c.labels.get("same_building"), "changed": c.labels.get("changed", ""),
                         "policy": p, "model": pk.model or "", "action": pk.action or "", "attempts": "|".join(pk.attempts),
                         "status": o.status, "pred_same": o.pred_same, "pred_changed": o.pred_changed,
                         "correct": o.correct, "cost_usd": round(pk.cost, 6), "cost_estimated": pk.cost_estimated,
                         "latency_s": round(pk.latency, 3), "form": json.dumps(o.form)})
    write_csv(out / "per_case.csv", rows)

    # ------------------------------------------------------------ summary
    summary = []
    for qt in QUERY_TYPES:
        for split in ("all", "dev", "heldout"):
            idx = _sel(ev, qt, split)
            if not idx:
                continue
            for p in policies:
                s = summarize([ev.cases[i] for i in idx], [ev.picks[p][i] for i in idx], seed, nb)
                summary.append({"query_type": qt, "split": split, "policy": p, "label": POLICY_LABELS.get(p, p), **s})
    write_csv(out / "summary.csv", summary)

    # ------------------------------------------------------------ paired vs headline
    paired = []
    for qt in QUERY_TYPES:
        idx = _sel(ev, qt, "all")
        if not idx or headline not in ev.picks:
            continue
        h = [ev.picks[headline][i] for i in idx]
        for p in policies:
            if p == headline:
                continue
            o = [ev.picks[p][i] for i in idx]
            d, lo, hi = paired_diff_ci(correctness_vector(h), correctness_vector(o), seed, nb)
            cd, clo, chi = paired_diff_ci(cost_vector(h), cost_vector(o), seed, nb)
            paired.append({"query_type": qt, "headline": headline, "versus": p, "n": len(idx),
                           "accuracy_diff": d, "accuracy_diff_ci_low": lo, "accuracy_diff_ci_high": hi,
                           "cost_diff_usd": cd, "cost_diff_ci_low": clo, "cost_diff_ci_high": chi})
    write_csv(out / "paired.csv", paired)

    # ------------------------------------------------------------ meta
    cls_sources = Counter(ev.ctx.classification(c)["classification"]["source"] for c in ev.cases)
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "headline_policy": headline, "baseline_models": ev.baselines, "pool": ev.ctx.pool,
        "classifier": ev.ctx.mode, "image_aware": ev.ctx.image_aware, "classification_sources": dict(cls_sources),
        "routing_yaml_sha": _file_hash(ROUTING_PATH), "registry_sha": _file_hash(REGISTRY_PATH),
        "registry_generated_at": ev.ctx.registry.data.get("generated_at"),
        "reader_model": cfg["reader"]["model_id"], "reader_prompt_version": cfg["reader"]["prompt_version"],
        "n_cases_scored": len(ev.cases), "cases_without_classification": ev.skipped,
        "seed": seed, "bootstrap_resamples": nb,
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render(ev, summary, paired, meta, headline), encoding="utf-8")
    print(f"wrote {out}/report.md, summary.csv, per_case.csv, paired.csv ({len(ev.cases)} cases scored"
          + (f"; {len(ev.skipped)} not yet classified" if ev.skipped else "") + ")")
    return 0


# ---------------------------------------------------------------------------- markdown
def render(ev: Evaluation, summary: list[dict], paired: list[dict], meta: dict, headline: str) -> str:
    S = {(r["query_type"], r["split"], r["policy"]): r for r in summary}
    pols = list(ev.picks)
    L = [f"# Policy benchmark results",
         "",
         f"Generated {meta['generated_at']}. Headline policy (pre-registered): **{POLICY_LABELS[headline]}**. "
         f"Router used exactly as configured (`config/routing.yaml` {meta['routing_yaml_sha']}, registry "
         f"{meta['registry_sha']} built {meta['registry_generated_at']}). Classifier: {meta['classifier']}"
         f"{' (image-aware)' if meta['image_aware'] else ''}; sources {meta['classification_sources']}.",
         "",
         "Baselines: " + ", ".join(f"{POLICY_LABELS[k]} = `{v}`" for k, v in ev.baselines.items()) + ".",
         f"Pool ({len(ev.ctx.pool)} models): " + ", ".join(f"`{k}`" for k in ev.ctx.pool) + ".",
         ""]
    if ev.skipped:
        L += [f"> **Incomplete:** {len(ev.skipped)} case(s) have no classification yet and are not scored.", ""]

    for qt, title in (("cross_view_matching", "Cross-view matching"), ("temporal_comparison", "Time comparison")):
        if not any(k[0] == qt for k in S):
            continue
        n = S[(qt, "all", pols[0])]["n"]
        L += [f"## {title} (all {n} scored cases)", "",
              "| Policy | Accuracy [95% CI] | Coverage | Acc. when answering | Cost / request | Latency median / p95 | Models used |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for p in pols:
            r = S[(qt, "all", p)]
            L.append(f"| {r['label']} | {_fmt(r['accuracy'])} [{_fmt(r['accuracy_ci_low'])}, {_fmt(r['accuracy_ci_high'])}] "
                     f"| {_fmt(r['coverage'])} | {_fmt(r['selective_accuracy'])} | {_usd(r['mean_cost_usd'])}"
                     f"{'*' if r['n_cost_estimated'] else ''} | {r['median_latency_s']}s / {r['p95_latency_s']}s "
                     f"| {r['models_used'].replace('|', ', ')} |")
        L += ["", "\\* includes costs estimated from registry prices (the GPT-5.1 slot uses the direct OpenAI API, "
              "so no OpenRouter usage cost is reported for it).", ""]
        if qt == "cross_view_matching":
            L += ["| Policy | Precision (same) | Recall (same) | F1 | False match on hard negatives |",
                  "| --- | --- | --- | --- | --- |"]
            for p in pols:
                r = S[(qt, "all", p)]
                L.append(f"| {r['label']} | {_fmt(r['precision_same'])} | {_fmt(r['recall_same'])} | {_fmt(r['f1_same'])} "
                         f"| {_fmt(r['hard_negative_false_match_rate'])} (n={r['n_hard_negatives']}) |")
        else:
            r0 = S[(qt, "all", pols[0])]
            L += [f"Step 1 = same-building decision; step 2 = change decision, scored only on truly-same pairs the "
                  f"answer also treated as same. Changed pairs in metrics: n={r0['n_changed']} → change detection "
                  f"{r0['changed_detected_note'] or 'reported'}.", "",
                  "| Policy | Step 1 matching acc. | Different building noticed | Step 2 change acc. (n) | False-change rate on unchanged | Correct abstention | Over-refusal |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
            for p in pols:
                r = S[(qt, "all", p)]
                L.append(f"| {r['label']} | {_fmt(r['step1_matching_accuracy'])} | {_fmt(r['different_building_detected'])} "
                         f"(n={r['n_different_building']}) | {_fmt(r['step2_change_accuracy'])} ({r['step2_n']}) "
                         f"| {_fmt(r['false_change_rate'])} (n={r['n_unchanged']}) | {_fmt(r['abstain_correct_rate'])} "
                         f"(n={r['n_should_abstain']}) | {_fmt(r['over_refusal_rate'])} |")
        L.append("")

    L += ["## By split", "", "Nothing was tuned on either split; both are shown. The final report tunes on dev only.", "",
          "| Query type | Policy | Dev acc. (n) | Held-out acc. (n) | Dev cost | Held-out cost |", "| --- | --- | --- | --- | --- | --- |"]
    for qt in QUERY_TYPES:
        for p in pols:
            d, h = S.get((qt, "dev", p)), S.get((qt, "heldout", p))
            if d and h:
                L.append(f"| {qt} | {POLICY_LABELS[p]} | {_fmt(d['accuracy'])} ({d['n']}) | {_fmt(h['accuracy'])} ({h['n']}) "
                         f"| {_usd(d['mean_cost_usd'])} | {_usd(h['mean_cost_usd'])} |")
    L += ["", f"## Headline vs. each other policy (same cases, paired)", "",
          "| Query type | Versus | Accuracy difference [95% CI] | Cost difference per request [95% CI] |", "| --- | --- | --- | --- |"]
    for r in paired:
        L.append(f"| {r['query_type']} | {POLICY_LABELS[r['versus']]} | {_pp(r['accuracy_diff'])} "
                 f"[{_pp(r['accuracy_diff_ci_low'])}, {_pp(r['accuracy_diff_ci_high'])}] | {_sd(r['cost_diff_usd'])} "
                 f"[{_sd(r['cost_diff_ci_low'])}, {_sd(r['cost_diff_ci_high'])}] |")
    L += ["", "Positive accuracy difference = headline more accurate; negative cost difference = headline cheaper.", ""]

    L += _router_section(ev) + _examples_section(ev) + _handcheck_section(ev) + _limitations()
    return "\n".join(L) + "\n"


def _pp(x) -> str:
    return "–" if x is None else f"{x * 100:+.1f} pts"


def _sd(x) -> str:
    return "–" if x is None else f"{'+' if x >= 0 else '−'}${abs(x):.5f}"


def _router_section(ev: Evaluation) -> list[str]:
    L = ["## What the router did", "", "| Case type | Jev's top query type | Action | n |", "| --- | --- | --- | --- |"]
    cnt: Counter = Counter()
    for c in ev.cases:
        if not c.in_metrics:
            continue
        cls = ev.ctx.classification(c)["classification"]
        from jev_router.actions import decide_action
        from jev_router.schemas import QueryClassification
        act = decide_action(QueryClassification.from_dict(cls), ev.ctx.routing, None).action
        cnt[(c.query_type, cls["query_type"]["label"], act)] += 1
    for (qt, jt, act), n in sorted(cnt.items()):
        L.append(f"| {qt} | {jt}{'' if jt == qt else ' ⚠'} | {act} | {n} |")
    return L + [""]


def _examples_section(ev: Evaluation) -> list[str]:
    ex = [i for i, c in enumerate(ev.cases) if c.query_type == "temporal_comparison" and (c.changed or not c.in_metrics)]
    if not ex:
        return []
    L = ["## Change examples (shown, not all in the metrics)", "",
         "Cases marked *example only* use pilot images whose original source is unknown.", ""]
    for i in ex:
        c = ev.cases[i]
        L += [f"### {c.case_id} ({'in metrics' if c.in_metrics else 'example only'}): {c.images[0]} → {c.images[1]}",
              f"Label: same building = {c.labels.get('same_building')}, changed = {c.labels.get('changed')}"
              + (f". Real change: {c.labels.get('true_change')}" if c.labels.get("true_change") else ""), ""]
        seen = set()
        for p in ev.picks:
            pk = ev.picks[p][i]
            if not pk.model or (pk.model in seen):
                continue
            seen.add(pk.model)
            users = [POLICY_LABELS[q] for q in ev.picks if ev.picks[q][i].model == pk.model]
            text = ev.answers[c.case_id][pk.model].text.replace("\n", " ")
            L.append(f"- **{pk.model}** ({', '.join(users)}): reader form {pk.outcome.form or '–'}, "
                     f"{'correct' if pk.outcome.correct else 'wrong'}. “{text[:350]}{'…' if len(text) > 350 else ''}”")
        L.append("")
    return L


def _handcheck_section(ev: Evaluation) -> list[str]:
    d = ev.cfg["results_dir"] / "handcheck"
    L = ["## Hand checks", ""]
    f1, f2 = d / "reader_sample.csv", d / "changed_answers.csv"
    if f1.exists():
        rows = [r for r in read_csv(f1) if r.get("human_same_place") and r.get("human_changed")]
        if rows:
            agree = sum(r["human_same_place"] == r["reader_same_place"] and r["human_changed"] == r["reader_changed"]
                        for r in rows)
            L.append(f"- Reader vs. person on {len(rows)} sampled answers: both fields agree on {agree}/{len(rows)} "
                     f"({agree / len(rows):.0%}).")
        else:
            L.append(f"- Reader sample exported ({f1.name}) but not filled in yet.")
    else:
        L.append("- Reader sample not exported yet (`python -m policy_benchmark handcheck`).")
    if f2.exists():
        rows = [r for r in read_csv(f2) if r.get("human_named_real_change")]
        if rows:
            said_changed = [r for r in rows if r["reader_changed"] == "yes"]
            wrong = sum(r["human_named_real_change"] == "no" for r in said_changed)
            invented = sum(r.get("human_invented_change") == "yes" for r in rows)
            L.append(f"- Changed pairs, {len(rows)} answers checked: of {len(said_changed)} that said 'changed', "
                     f"{wrong} named the wrong change (right verdict, wrong reason); {invented} invented a structural change.")
        else:
            L.append(f"- Changed-pair answers exported ({f2.name}) but not filled in yet.")
    return L + [""]


def _limitations() -> list[str]:
    return ["## Limitations", "",
            "- **Small samples.** About 50 cases per query type; intervals are wide. Treat differences inside the intervals as ties.",
            "- **Change detection is not yet measurable.** Only one changed pair has a known image source; the others are examples.",
            "- **Reader.** Time-comparison verdicts come from a blind reader model, not from the answering model; its "
            "error rate is estimated from the hand-checked sample.",
            "- **Right verdict, wrong reason.** The changed/unchanged verdict does not check *which* change was named; "
            "the hand check estimates how often that happens.",
            "- **'Not stated' counts as 'same'.** The router's prompt presupposes the same place, so most answers never say it; "
            "on different-building pairs that counts as a miss.",
            "- **Landscaping.** Labels count deliberate landscaping as change; the router's prompt tells models to treat "
            "vegetation as temporary.",
            "- **GPT-5.1 cost is estimated** (direct OpenAI API: tokens × listed price), not taken from OpenRouter usage.",
            "- **Jev cost** (TypeSafe) is not included in the router's cost; its latency is.",
            "- **Router quality estimates** come from round 1 (other images, LLM-judge scores); none of these cases informed them.",
            "- **Inputs** are upright, GPS-free copies (≤2048 px). The router itself ignores EXIF orientation; production "
            "phone photos could reach models sideways.",
            ""]
