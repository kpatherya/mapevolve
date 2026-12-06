"""Extra Streamlit tabs for the demo: case walkthrough, dataset card, results vs the frontier model.

All three read saved results only (no API calls). Rendered from app.py.
"""

from __future__ import annotations

import json
from collections import Counter

import altair as alt
import pandas as pd
import streamlit as st

from jev_router.dataset import ROOT, Case
from jev_router.walkthrough import (DIFF_ORDER, FRONTIER_KEY, STRATEGY_LABELS, OfflineBundle, case_walkthrough,
                                    frontier_comparison, load_bundle)

STATS = ROOT / "results" / "demo" / "stats.json"
FJ_SUMMARY = ROOT / "results" / "frontier_judge" / "summary.json"
FJ_CACHE = ROOT / "results" / "classifications" / "gpt51_img.jsonl"

GLOSSARY = "Jev = judge · best = strongest = most accurate = highest Q(m) · GPT-5.1 = frontier baseline"

DATASET_INFO = {
    "demo_world": {
        "source": "Wikimedia Commons",
        "link": "https://commons.wikimedia.org",
        "licence": "CC BY / CC BY-SA / PD, per image",
    },
    "gatech_pilot": {
        "source": "Georgia Tech team and archive photos",
        "link": "—",
        "licence": "course use",
    },
}


@st.cache_resource
def bundle() -> OfflineBundle:
    return load_bundle()


@st.cache_data
def gpt_judge() -> dict[str, dict]:
    if not FJ_CACHE.exists():
        return {}
    rows = [json.loads(line) for line in FJ_CACHE.read_text(encoding="utf-8").splitlines()]
    return {r["case_id"]: r["classification"] for r in rows}


def _pct(x):
    return f"{x:.0%}" if x is not None else "–"


# ------------------------------------------------------------------ walkthrough

STEPS = ["All", "Summary", "0–1 · Input", "2 · Jev", "3 · Action", "4 · Router", "5 · Outcome"]


def render_walkthrough(cases: dict[str, Case], cfg: dict) -> None:
    b = bundle()
    st.caption(GLOSSARY + " · leave-one-case-out")
    ids = [cid for cid in b.case_ids if cid in cases]
    fmt = {cid: f"{cid} · {cases[cid].query_type} · {cases[cid].difficulty}" for cid in ids}
    default = ids.index("W-C-co-day-night") if "W-C-co-day-night" in ids else 0
    cid = st.selectbox("Case", ids, index=default, format_func=fmt.get, key="wt-case", label_visibility="collapsed")
    case = cases[cid]
    w = case_walkthrough(case, b, cfg)
    if not w["available"]:
        st.warning("No cached Jev classification for this case.")
        return

    view = st.segmented_control("Step", STEPS, default="All", key="wt-step", label_visibility="collapsed")

    def show(name: str) -> bool:
        return view in (None, "All", name)

    jc = w["jev_check"]
    o = w["outcomes"]

    def pick(k):
        v = o.get(k)
        return f"{v['model']} · {v['score']:.0f}/4 · ${v['cost_usd']:.5f}" if v else "–"

    if show("Summary"):
        st.dataframe(pd.DataFrame([
            ("Query type", f"{jc['type_pred']} ({jc['type_p']:.2f})", jc["type_label"]),
            ("Difficulty", f"{jc['diff_pred']} ({jc['diff_p']:.2f})", jc["diff_label"]),
            ("Action", w["action"].action, jc["action_label"]),
            ("Balanced pick", pick("jev_adaptive_balanced"), ""),
            ("Accuracy pick", pick("jev_adaptive_accuracy"), ""),
            ("GPT-5.1", pick("always_strongest"), ""),
            ("Best in hindsight", pick("oracle"), ""),
        ], columns=["", "result", "label"]), hide_index=True, width="stretch")

    if show("0–1 · Input"):
        st.subheader("0 · Input")
        cols = st.columns(len(case.images) + 1)
        for col, p, lab in zip(cols, case.image_paths(), ["Image A", "Image B"]):
            col.image(str(p), caption=lab, width="stretch")
        with cols[-1]:
            st.markdown(f"**Question:** {case.question}")
            st.markdown(f"**Evidence:** {case.supplied_evidence or '—'}")
            st.caption("Labels are never sent to Jev or the router.")

    c = w["classification"]
    if show("0–1 · Input"):
        st.subheader("1 · Pair features")
        pair = (c.input_features or {}).get("pair")
        if pair:
            kp = pair["keypoints"]
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Viewpoint alignment", pair["viewpoint_alignment"],
                      help="aligned: ≥20 RANSAC inliers and ratio ≥0.4; partially: ≥10 inliers")
            f2.metric("SIFT inliers", f"{kp['inliers']} / {kp['good_matches']}", help="RANSAC inliers / ratio-test matches")
            f3.metric("Colour similarity", pair["histogram_similarity"], help="HSV histogram correlation")
            f4.metric("Brightness gap", pair["brightness_gap"])
            st.caption(f"dHash {pair['dhash_similarity']} · monochrome {pair['any_monochrome']} · "
                       f"EXIF year gap {pair['exif_year_gap']}")
        else:
            st.caption("Single image")

    if show("2 · Jev"):
        st.subheader("2 · Jev")
        j1, j2, j3 = st.columns(3)
        for col, key in ((j1, "query_type"), (j2, "difficulty"), (j3, "visual_expertise")):
            dist = getattr(c, key)
            col.markdown(f"**{key.replace('_', ' ')}**")
            col.dataframe(pd.DataFrame(sorted(dist.probabilities.items(), key=lambda kv: -kv[1]),
                                       columns=["class", "P"]).style.format({"P": "{:.2f}"}).bar(subset=["P"], vmin=0, vmax=1,
                                                                                                 color="#9fd3cb"),
                          hide_index=True, width="stretch")
        st.caption(f"{c.latency_seconds} s · {c.usage.get('input_tokens') if c.usage else '?'} input tokens")
        st.dataframe(pd.DataFrame([{"question": n, "P(yes)": round(getattr(c, n), 3)} for n in (
            "answerable_from_inputs", "needs_external_tools", "needs_image_retrieval", "needs_pair_verification")]),
            hide_index=True, width="stretch")

        g = gpt_judge().get(cid)
        if g:
            st.markdown("**GPT-5.1 on the same input**")
            top = lambda d: max(d, key=d.get)  # noqa: E731
            st.dataframe(pd.DataFrame([
                {"judge": "Jev", "query type": c.query_type.label, "difficulty": c.difficulty.label,
                 "difficulty spread": ", ".join(f"{k} {v:.2f}" for k, v in c.difficulty.probabilities.items()),
                 "P(answerable)": f"{c.answerable_from_inputs:.2f}", "P(tools)": f"{c.needs_external_tools:.2f}",
                 "latency s": f"{c.latency_seconds:.2f}"},
                {"judge": "GPT-5.1", "query type": top(g["query_type"]["probabilities"]),
                 "difficulty": top(g["difficulty"]["probabilities"]),
                 "difficulty spread": ", ".join(f"{k} {v:.2f}" for k, v in g["difficulty"]["probabilities"].items()),
                 "P(answerable)": f"{g['answerable_from_inputs']:.2f}", "P(tools)": f"{g['needs_external_tools']:.2f}",
                 "latency s": f"{g['latency_seconds']:.2f}"},
                {"judge": "label (hidden)", "query type": case.query_type, "difficulty": case.difficulty,
                 "difficulty spread": "", "P(answerable)": "", "P(tools)": "", "latency s": ""},
            ]), hide_index=True, width="stretch")

    if show("3 · Action"):
        st.subheader("3 · Action (first rule that fires)")
        rules = pd.DataFrame(w["rules"])
        rules["met"] = rules["met"].map({True: "yes", False: "no", None: ""})
        rules["value"] = rules["value"].astype(str)
        st.dataframe(rules, hide_index=True, width="stretch")
        st.markdown(f"**{w['action'].action}**")
        if w["action"].prompt_note:
            st.caption("Prompt note: " + w["action"].prompt_note)

    if show("4 · Router"):
        st.subheader("4 · Router")
        mode = st.radio("Mode", ["economy", "balanced", "accuracy"], index=1, horizontal=True, key="wt-mode")
        m = w["modes"].get(mode)
        if m:
            st.markdown(f"**{m['selected']}**")
            tbl = pd.DataFrame([{"model": x["key"], "expected quality Q": x.get("expected_quality"),
                                 "unsupported rate": x.get("unsupported_rate"), "adj = Q − 0.10·unsup":
                                     x.get("adjusted_quality"), "est. cost $": x.get("est_cost_usd"),
                                 "latency s": x.get("est_latency_seconds"), "utility": x.get("utility"),
                                 "picked": "◀" if x["key"] == m["selected"] else ""} for x in m["candidates"]])
            st.dataframe(tbl, hide_index=True, width="stretch")
            picks = {md: w["modes"][md]["selected"] for md in w["modes"]}
            st.caption(" · ".join(f"{k} → {v}" for k, v in picks.items()))

    if show("5 · Outcome"):
        st.subheader("5 · Outcome")
        out = pd.DataFrame([{"strategy": STRATEGY_LABELS[k], "model": v["model"], "score /4": v["score"],
                             "verdict": v["label"], "cost $": v["cost_usd"], "latency s": v["latency_s"]}
                            for k, v in w["outcomes"].items()])
        st.dataframe(out, hide_index=True, width="stretch")

        ans = {a["model"]: a for a in w["answers"]}
        bal = w["outcomes"].get("jev_adaptive_balanced", {}).get("model")
        left, right = st.columns(2)
        for col, key, title in ((left, bal, f"Balanced · {bal}"), (right, FRONTIER_KEY, "GPT-5.1")):
            a = ans.get(key)
            with col:
                st.markdown(f"**{title}** · {a['score']:.0f}/4" if a else f"**{title}**")
                st.write(a["answer"] if a else "No graded answer.")
        with st.expander("Reference and all answers"):
            st.markdown(f"**Reference:** {case.reference['answer']}")
            st.dataframe(pd.DataFrame(w["answers"]), hide_index=True, width="stretch")


# ------------------------------------------------------------------ dataset

def render_dataset(cases: dict[str, Case]) -> None:
    cs = list(cases.values())
    n_img = len({p for c in cs for p in c.images})
    a, b_, c_, d, e = st.columns(5)
    a.metric("Cases", len(cs))
    b_.metric("Locations", len({c.location_id for c in cs}))
    c_.metric("Images", n_img)
    split = Counter(c.split for c in cs)
    d.metric("Validation : test", f"{split['dev']} : {split['test']}")
    e.metric("Two-image cases", sum(len(c.images) == 2 for c in cs))
    st.caption("Split by location · 14 VLMs × 53 cases graded")

    st.subheader("Cases per class")
    ct = pd.crosstab(pd.Series([c.query_type for c in cs], name="query type"),
                     pd.Series([c.difficulty for c in cs], name="difficulty")).reindex(columns=list(DIFF_ORDER),
                                                                                      fill_value=0)
    ct["total"] = ct.sum(axis=1)
    ct["validation"] = [sum(c.query_type == t and c.split == "dev" for c in cs) for t in ct.index]
    ct["test"] = [sum(c.query_type == t and c.split == "test" for c in cs) for t in ct.index]
    st.dataframe(ct, width="stretch")
    auth = Counter(c.labels.get("author") for c in cs)
    st.caption("Labels: " + ", ".join(f"{k} {v}" for k, v in auth.items()))

    st.subheader("Sources")
    rows = []
    for ds in sorted({c.dataset for c in cs}):
        sub = [c for c in cs if c.dataset == ds]
        info = DATASET_INFO.get(ds, {})
        rows.append({"dataset": ds, "cases": len(sub), "locations": len({c.location_id for c in sub}),
                     "validation": sum(c.split == "dev" for c in sub), "test": sum(c.split == "test" for c in sub),
                     "source": info.get("source"), "link": info.get("link"), "licence": info.get("licence")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Case record")
    st.dataframe(pd.DataFrame([
        ("question", "text", "yes"), ("images", "1–2 image paths", "yes"), ("supplied_evidence", "optional text", "yes"),
        ("query_type", "one of 5 classes", "no (label)"), ("difficulty", "easy / moderate / hard", "no (label)"),
        ("expected_action", "answer / verify / tools / retrieve / decline", "no (label)"),
        ("reference", "answer, required points, confounders, claims to avoid", "no (judge only)"),
        ("location_id, split", "for the location-based split", "no"),
    ], columns=["field", "content", "seen by router"]), hide_index=True, width="stretch")

    st.subheader("Validation examples")
    dev = [c for c in cs if c.split == "dev"]
    picks, seen = [], set()
    for c in dev:                       # one per (type, difficulty) first, up to 8
        if (c.query_type, c.difficulty) not in seen:
            picks.append(c)
            seen.add((c.query_type, c.difficulty))
        if len(picks) == 8:
            break
    for i in range(0, len(picks), 2):
        cols = st.columns(2)
        for col, c in zip(cols, picks[i:i + 2]):
            with col.container(border=True):
                ims = st.columns(len(c.images))
                for im, p in zip(ims, c.image_paths()):
                    im.image(str(p), width="stretch")
                st.markdown(f"**{c.question}**")
                st.caption(f"{c.query_type} · {c.difficulty} · {c.expected_action}")


# ------------------------------------------------------------------ results

def render_results(cases: dict[str, Case]) -> None:
    b = bundle()
    st.caption(GLOSSARY)
    fc = frontier_comparison(b, cases)
    df = pd.DataFrame(fc["summary"])
    st.subheader(f"Routing vs GPT-5.1 · {len(b.case_ids)} cases")
    show = df[["strategy", "mean_score", "full_marks_rate", "mean_cost_usd", "mean_latency_s",
               "score_vs_frontier", "cost_vs_frontier"]].rename(columns={
        "mean_score": "mean score /4", "full_marks_rate": "full marks", "mean_cost_usd": "mean cost $",
        "mean_latency_s": "latency s", "score_vs_frontier": "score vs GPT-5.1", "cost_vs_frontier": "cost vs GPT-5.1"})
    st.dataframe(show.style.format({"full marks": "{:.0%}", "mean cost $": "{:.5f}", "score vs GPT-5.1": "{:.0%}",
                                    "cost vs GPT-5.1": "{:.1%}", "mean score /4": "{:.2f}"}),
                 hide_index=True, width="stretch")
    chart = alt.Chart(df).mark_circle(size=140).encode(
        x=alt.X("mean_cost_usd:Q", scale=alt.Scale(type="log"), title="mean cost per query ($, log)"),
        y=alt.Y("mean_score:Q", scale=alt.Scale(domain=[2, 4]), title="mean judge score (0–4)"),
        color=alt.Color("strategy:N", legend=None), tooltip=["strategy", "mean_score", "mean_cost_usd"])
    labels = chart.mark_text(align="left", dx=9, fontSize=12).encode(text="strategy:N")
    st.altair_chart((chart + labels).properties(height=360), width="stretch")

    st.subheader("Per case vs GPT-5.1")
    rows = []
    for name, d in fc["head_to_head"].items():
        rows.append({"strategy": name, "group": "all", **d["overall"]})
        for g, t in d["by_group"].items():
            rows.append({"strategy": name, "group": g, **t})
    h = pd.DataFrame(rows).fillna(0)
    for col in ("win", "tie", "loss"):
        if col not in h:
            h[col] = 0
    h[["win", "tie", "loss"]] = h[["win", "tie", "loss"]].astype(int)
    pick = st.selectbox("Strategy", list(fc["head_to_head"]), index=1, key="h2h")
    st.dataframe(h[h.strategy == pick][["group", "win", "tie", "loss"]], hide_index=True, width="stretch")

    if FJ_SUMMARY.exists():
        fj = json.loads(FJ_SUMMARY.read_text(encoding="utf-8"))
        st.subheader(f"Jev vs GPT-5.1 as judge · {fj['n_cases']} cases")
        st.dataframe(pd.DataFrame([{"judge": k, "query type": v["type_acc"], "difficulty exact": v["difficulty_acc"],
                                    "difficulty ±1": v["difficulty_within_one"], "action": v["action_acc"],
                                    "latency s": v["median_latency_s"], "cost per call $": v["cost_per_call_usd"]}
                                   for k, v in fj["judges"].items()])
                     .style.format({"query type": "{:.0%}", "difficulty exact": "{:.0%}", "difficulty ±1": "{:.0%}",
                                    "action": "{:.0%}", "cost per call $": "{:.6f}", "latency s": "{:.2f}"}),
                     hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame([{"judge · mode": k, "mean score /4": v["mean_score_0_4"],
                                    "full marks": v["correct_rate"], "cost incl. judge $": v["cost_incl_judge_usd"],
                                    "latency incl. judge s": v["latency_incl_judge_s"]}
                                   for k, v in fj["routing"].items()])
                     .style.format({"mean score /4": "{:.2f}", "full marks": "{:.0%}", "cost incl. judge $": "{:.5f}",
                                    "latency incl. judge s": "{:.1f}"}),
                     hide_index=True, width="stretch")
        pr = fj["paired"]
        st.caption("Score difference, GPT-5.1 judge − Jev (95% CI): " + " · ".join(
            f"{m} {d['mean_diff']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]" for m, d in pr.items()))

    if not STATS.exists():
        st.caption("Run `python -m scripts.demo_stats` for the tables below.")
        return
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    st.subheader("Models by difficulty (score 0–4)")
    mrows = [{"model": k, **v["mean_score_by_difficulty"], "all": v["mean_score"],
              **{f"{ds}": sc for ds, sc in v["mean_score_by_dataset"].items()},
              "median latency s": (v["latency_s"] or {}).get("median"), "output tok/s": v["output_tokens_per_s"]}
             for k, v in stats["models"].items()]
    st.dataframe(pd.DataFrame(mrows), hide_index=True, width="stretch")

    st.subheader("Jev confidence")
    jrows = [{"head": k, "accuracy": v["accuracy"], "top-1 when right": v["mean_top1_when_right"],
              "top-1 when wrong": v["mean_top1_when_wrong"], "other classes": v["mean_mass_on_other_classes"]}
             for k, v in stats["jev_confidence"].items()]
    st.dataframe(pd.DataFrame(jrows), hide_index=True, width="stretch")
    cal = pd.DataFrame(stats["jev_confidence"]["difficulty"]["calibration"])
    st.caption("Difficulty, top-1 right by confidence: "
               + " · ".join(f"{r.confidence_bin}: {r.accuracy:.0%} (n={r.n})" for r in cal.itertuples()))

    st.subheader("Latency and throughput")
    L, T = stats["latency_s"], stats["throughput"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pair features", f"{L['pair_features_local']['median'] * 1000:.0f} ms")
    k2.metric("Jev", f"{L['jev_call']['median'] * 1000:.0f} ms")
    k3.metric("Action + router", f"{L['action_rule_plus_router_local']['mean'] * 1e6:.0f} µs",
              help=f"{T['routing_decisions_per_s_local']:,} decisions/s")
    k4.metric("VLM", f"{L['vlm_call_balanced_pick']['median']:.1f} s",
              help=f"p90 {L['vlm_call_balanced_pick']['p90']:.1f} s")
    st.caption(f"End to end {L['end_to_end_median_estimate']} s (median) · "
               f"{T['end_to_end_queries_per_min_sequential']} queries/min sequential · "
               f"{T['routing_decisions_per_s_local']:,} routing decisions/s")


# ------------------------------------------------------------------ live query, step by step

LIVE_STEPS = ["All", "Summary", "0–1 · Input", "2 · Jev", "3 · Action", "4 · Router", "5 · Answer"]
STRATEGY_NAMES = {"cheapest_eligible": "Cheapest", "strongest": "Strongest (GPT-5.1)", "jev_adaptive": "Jev router"}


def _money(x):
    return f"${x:.5f}" if x is not None else "–"


@st.cache_data
def _model_names() -> dict[str, str]:
    from jev_router.registry import ModelRegistry

    reg = ModelRegistry.load()
    return {k: (reg.get(k).get("display_name") or k).replace(" (via OpenRouter)", "") for k in reg.keys()}


def _name(key) -> str:
    return _model_names().get(key, key) if key else "–"


def _render_router(routing: dict, cands: list[dict], cfg: dict) -> None:
    """Router table in the order the mode ranks models, with the column that mode actually decides on."""
    mode = routing["mode"]
    mcfg = cfg.get("modes", {}).get(mode, {})
    pen = mcfg.get("unsupported_penalty", 0.10)
    order = {k: i for i, k in enumerate(routing.get("ranked_keys") or [])}
    rows = sorted(cands, key=lambda x: (order.get(x["key"], len(order)), -(x.get("adjusted_quality") or -1)))
    fallbacks = routing["fallback_keys"]
    best_adj = max((x.get("adjusted_quality") or 0) for x in cands) if cands else 0

    if mode == "economy":
        floor = mcfg.get("min_quality", 0.70)
        rule = (f"**Economy:** the cheapest model whose adjusted quality is at least {floor:.2f}. "
                f"If none reaches it, the cheapest within {mcfg.get('relax_margin', 0.05):.2f} of the best.")
        col, val = f"meets {floor:.2f} floor", lambda x: "✓" if (x.get("adjusted_quality") or 0) >= floor else "✗"
    elif mode == "balanced":
        w = mcfg.get("weights", {})
        rule = (f"**Balanced:** highest utility = {w.get('quality')}·adj − {w.get('cost')}·cost − "
                f"{w.get('latency')}·latency (cost and latency log-scaled to 0–1 across eligible models).")
        col, val = "utility", lambda x: x.get("utility")
    else:
        tie = mcfg.get("tie_margin", 0.01)
        budget = routing.get("budget_usd")
        rule = (f"**Accuracy:** the highest adjusted quality" + (f" within the ${budget:.3f} budget" if budget else "")
                + f"; models within {tie:.2f} of the best are tie-broken by unsupported rate, then cost.")
        col, val = f"within {tie:.2f} of best", lambda x: "✓" if (x.get("adjusted_quality") or 0) >= best_adj - tie else "✗"

    st.markdown(f"**{_name(routing['selected_key'])}** · {mode} · fallbacks: "
                f"{', '.join(_name(k) for k in fallbacks) or '–'}")
    st.caption(rule)

    def role(k):
        return "◀ picked" if k == routing["selected_key"] else (f"fallback {fallbacks.index(k) + 1}" if k in fallbacks else "")

    st.dataframe(pd.DataFrame([{
        "rank": i + 1, "model": _name(x["key"]), "expected quality Q": x.get("expected_quality"),
        "unsupported rate": x.get("unsupported_rate"), f"adj = Q − {pen:.2f}·unsup": x.get("adjusted_quality"),
        "est. cost $": x.get("est_cost_usd"), "latency s": x.get("est_latency_seconds"), col: val(x),
        "role": role(x["key"])} for i, x in enumerate(rows)]), hide_index=True, width="stretch")
    excluded = [x for x in routing["candidates"] if not x.get("eligible")]
    if excluded:
        st.caption("Not eligible: " + "; ".join(
            f"{_name(x['key'])} ({', '.join(x.get('exclusion_reasons') or ['excluded'])})" for x in excluded))
    for w in routing["warnings"]:
        st.caption(w)


def _answer_block(r: dict, title: str) -> None:
    st.markdown(f"**{title}**")
    st.write(r.get("answer") or f"Error: {r.get('error') or r.get('status')}")
    s = r.get("structured") or {}
    if s.get("evidence"):
        st.caption("Evidence: " + "; ".join(map(str, s["evidence"])))


def _gpt51_comparison(trace: dict, inp: dict, executor) -> None:
    """Same query, same prompt (system prompt, question, images, evidence, action note), answered by GPT-5.1."""
    from jev_router.walkthrough import FRONTIER_KEY

    ours = trace["result"] or {}
    state_key = f"gpt51-{trace['trace_id']}"
    gpt = st.session_state.get(state_key)
    if gpt is None:  # reuse GPT-5.1 if it already answered this query (router pick or comparison run)
        done = [ours] + [row["result"] for row in trace.get("comparison") or [] if row.get("result")]
        gpt = next((r for r in done if r.get("key") == FRONTIER_KEY and r.get("status") == "ok"), None)
    if gpt is None:
        if executor is None:
            st.caption("Turn on **Call the VLM** to compare with GPT-5.1.")
            return
        if not st.button("Compare with GPT-5.1 on this query", key=f"btn-{state_key}"):
            return
        with st.spinner("Asking GPT-5.1 the same query…"):
            gpt = executor.run(FRONTIER_KEY, trace["question"], inp.get("images") or [],
                               task=trace["classification"]["query_type"]["label"],
                               evidence=trace.get("supplied_evidence"),
                               note=trace["action"].get("prompt_note")).to_dict()
        st.session_state[state_key] = gpt
        st.rerun()
    st.markdown("##### Our routed model vs GPT-5.1")
    st.dataframe(pd.DataFrame([
        {"": "model", "Jev router": _name(ours.get("key")), "GPT-5.1": _name(gpt.get("key"))},
        {"": "latency", "Jev router": f"{(ours.get('latency_seconds') or 0):.1f} s",
         "GPT-5.1": f"{(gpt.get('latency_seconds') or 0):.1f} s"},
        {"": "tokens in / out", "Jev router": f"{ours.get('input_tokens') or 0} / {ours.get('output_tokens') or 0}",
         "GPT-5.1": f"{gpt.get('input_tokens') or 0} / {gpt.get('output_tokens') or 0}"},
        {"": "cost", "Jev router": _money(ours.get("cost_usd")), "GPT-5.1": _money(gpt.get("cost_usd"))},
    ]), hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        _answer_block(ours, f"Jev router · {_name(ours.get('key'))}")
    with right:
        _answer_block(gpt, "GPT-5.1 · same prompt")
    if ours.get("key") == FRONTIER_KEY:
        st.caption("The router already picked GPT-5.1 for this query.")
    elif gpt.get("status") == "ok" and ours.get("cost_usd") and gpt.get("cost_usd"):
        ratio = gpt["cost_usd"] / ours["cost_usd"]
        st.caption(f"GPT-5.1 costs {ratio:,.0f}× as much on this query and takes "
                   f"{gpt['latency_seconds']:.1f} s vs {ours['latency_seconds']:.1f} s. "
                   "Both received the identical system prompt, question, images and action note.")


def render_trace(trace: dict, inp: dict, cfg: dict, executor=None) -> None:
    """Every step of one live query: input, features, Jev, action rule, router, answer."""
    from jev_router.schemas import QueryClassification
    from jev_router.walkthrough import action_rule_table

    cls_d, action, routing, result = trace["classification"], trace["action"], trace["routing"], trace["result"]
    c = QueryClassification.from_dict(cls_d)
    cands = sorted((x for x in routing["candidates"] if x.get("eligible")),
                   key=lambda x: -(x.get("adjusted_quality") or -1))
    sel = next((x for x in cands if x["key"] == routing["selected_key"]), None)
    view = st.segmented_control("Step", LIVE_STEPS, default="All", key="live-step", label_visibility="collapsed")

    def show(name: str) -> bool:
        return view in (None, "All", name)

    def top(dist):
        return f"{dist.label} ({dist.probabilities[dist.label]:.2f})"

    if show("Summary"):
        rows = [("Query type", top(c.query_type)), ("Difficulty", top(c.difficulty)), ("Action", action["action"]),
                (f"Router · {routing['mode']}", f"{_name(routing['selected_key'])} · est. {_money((sel or {}).get('est_cost_usd'))}"
                                                f" · {((sel or {}).get('est_latency_seconds') or 0):.1f} s")]
        if result:
            rows.append(("Answer", f"{_name(result['key'])} · {result['latency_seconds']:.1f} s · {_money(result['cost_usd'])}"))
        for row in trace.get("comparison") or []:
            r = row["result"] or {}
            rows.append((STRATEGY_NAMES.get(row["strategy"], row["strategy"]),
                         f"{_name(row['key'])} · {(r.get('latency_seconds') or 0):.1f} s · {_money(r.get('cost_usd'))}"))
        st.dataframe(pd.DataFrame(rows, columns=["", "result"]), hide_index=True, width="stretch")

    if show("0–1 · Input"):
        st.subheader("0 · Input")
        imgs = inp.get("images") or []
        cols = st.columns(len(imgs) + 1)
        for col, p, lab in zip(cols, imgs, ["Image A", "Image B"] if len(imgs) == 2 else ["Image"]):
            col.image(p if isinstance(p, bytes) else str(p), caption=lab, width="stretch")
        with cols[-1]:
            st.markdown(f"**Question:** {inp.get('question', '')}")
            st.markdown(f"**Evidence:** {inp.get('evidence') or '—'}")
        st.subheader("1 · Pair features")
        pair = (c.input_features or {}).get("pair")
        if pair:
            kp = pair["keypoints"]
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Viewpoint alignment", pair["viewpoint_alignment"])
            f2.metric("SIFT inliers", f"{kp['inliers']} / {kp['good_matches']}")
            f3.metric("Colour similarity", pair["histogram_similarity"])
            f4.metric("Brightness gap", pair["brightness_gap"])
            st.caption(f"dHash {pair['dhash_similarity']} · monochrome {pair['any_monochrome']} · "
                       f"EXIF year gap {pair['exif_year_gap']}")
        else:
            st.caption("Single image")

    if show("2 · Jev"):
        st.subheader("2 · Jev")
        j1, j2, j3 = st.columns(3)
        for col, key in ((j1, "query_type"), (j2, "difficulty"), (j3, "visual_expertise")):
            dist = getattr(c, key)
            col.markdown(f"**{key.replace('_', ' ')}**")
            col.dataframe(pd.DataFrame(sorted(dist.probabilities.items(), key=lambda kv: -kv[1]),
                                       columns=["class", "P"]).style.format({"P": "{:.2f}"}),
                          hide_index=True, width="stretch")
        src = "Jev" if c.source == "jev" else f"heuristic fallback ({c.error})"
        st.caption(f"{src} · {c.latency_seconds} s" + (f" · {c.usage.get('input_tokens')} input tokens" if c.usage else ""))
        st.dataframe(pd.DataFrame([{"question": n, "P(yes)": round(getattr(c, n), 3)} for n in (
            "answerable_from_inputs", "needs_external_tools", "needs_image_retrieval", "needs_pair_verification")]),
            hide_index=True, width="stretch")

    if show("3 · Action"):
        st.subheader("3 · Action (first rule that fires)")
        rules = pd.DataFrame(action_rule_table(c, cfg))
        rules["met"] = rules["met"].map({True: "yes", False: "no", None: ""})
        rules["value"] = rules["value"].astype(str)
        st.dataframe(rules, hide_index=True, width="stretch")
        st.markdown(f"**{action['action']}**" + ("" if action["implemented"] else " (not built yet)"))
        if action.get("prompt_note"):
            st.caption("Prompt note: " + action["prompt_note"])
        if action.get("tool_result"):
            st.code(action["tool_result"], language=None)

    if show("4 · Router"):
        st.subheader("4 · Router")
        _render_router(routing, cands, cfg)

    if show("5 · Answer"):
        st.subheader("5 · Answer")
        if result is None:
            st.caption("No VLM call (declined, disabled, or every model in the failover chain failed).")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Model", _name(result["key"]))
            m2.metric("Latency", f"{result['latency_seconds']:.1f} s")
            m3.metric("Tokens in / out", f"{result['input_tokens']} / {result['output_tokens']}")
            m4.metric("Cost", _money(result["cost_usd"]))
            st.write(result["answer"])
            s = result.get("structured") or {}
            if s.get("evidence"):
                st.caption("Evidence: " + "; ".join(map(str, s["evidence"])))
            if result.get("status") == "ok":
                _gpt51_comparison(trace, inp, executor)
        if trace.get("comparison"):
            st.dataframe(pd.DataFrame([{
                "strategy": STRATEGY_NAMES.get(row["strategy"], row["strategy"]), "model": _name(row["key"]),
                "latency s": round((row["result"] or {}).get("latency_seconds") or 0, 1),
                "cost $": (row["result"] or {}).get("cost_usd"),
                "answer": (row["result"] or {}).get("answer") or (row["result"] or {}).get("error")}
                for row in trace["comparison"]]), hide_index=True, width="stretch")
