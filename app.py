"""Streamlit demo: Jev-based adaptive VLM routing for MapEvolve.

    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import cv2
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()


from jev_router.dataset import ROOT, load_all  # noqa: E402
from jev_router.offline import deep_merge  # noqa: E402
from jev_router.pipeline import AdaptiveRouter  # noqa: E402
from jev_router.registry import load_routing_config  # noqa: E402
from jev_router.retrieval import MIN_INLIERS, MIN_INLIER_RATIO, build_index, image_hash, retrieve  # noqa: E402
from jev_router.schemas import MODES  # noqa: E402

FEEDBACK = ROOT / "runs" / "feedback" / "feedback.jsonl"

st.set_page_config(page_title="MapEvolve · Jev Router", layout="wide")
st.markdown("<style>.block-container{padding-top:2.2rem;padding-bottom:2rem}"
            "h1{font-size:1.75rem!important;padding-bottom:0.1rem!important}</style>", unsafe_allow_html=True)


FRONTIER = ROOT / "results" / "pareto" / "frontier.json"


@st.cache_resource
def get_router(use_learned: bool, prune: bool) -> AdaptiveRouter:
    cfg = deep_merge(load_routing_config(), {"pareto": {"prune_dominated": prune}})
    return AdaptiveRouter(config=cfg, use_quality_model=True if use_learned else None)


@st.cache_data
def demo_cases() -> list[dict]:
    return [c.__dict__ for c in sorted(load_all(), key=lambda c: c.dataset != "gatech_pilot")]


@st.cache_resource
def retrieval_index():
    return build_index(ROOT / "data")


keys_present = {k: bool(os.environ.get(k)) for k in ("TYPESAFE_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY")}

st.title("MapEvolve · Jev adaptive VLM routing")

with st.sidebar:
    st.header("Live query settings")
    mode = st.radio("Preference", MODES, index=1, format_func=str.capitalize)
    budget = st.number_input("Budget per query (USD)", min_value=0.0001, max_value=1.0, value=0.05,
                             step=0.005, format="%.4f")
    image_aware = st.checkbox("Send images to Jev", help="Image-aware Jev (jev-1.14), as used in our results.",
                              value=bool(load_routing_config().get("jev", {}).get("image_aware", False)))
    compare = st.checkbox("Compare cheapest / strongest (best) / adaptive", value=False,
                          help="Strongest = best = most accurate: highest expected quality.")
    execute = st.checkbox("Call the VLM", value=keys_present["OPENROUTER_API_KEY"] or keys_present["OPENAI_API_KEY"])
    with st.expander("Advanced (experimental)"):
        st.caption("Off by default; none of the reported results use these.")
        cascade = st.checkbox("Check answer and escalate once if risky", value=False,
                              help="Off by default: with the heuristic checker it hurt on the pilot.")
        use_learned = st.checkbox("Force learned quality predictor", value=False,
                                  help="Normally used only once it has >= 30 graded cases.")
        prune = st.checkbox("Skip Pareto-dominated models", value=False,
                            help="Uses results/pareto/frontier.json; only cells with >= 5 graded cases are used.")
    st.divider()
    st.subheader("API keys")
    for name, ok in keys_present.items():
        st.write(f"{name}: {'set' if ok else 'missing'}")
    if not keys_present["TYPESAFE_API_KEY"]:
        st.caption("No TypeSafe key: heuristic fallback.")

    st.divider()
    show_offline = st.checkbox("Offline evaluation tabs", value=False)

router = get_router(use_learned, prune)

from demo_tabs import render_dataset, render_results, render_trace, render_walkthrough  # noqa: E402

if show_offline:
    _cases_by_id = {c.case_id: c for c in load_all()}
    tab_live, tab_walk, tab_data, tab_res = st.tabs(["Live query", "Case walkthrough", "Dataset", "Results vs GPT-5.1"])
    with tab_walk:
        render_walkthrough(_cases_by_id, load_routing_config())
    with tab_data:
        render_dataset(_cases_by_id)
    with tab_res:
        render_results(_cases_by_id)
else:
    tab_live = st.container()

with tab_live:
    trace = st.session_state.get("trace")
    with st.expander("Query", expanded=trace is None):
        source = st.radio("Input", ["Example images", "Upload"], horizontal=True, label_visibility="collapsed")
        images, question, evidence, case = [], "", "", None
        if source == "Example images":
            cases = demo_cases()
            labels = {f"{i + 1:02d} · {c['location_id']} · {c['question'][:48]}": c for i, c in enumerate(cases)}
            case = labels[st.selectbox("Example", list(labels), label_visibility="collapsed")]
            images = [ROOT / p for p in case["images"]]
            cols = st.columns(len(images))
            for col, p, lab in zip(cols, images, ["Image A", "Image B"] if len(images) == 2 else ["Image"]):
                col.image(str(p), caption=lab, width="stretch")
            question = st.text_area("Question", value=case["question"])
            evidence = st.text_input("Evidence (optional)", value=case.get("supplied_evidence") or "")
        else:
            col_a, col_b = st.columns(2)
            with col_a:
                file_a = st.file_uploader("Image A", type=["jpg", "jpeg", "png", "webp"], key="a")
                if file_a:
                    st.image(file_a, width="stretch")
            with col_b:
                file_b = st.file_uploader("Image B (optional)", type=["jpg", "jpeg", "png", "webp"], key="b")
                if file_b:
                    st.image(file_b, width="stretch")
            images = [f.getvalue() for f in (file_a, file_b) if f]
            question = st.text_area("Question", value="What changed between these two images?")
            evidence = st.text_input("Evidence (optional, e.g. coordinates)", value="")
        if len(images) == 1:
            st.subheader("Experimental local image retrieval")
            st.caption(
                f"Search all campus landmarks with SIFT/RANSAC; at least {MIN_INLIERS} inliers and "
                f"{MIN_INLIER_RATIO:.0%} inlier ratio are required. Results are unverified suggestions."
            )
            if st.button("Find similar images"):
                try:
                    with st.spinner("Indexing and matching local images…"):
                        matches = retrieve(images[0], retrieval_index(), top_k=5)
                    st.session_state["retrieval"] = {"query_hash": image_hash(images[0]), "matches": matches}
                except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                    st.session_state.pop("retrieval", None)
                    st.error(f"Retrieval failed: {exc}")
            retrieved = st.session_state.get("retrieval")
            if retrieved and retrieved["query_hash"] == image_hash(images[0]):
                matches = retrieved["matches"]
                if matches:
                    cols = st.columns(len(matches))
                    for col, match in zip(cols, matches):
                        col.image(str(match.image.path), caption=(
                            f"{match.image.landmark} · {match.inliers} inliers · {match.alignment}"
                        ), width="stretch")
                    add_retrieved = st.checkbox(
                        "Add the first retrieved image to the query (experimental)", value=False,
                        help="This changes the router input and may add misleading context; it is not evaluated here.",
                    )
                    if add_retrieved:
                        images = [images[0], matches[0].image.path]
                        question += ("\n\nThe second image is an automatically retrieved candidate for context; "
                                     "it may depict a different location. Do not assume it is a match.")
                else:
                    st.info("No candidates passed the conservative geometric threshold.")
        submitted = st.button("Submit", type="primary", disabled=not (images and question.strip()))

    if submitted:
        with st.spinner("Classifying, routing and answering…"):
            try:
                st.session_state["trace"] = router.answer(
                    question.strip(), images, mode=mode, budget_usd=budget, image_aware=image_aware,
                    execute=execute, compare=compare, evidence=evidence.strip() or None, cascade=cascade)
                st.session_state["trace_input"] = {"images": images, "question": question.strip(),
                                                   "evidence": evidence.strip(), "case_id": (case or {}).get("case_id")}
            except Exception as exc:  # surface, never crash the app
                st.error(f"Request failed: {type(exc).__name__}: {exc}")
                st.stop()
        st.rerun()

    trace = st.session_state.get("trace")
    if trace:
        inp = st.session_state.get("trace_input", {})
        render_trace(trace, inp, router.config, executor=router.executor if execute else None)
        with st.expander("Feedback"):
            fb_note = st.text_input("Note", key=f"note-{trace['trace_id']}")
            f1, f2, _ = st.columns([1, 1, 6])
            for col, label, value in ((f1, "Good", 1), (f2, "Bad", -1)):
                if col.button(label, key=f"fb{value}-{trace['trace_id']}"):
                    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
                    with FEEDBACK.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"trace_id": trace["trace_id"], "rating": value, "note": fb_note,
                                             "model": (trace["result"] or {}).get("key"), "case_id": inp.get("case_id"),
                                             "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                                 + "\n")
                    st.success("Saved")
            st.caption(f"Trace {trace['trace_id']}")

    if show_offline:
        with st.expander("Model frontier (Pareto)", expanded=False):
            if not FRONTIER.exists():
                st.info("No frontier yet. Run `python -m scripts.pareto_report`.")
            else:
                from scripts.pareto_report import svg_chart

                table = json.loads(FRONTIER.read_text(encoding="utf-8"))
                cell = st.selectbox("Cell", list(table["cells"]), key="pareto-cell")
                d = table["cells"][cell]
                st.caption(f"{d['n_cases']} graded cases · objectives: "
                           + ", ".join(f"{n} ({s})" for n, s in d["objectives"])
                           + f" · generated {table['generated_at']}")
                pts = d["points"]
                theme = "dark" if (st.context.theme.type or "light") == "dark" else "light"
                svg = svg_chart(cell, [(m, p["metrics"]["quality"], p["metrics"]["cost_usd"], p["on_frontier"])
                                       for m, p in pts.items()], [], theme=theme)
                st.image(svg, width="stretch")
                st.caption("Blue dots: on the frontier across all objectives. Line: frontier on quality and cost alone. "
                           "Grey: dominated.")
                st.dataframe(pd.DataFrame([{"model": m, "on frontier": p["on_frontier"], "membership": p["membership"],
                                            **{k: v for k, v in p["metrics"].items() if v is not None},
                                            "dominated by": ", ".join(p["dominated_by"])} for m, p in pts.items()])
                             .sort_values(["on frontier", "membership"], ascending=False), width="stretch")
