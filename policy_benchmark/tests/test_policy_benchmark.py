"""Tests for the policy benchmark. Run: python -m pytest policy_benchmark/tests

The end-to-end test needs MAPEVOLVE_IMAGES_DIR (it is skipped otherwise). It
uses the heuristic classifier, fake models and a fake reader, so it makes no
API calls and writes only to a temporary folder.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from policy_benchmark.common import Case, load_cases, load_config, load_images, read_csv, validate
from policy_benchmark.extract import lead_verdict
from policy_benchmark.metrics import bootstrap_ci, percentile, summarize
from policy_benchmark.policies import ModelAnswer, Outcome, Pick, oracle_pick, score_answer


def case(qt="temporal_comparison", same="yes", changed="no", behaviour="answer", hard="false"):
    labels = {"same_building": same}
    if qt == "temporal_comparison":
        labels.update(changed=changed, true_change="x" if changed == "yes" else "")
    else:
        labels["hard_negative"] = hard
    return Case("C", qt, "dev", ["a", "b"], "q", behaviour, labels)


# ------------------------------------------------------------------ scoring
@pytest.mark.parametrize("form,same,changed,behaviour,correct,answered", [
    ({"same_place": "yes", "changed": "no"}, "yes", "no", "answer", True, True),
    ({"same_place": "not_stated", "changed": "no"}, "yes", "no", "answer", True, True),     # not_stated -> same
    ({"same_place": "not_stated", "changed": "yes"}, "no", "", "answer", False, True),      # missed the mismatch
    ({"same_place": "no", "changed": "not_applicable"}, "no", "", "answer", True, True),
    ({"same_place": "yes", "changed": "yes"}, "yes", "no", "answer", False, True),          # hallucinated change
    ({"same_place": "yes", "changed": "uncertain"}, "yes", "no", "answer", False, False),   # abstained
    ({"same_place": "yes", "changed": "uncertain"}, "yes", "", "abstain", True, False),     # correct abstention
    ({"same_place": "yes", "changed": "no"}, "yes", "", "abstain", False, True),            # should have abstained
    ({"same_place": "uncertain", "changed": "uncertain"}, "no", "", "answer", False, False),
])
def test_temporal_scoring(form, same, changed, behaviour, correct, answered):
    o = score_answer(case(same=same, changed=changed, behaviour=behaviour), form)
    assert (o.correct, o.answered) == (correct, answered)


def test_temporal_step2_only_when_same():
    o = score_answer(case(same="no", changed=""), {"same_place": "no", "changed": "yes"})
    assert o.pred_same is False and o.pred_changed is None


@pytest.mark.parametrize("verdict,same,correct,answered", [
    ("yes", "yes", True, True), ("no", "yes", False, True), ("no", "no", True, True), ("uncertain", "no", False, False),
])
def test_cross_view_scoring(verdict, same, correct, answered):
    o = score_answer(case("cross_view_matching", same=same), {"verdict": verdict})
    assert (o.correct, o.answered) == (correct, answered)


def test_unread_is_not_correct():
    assert score_answer(case(), None).status == "unread"


@pytest.mark.parametrize("text,expected", [
    ("Yes. Both show the tower.", "yes"), ("**No** — different", "no"), ("Uncertain: too dark", "uncertain"),
    ("Both images show Tech Tower", None), ("Nonetheless, yes", None),
])
def test_lead_verdict(text, expected):
    assert lead_verdict({"structured": {"answer": text}}) == expected


# ------------------------------------------------------------------ policies
def test_oracle_picks_cheapest_correct_then_cheapest():
    good = Outcome("answered", True, True)
    bad = Outcome("answered", True, False)
    ans = {"A": ModelAnswer("A", "ok", 0.01, outcome=good), "B": ModelAnswer("B", "ok", 0.001, outcome=good),
           "C": ModelAnswer("C", "ok", 0.0001, outcome=bad)}
    assert oracle_pick(case(), ans).model == "B"
    ans = {k: ModelAnswer(k, "ok", c, outcome=bad) for k, c in (("A", 0.01), ("C", 0.0001))}
    p = oracle_pick(case(), ans)
    assert p.model == "C" and not p.outcome.correct


def test_router_decline_and_failover(monkeypatch):
    import policy_benchmark.policies as P

    cls_row = {"classification": {}, "wall_seconds": 1.5}
    monkeypatch.setattr(P.QueryClassification, "from_dict", staticmethod(lambda d: None))
    ok = Outcome("answered", True, True)
    ans = {"X": ModelAnswer("X", "error", 0.0, latency=2.0, outcome=Outcome("error", False, False)),
           "Y": ModelAnswer("Y", "ok", 0.002, latency=3.0, outcome=ok)}
    route = SimpleNamespace(route=lambda *a, **k: SimpleNamespace(selected_key="X", fallback_keys=["Y", "Z"]))

    monkeypatch.setattr(P, "decide_action", lambda *a: SimpleNamespace(action="decline"))
    p = P.router_pick("economy", case(behaviour="abstain", changed=""), cls_row, route, {}, ans, None)
    assert p.model is None and p.outcome.status == "declined" and p.outcome.correct and p.latency == 1.5

    monkeypatch.setattr(P, "decide_action", lambda *a: SimpleNamespace(action="answer"))
    p = P.router_pick("economy", case(), cls_row, route, {}, ans, None)
    assert p.model == "Y" and p.attempts == ["X", "Y"] and p.latency == pytest.approx(6.5) and p.outcome.correct


# ------------------------------------------------------------------ metrics
def test_summary_counts_and_rates():
    cs = [case(changed="no"), case(changed="no"), case(same="no", changed=""), case(behaviour="abstain", changed="")]
    outs = [Outcome("answered", True, True, True, False), Outcome("answered", True, False, True, True),
            Outcome("answered", True, False, True, True), Outcome("abstained", False, True, True, None)]
    picks = [Pick("p", "M", o, 0.001, 1.0 + i) for i, o in enumerate(outs)]
    s = summarize(cs, picks, seed=1, n_boot=200)
    assert s["n"] == 4 and s["accuracy"] == 0.5
    assert s["coverage"] == 1.0 and s["abstain_correct_rate"] == 1.0
    assert s["false_change_rate"] == 0.5 and s["different_building_detected"] == 0.0
    assert s["changed_detected"] is None and "not measurable" in s["changed_detected_note"]
    assert s["step2_n"] == 2 and s["step2_change_accuracy"] == 0.5


def test_bootstrap_is_seeded():
    v = [1, 0, 1, 1, 0, 1, 0, 1]
    assert bootstrap_ci(v, 7, 500) == bootstrap_ci(v, 7, 500)
    assert percentile([1, 2, 3, 4], 0.5) == 2.5


# ------------------------------------------------------------------ manifest
def test_committed_manifest_is_valid():
    cfg = load_config()
    assert validate(load_cases(cfg), load_images(cfg)) == []


def test_final_split_has_no_leakage():
    from policy_benchmark.final_split import check, load
    rows = load()
    assert check(rows) == []
    assert {r["dataset"] for r in rows} == {"pairs", "mei_frozen_v1"}


def test_final_split_catches_a_photo_in_both_splits():
    from policy_benchmark.final_split import check
    rows = [
        {"case_id": "P1", "dataset": "x", "query_type": "q", "split": "dev", "buildings": "a",
         "images": "A/1.jpg", "assigned_by": "building", "note": ""},
        {"case_id": "M1", "dataset": "x", "query_type": "q", "split": "heldout", "buildings": "b",
         "images": "MapEvolve_Images/a/1.JPG", "assigned_by": "image", "note": ""},
    ]
    assert any("a/1.jpg is in both splits" in e for e in check(rows))


# ------------------------------------------------------------------ end to end (offline)
@pytest.mark.skipif(not load_config().get("images_dir"), reason="needs MAPEVOLVE_IMAGES_DIR or config.local.yaml")
def test_end_to_end_offline(tmp_path, monkeypatch):
    from jev_router.schemas import VLMResult
    from jev_router.vlm import VLMExecutor
    import policy_benchmark.extract as E
    import scripts.run_live_benchmark as R
    from policy_benchmark import collect, extract, report

    (tmp_path / "config.override.yaml").write_text("router:\n  classifier: heuristic\nbootstrap_resamples: 100\n")
    monkeypatch.setenv("PB_WORKDIR", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(R, "check_openrouter_key", lambda k: None)
    calls = []

    def fake_run(self, key, question, images, task=None, evidence=None, note=None):
        calls.append(key)
        text = "Yes. Same tower." if "same building" in question else "Both images show the same building. No structural change."
        return VLMResult(key=key, model_id=key, backend="fake", status="ok", answer=text, latency_seconds=0.5,
                         cost_usd=0.001, cost_source="provider_reported", structured={"answer": text})

    def fake_read(self, kind, text):
        form = {"same_place": "yes", "changed": "no"} if kind == "temporal" else {"verdict": "yes"}
        row = {"key": self.key(kind, text), "kind": kind, "form": form, "raw": "", "cost_usd": 0.0}
        self.cache.put(row)
        return row

    monkeypatch.setattr(VLMExecutor, "run", fake_run)
    monkeypatch.setattr(E.Reader, "read", fake_read)
    monkeypatch.setattr(E.Reader, "chat", lambda self: None)
    ids = ["CV-P01", "CV-N01", "TC-U01", "TC-D01", "TC-R01"]
    assert collect.main(["--cases", *ids, "--models", "GEMMA3_4B", "GEMMA", "OPENAI_FRONTIER_VISION", "GEMINI",
                         "--workers", "2"]) == 0
    n_first = len(calls)
    assert n_first == len(ids) * 4
    assert collect.main(["--cases", *ids, "--models", "GEMMA3_4B"]) == 0
    assert len(calls) == n_first  # everything cached: no new calls
    assert extract.main([]) == 0
    (tmp_path / "config.override.yaml").write_text(
        "router:\n  classifier: heuristic\nbootstrap_resamples: 100\n"
        "pool: [GEMMA3_4B, GEMMA, OPENAI_FRONTIER_VISION, GEMINI]\n")
    assert report.main([]) == 0
    rows = read_csv(tmp_path / "results" / "per_case.csv")
    by = {(r["case_id"], r["policy"]): r for r in rows}
    assert by[("CV-P01", "cheap_only")]["correct"] == "True"        # same building, said yes
    assert by[("CV-N01", "cheap_only")]["correct"] == "False"       # different, said yes
    assert by[("TC-D01", "best_single")]["correct"] == "False"      # different building, said same
    assert (tmp_path / "results" / "report.md").read_text().startswith("# Policy benchmark results")
