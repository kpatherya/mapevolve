"""The demo walkthrough and frontier comparison read saved results only."""

import pytest

from jev_router.dataset import load_all
from jev_router.registry import load_routing_config
from jev_router.walkthrough import case_walkthrough, frontier_comparison, jev_confidence_stats, load_bundle


@pytest.fixture(scope="module")
def data():
    b = load_bundle()
    if not b.rows or not b.classifications:
        pytest.skip("no saved offline results")
    return b, {c.case_id: c for c in load_all()}


def test_walkthrough_has_every_step(data):
    b, cases = data
    cid = next(c for c in b.case_ids if c in cases)
    w = case_walkthrough(cases[cid], b, load_routing_config())
    assert w["available"]
    assert [r["rule"] for r in w["rules"]][-1] == "answer"
    assert set(w["modes"]) == {"economy", "balanced", "accuracy"}
    assert "always_strongest" in w["outcomes"] and w["analysis"]


def test_frontier_comparison_counts_every_case(data):
    b, cases = data
    fc = frontier_comparison(b, cases)
    n = len([c for c in b.case_ids if c in cases])
    for d in fc["head_to_head"].values():
        assert sum(d["overall"].values()) == n
    sota = next(r for r in fc["summary"] if r["key"] == "always_strongest")
    assert sota["score_vs_frontier"] == 1.0


def test_confidence_stats_shape(data):
    b, cases = data
    s = jev_confidence_stats(b, cases)
    assert 0 <= s["difficulty"]["accuracy"] <= 1
    assert sum(x["n"] for x in s["difficulty"]["calibration"]) == s["difficulty"]["n"]
