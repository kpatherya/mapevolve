from __future__ import annotations

import pytest
from langchain_typesafe import ClassifierResponse, NoulAnswer

from jev_router.actions import coordinate_tool, decide_action, haversine_m, parse_coordinates
from jev_router.answer_check import AnswerChecker, heuristic_check


def with_flags(c, **kw):
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_coordinate_tool_distance_and_direction():
    text = "Landmark in Image A: 52.5163 N, 13.3777 E. Landmark in Image B: 52.5186 N, 13.3762 E."
    assert [p[0] for p in parse_coordinates(text)] == ["Image A", "Image B"]
    out = coordinate_tool(text)
    assert "275 m" in out and "Farther north: Image B" in out
    assert coordinate_tool("no coordinates here") is None


def test_haversine_paris_rome():
    assert haversine_m((48.8584, 2.2945), (41.8902, 12.4922)) == pytest.approx(1_109_000, rel=0.01)


def test_use_tools_runs_coordinate_tool(classification_factory, routing_config):
    c = with_flags(classification_factory(task="spatial_reasoning"), needs_external_tools=0.8)
    d = decide_action(c, routing_config, "A: 48.85 N, 2.29 E. B: 41.89 N, 12.49 E.")
    assert d.action == "use_tools" and d.implemented and "Great-circle distance" in d.tool_result


def test_use_tools_without_tool_marks_unimplemented(classification_factory, routing_config):
    c = with_flags(classification_factory(task="factual_retrieval"), needs_external_tools=0.9, answerable_from_inputs=0.1)
    d = decide_action(c, routing_config)
    assert d.action == "use_tools" and not d.implemented and "decline any part" in d.prompt_note


def test_decline_when_unanswerable_and_no_tool(classification_factory, routing_config):
    c = with_flags(classification_factory(), answerable_from_inputs=0.05, needs_external_tools=0.1)
    assert decide_action(c, routing_config).action == "decline"


def test_recognition_is_not_declined(classification_factory, routing_config):
    c = with_flags(classification_factory(task="landmark_identification"), answerable_from_inputs=0.1,
                   needs_external_tools=0.3)
    d = decide_action(c, routing_config)
    assert d.action == "answer" and d.prompt_note is None and "not declining" in d.reasons[0]


def test_recognition_skips_unimplemented_tool_note(classification_factory, routing_config):
    c = with_flags(classification_factory(task="landmark_identification"), answerable_from_inputs=0.1,
                   needs_external_tools=0.8)
    d = decide_action(c, routing_config)
    assert d.action == "answer" and d.prompt_note is None


def test_recognition_still_runs_a_real_tool(classification_factory, routing_config):
    c = with_flags(classification_factory(task="landmark_identification"), needs_external_tools=0.8)
    d = decide_action(c, routing_config, "A: 48.85 N, 2.29 E. B: 41.89 N, 12.49 E.")
    assert d.action == "use_tools" and d.implemented


def test_recognition_exemption_can_be_turned_off(classification_factory, routing_config):
    cfg = {**routing_config, "actions": {**routing_config["actions"], "recognition_types": []}}
    c = with_flags(classification_factory(task="landmark_identification"), answerable_from_inputs=0.1,
                   needs_external_tools=0.8)
    assert decide_action(c, cfg).action == "use_tools"


def test_verify_note_reflects_alignment(classification_factory, routing_config):
    c = with_flags(classification_factory(task="cross_view_matching"), needs_pair_verification=0.9)
    c.input_features = {"n_images": 2, "pair": {"viewpoint_alignment": "unaligned", "keypoints": {"inliers": 3}}}
    d = decide_action(c, routing_config)
    assert d.action == "verify_then_answer" and "could not align" in d.prompt_note


def test_plain_answer(classification_factory, routing_config):
    c = classification_factory()
    c.input_features = {"n_images": 2}
    assert decide_action(c, routing_config).action == "answer"


def test_heuristic_check_orders_risk(classification_factory):
    c = classification_factory(difficulty="hard")
    risky = heuristic_check("The most significant structural change is that a tower was removed and a wing added.",
                            "What changed?", c)
    safe = heuristic_check("No meaningful structural change is visible; only lighting differs.", "What changed?", c)
    assert risky.risk > safe.risk
    assert risky.source == "heuristic_answer_check"


def test_jev_answer_check_sends_images(sample_images, classification_factory):
    calls = []

    class FakeJev:
        def invoke(self, request, config=None):
            calls.append(request)
            return ClassifierResponse(model="jev", answers={
                "unsupported_visual_claim": NoulAnswer(type="noul", noul=0.7),
                "unsupported_fact": NoulAnswer(type="noul", noul=0.1),
                "answers_question": NoulAnswer(type="noul", noul=0.9)})

    res = AnswerChecker(decision_model=FakeJev()).check("A spire was removed.", "What changed?", sample_images,
                                                        classification_factory())
    assert res.source == "jev_answer_check" and res.risk == 0.7
    assert len(calls[0]["state"]["images"]) == 2


def test_answer_check_falls_back_on_error(sample_images, classification_factory):
    class Broken:
        def invoke(self, request, config=None):
            raise TimeoutError("slow")

    res = AnswerChecker(decision_model=Broken()).check("No change.", "What changed?", sample_images,
                                                       classification_factory())
    assert res.source == "heuristic_answer_check" and "slow" in res.error


# ---------------------------------------------------------------- per-source thresholds
def test_thresholds_differ_by_classifier_source():
    from jev_router.actions import action_thresholds

    cfg = {"actions": {"flag_threshold": 0.5, "by_source": {"jev": {"verify_signal": "query_type"},
                                                           "heuristic_fallback": {"verify_threshold": 0.65}}}}
    assert action_thresholds(cfg, "jev")["verify_signal"] == "query_type"
    assert action_thresholds(cfg, "jev")["verify_threshold"] == 0.5
    assert action_thresholds(cfg, "heuristic_fallback")["verify_threshold"] == 0.65
    assert action_thresholds(cfg, "heuristic_fallback")["verify_signal"] == "flag"


def test_verify_can_follow_query_type_instead_of_flag():
    from tests.conftest import make_classification
    from jev_router.actions import decide_action

    c = make_classification(task="cross_view_matching")
    c.needs_pair_verification = 0.1          # Jev's flag says no ...
    c.answerable_from_inputs = 0.9
    c.input_features = {"n_images": 2, "pair": {"viewpoint_alignment": "unaligned"}}
    flag_cfg = {"actions": {}}
    type_cfg = {"actions": {"by_source": {"jev": {"verify_signal": "query_type"}}}}
    assert decide_action(c, flag_cfg).action == "answer"
    assert decide_action(c, type_cfg).action == "verify_then_answer"  # ... the query type says yes
    t = make_classification(task="temporal_comparison")
    t.answerable_from_inputs = 0.9
    t.input_features = c.input_features
    assert decide_action(t, type_cfg).action == "answer"


def test_image_aware_defaults_to_config_for_jev_only(monkeypatch):
    from jev_router import classify_cache

    monkeypatch.setattr(classify_cache, "load_routing_config", lambda: {"jev": {"image_aware": True}})
    assert classify_cache.resolve_image_aware(None, "jev") is True
    assert classify_cache.resolve_image_aware(False, "jev") is False
    assert classify_cache.resolve_image_aware(None, "heuristic") is False
