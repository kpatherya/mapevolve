"""What each policy picks for each case, and whether that pick was right.

All policies choose among the same cached answers, so they differ only in
which model they use (and the router may also decline).

Policies
  jev_<mode>      the router as configured: Jev classification -> action -> RoutingPolicy.route(mode)
                  -> failover chain. Declines without calling a model when the action is `decline`.
                  Latency includes classification (Jev call + pair features).
  cheap_only      RoutingPolicy.cheapest_eligible(): lowest estimated cost, every case
  best_single     RoutingPolicy.strongest(): highest overall score in the current registry (round 1), every case
  most_expensive  the pool model with the highest estimated cost per query, every case
  oracle          per case, the cheapest model whose answer was right (cheapest model if none was)
Baselines always answer: they have no decline step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from jev_router.actions import decide_action
from jev_router.policy import RoutingPolicy
from jev_router.schemas import QueryClassification
from policy_benchmark.common import Case
from policy_benchmark.extract import answer_text, lead_verdict

SAME_MAP = {"yes": True, "not_stated": True, "no": False}   # not_stated counts as "same" (agreed rule)
CHANGED_MAP = {"yes": True, "no": False}


# --------------------------------------------------------------------------- scoring one answer
@dataclass
class Outcome:
    status: str                       # answered | abstained | declined | error | unread | missing
    answered: bool
    correct: bool
    pred_same: Optional[bool] = None
    pred_changed: Optional[bool] = None
    form: dict[str, Any] = field(default_factory=dict)


def score_answer(case: Case, form: Optional[dict[str, Any]]) -> Outcome:
    """Compare a verdict form with the case labels."""
    if form is None:
        return Outcome("unread", False, False)
    abstain_expected = case.expected_behavior == "abstain"
    if case.query_type == "cross_view_matching":
        pred_same = {"yes": True, "no": False}.get(form.get("verdict"))
        answered = pred_same is not None
        correct = (not answered) if abstain_expected else (answered and pred_same == case.same_building)
        return Outcome("answered" if answered else "abstained", answered, correct, pred_same, None, form)
    pred_same = SAME_MAP.get(form.get("same_place"))
    pred_changed = CHANGED_MAP.get(form.get("changed")) if pred_same else None
    answered = pred_same is False or (pred_same is True and pred_changed is not None)
    if abstain_expected:
        correct = not answered
    elif case.same_building is False:
        correct = pred_same is False
    else:
        correct = pred_same is True and pred_changed == case.changed
    return Outcome("answered" if answered else "abstained", answered, correct, pred_same, pred_changed, form)


def declined(case: Case) -> Outcome:
    return Outcome("declined", False, case.expected_behavior == "abstain")


# --------------------------------------------------------------------------- per-model records
@dataclass
class ModelAnswer:
    key: str
    status: str                       # ok | error | missing
    cost: Optional[float] = None
    cost_source: Optional[str] = None
    latency: Optional[float] = None
    text: str = ""
    outcome: Optional[Outcome] = None


def model_answers(case: Case, resp_rows: dict[str, dict[str, Any]], err_rows: dict[str, dict[str, Any]],
                  readings: Any) -> dict[str, ModelAnswer]:
    """resp_rows / err_rows: model_key -> cached row for this case's exact prompt."""
    out = {}
    for key in set(resp_rows) | set(err_rows):
        row = resp_rows.get(key) or err_rows[key]
        res = row["result"]
        ok = key in resp_rows
        ma = ModelAnswer(key, "ok" if ok else "error", res.get("cost_usd"), res.get("cost_source"),
                         res.get("latency_seconds"), answer_text(res) if ok else "")
        if not ok:
            ma.outcome = Outcome("error", False, False)
        elif case.query_type == "cross_view_matching":
            v = lead_verdict(res)
            if v is None:
                r = readings.cached("cross_view", ma.text) if ma.text else None
                v = (r or {}).get("form", {}).get("verdict")
                ma.outcome = score_answer(case, {"verdict": v, "via": "reader"} if r else None)
            else:
                ma.outcome = score_answer(case, {"verdict": v, "via": "first_word"})
        else:
            r = readings.cached("temporal", ma.text) if ma.text else None
            ma.outcome = score_answer(case, r["form"] if r else None)
        out[key] = ma
    return out


# --------------------------------------------------------------------------- policies
@dataclass
class Pick:
    policy: str
    model: Optional[str]
    outcome: Outcome
    cost: float
    latency: float
    attempts: list[str] = field(default_factory=list)
    action: Optional[str] = None
    cost_estimated: bool = False


def _fixed(policy: str, key: Optional[str], answers: dict[str, ModelAnswer], case: Case) -> Pick:
    a = answers.get(key) if key else None
    if a is None:
        return Pick(policy, key, Outcome("missing", False, False), 0.0, 0.0, [key] if key else [])
    return Pick(policy, key, a.outcome, a.cost or 0.0, a.latency or 0.0, [key],
                cost_estimated=str(a.cost_source or "").startswith("estimated"))


def router_pick(mode: str, case: Case, cls_row: dict[str, Any], policy: RoutingPolicy, routing_cfg: dict[str, Any],
                answers: dict[str, ModelAnswer], budget: Optional[float]) -> Pick:
    cls = QueryClassification.from_dict(cls_row["classification"])
    action = decide_action(cls, routing_cfg, None)
    wall = float(cls_row.get("wall_seconds") or 0.0)
    name = f"jev_{mode}"
    if action.action == "decline":
        return Pick(name, None, declined(case), 0.0, wall, [], action.action)
    decision = policy.route(cls, len(case.images), mode, budget)
    chain = [k for k in [decision.selected_key, *decision.fallback_keys] if k]
    cost, latency, tried = 0.0, wall, []
    for key in chain:
        a = answers.get(key)
        if a is None:
            return Pick(name, key, Outcome("missing", False, False), cost, latency, tried + [key], action.action)
        tried.append(key)
        cost += a.cost or 0.0
        latency += a.latency or 0.0
        if a.status == "ok":
            return Pick(name, key, a.outcome, cost, latency, tried, action.action,
                        str(a.cost_source or "").startswith("estimated"))
    return Pick(name, chain[0] if chain else None, Outcome("error", False, False), cost, latency, tried, action.action)


def oracle_pick(case: Case, answers: dict[str, ModelAnswer]) -> Pick:
    ok = [a for a in answers.values() if a.status == "ok" and a.outcome and a.outcome.status != "unread"]
    if not ok:
        return Pick("oracle", None, Outcome("missing", False, False), 0.0, 0.0)
    right = [a for a in ok if a.outcome.correct]
    best = min(right or ok, key=lambda a: (a.cost or 0.0, a.latency or 0.0, a.key))
    return Pick("oracle", best.key, best.outcome, best.cost or 0.0, best.latency or 0.0, [best.key],
                cost_estimated=str(best.cost_source or "").startswith("estimated"))


def baseline_models(policy: RoutingPolicy, pool: list[str]) -> dict[str, Optional[str]]:
    costs = {k: policy.registry.estimate_cost(k, 2)[0] for k in pool}
    return {
        "cheap_only": policy.cheapest_eligible(2, allowed_keys=pool),
        "best_single": policy.strongest(2, allowed_keys=pool),
        "most_expensive": max((k for k in pool if costs[k] is not None), key=costs.get, default=None),
    }


POLICY_LABELS = {
    "jev_economy": "Jev router, economy (headline)",
    "jev_balanced": "Jev router, balanced",
    "jev_accuracy": "Jev router, accuracy",
    "cheap_only": "Cheap-only",
    "best_single": "Best single / frontier",
    "most_expensive": "Most expensive model",
    "oracle": "Oracle (upper bound)",
}
