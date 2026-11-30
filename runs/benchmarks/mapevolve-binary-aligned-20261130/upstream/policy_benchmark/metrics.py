"""Aggregate per-case picks into the reported metrics.

All rates are computed per policy x query type x split, over cases with
in_metrics = true. Accuracy counts every case (an unanswered answerable case is
wrong). Coverage and selective accuracy separate "how often it answers" from
"how often it is right when it answers".
"""

from __future__ import annotations

import random
from statistics import mean, median
from typing import Any, Optional

from policy_benchmark.common import Case
from policy_benchmark.policies import Pick

MIN_N = 5  # below this a rate is reported as "not measurable"


def _rate(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den else None


def percentile(xs: list[float], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 3)


def bootstrap_ci(values: list[float], seed: int, n: int) -> tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    rng = random.Random(seed)
    k = len(values)
    stats = sorted(mean(values[rng.randrange(k)] for _ in range(k)) for _ in range(n))
    return round(stats[int(0.025 * n)], 4), round(stats[min(int(0.975 * n), n - 1)], 4)


def paired_diff_ci(a: list[float], b: list[float], seed: int, n: int) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Mean of a - b over the same cases, with a case-resampled 95% interval."""
    if not a or len(a) != len(b):
        return None, None, None
    d = [x - y for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(d, seed, n)
    return round(mean(d), 4), lo, hi


def summarize(cases: list[Case], picks: list[Pick], seed: int, n_boot: int) -> dict[str, Any]:
    """`cases` and `picks` are aligned (same order, same length)."""
    n = len(cases)
    ans = [(c, p) for c, p in zip(cases, picks) if c.expected_behavior == "answer"]
    abst = [(c, p) for c, p in zip(cases, picks) if c.expected_behavior == "abstain"]
    answered = [(c, p) for c, p in ans if p.outcome.answered]
    correct = [float(p.outcome.correct) for p in picks]
    lo, hi = bootstrap_ci(correct, seed, n_boot)
    costs = [p.cost for p in picks if p.model is not None or p.outcome.status == "declined"]
    lats = [p.latency for p in picks if p.outcome.status not in ("missing",)]
    out: dict[str, Any] = {
        "n": n,
        "accuracy": _rate(sum(correct), n), "accuracy_ci_low": lo, "accuracy_ci_high": hi,
        "n_answerable": len(ans),
        "coverage": _rate(len(answered), len(ans)),
        "selective_accuracy": _rate(sum(p.outcome.correct for _, p in answered), len(answered)),
        "n_should_abstain": len(abst),
        "abstain_correct_rate": _rate(sum(p.outcome.correct for _, p in abst), len(abst)),
        "over_refusal_rate": _rate(sum(not p.outcome.answered for _, p in ans), len(ans)),
        "declined": sum(p.outcome.status == "declined" for p in picks),
        "errors": sum(p.outcome.status == "error" for p in picks),
        "unread_or_missing": sum(p.outcome.status in ("unread", "missing") for p in picks),
        "mean_cost_usd": round(mean(costs), 6) if costs else None,
        "total_cost_usd": round(sum(costs), 4) if costs else None,
        "n_cost_estimated": sum(p.cost_estimated for p in picks),
        "median_latency_s": percentile(lats, 0.5),
        "p95_latency_s": percentile(lats, 0.95),
        "models_used": "|".join(f"{k}:{v}" for k, v in sorted(_counts(p.model or "declined" for p in picks).items())),
    }
    qt = cases[0].query_type if cases else None
    if qt == "cross_view_matching":
        out.update(_cross_view(ans))
    elif qt == "temporal_comparison":
        out.update(_temporal(ans))
    return out


def _counts(xs) -> dict[str, int]:
    d: dict[str, int] = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return d


def _cross_view(ans: list[tuple[Case, Pick]]) -> dict[str, Any]:
    answered = [(c, p) for c, p in ans if p.outcome.answered]
    tp = sum(c.same_building and p.outcome.pred_same for c, p in answered)
    fp = sum((not c.same_building) and p.outcome.pred_same for c, p in answered)
    fn = sum(c.same_building and not p.outcome.pred_same for c, p in answered)
    prec, rec = _rate(tp, tp + fp), _rate(tp, tp + fn)
    hn = [(c, p) for c, p in ans if c.labels.get("hard_negative") == "true"]
    return {
        "precision_same": prec, "recall_same": rec,
        "f1_same": round(2 * prec * rec / (prec + rec), 4) if prec and rec else None,
        "n_hard_negatives": len(hn),
        "hard_negative_false_match_rate": _rate(sum(bool(p.outcome.pred_same) for _, p in hn), len(hn)),
    }


def _temporal(ans: list[tuple[Case, Pick]]) -> dict[str, Any]:
    step1 = [(c, p) for c, p in ans if p.outcome.pred_same is not None]
    diff = [(c, p) for c, p in ans if c.same_building is False]
    same = [(c, p) for c, p in ans if c.same_building is True]
    step2 = [(c, p) for c, p in same if p.outcome.pred_same is True and p.outcome.pred_changed is not None]
    unchanged = [(c, p) for c, p in same if c.changed is False]
    changed = [(c, p) for c, p in same if c.changed is True]
    return {
        "step1_n": len(step1),
        "step1_matching_accuracy": _rate(sum(p.outcome.pred_same == c.same_building for c, p in step1), len(step1)),
        "n_different_building": len(diff),
        "different_building_detected": _rate(sum(p.outcome.pred_same is False for _, p in diff), len(diff)),
        "step2_n": len(step2),
        "step2_change_accuracy": _rate(sum(p.outcome.pred_changed == c.changed for c, p in step2), len(step2)),
        "n_unchanged": len(unchanged),
        "false_change_rate": _rate(sum(p.outcome.pred_changed is True for _, p in unchanged), len(unchanged)),
        "n_changed": len(changed),
        "changed_detected": (_rate(sum(p.outcome.pred_changed is True for _, p in changed), len(changed))
                             if len(changed) >= MIN_N else None),
        "changed_detected_note": "" if len(changed) >= MIN_N else f"not measurable (n={len(changed)} < {MIN_N})",
    }


def correctness_vector(picks: list[Pick]) -> list[float]:
    return [float(p.outcome.correct) for p in picks]


def cost_vector(picks: list[Pick]) -> list[float]:
    return [p.cost for p in picks]
