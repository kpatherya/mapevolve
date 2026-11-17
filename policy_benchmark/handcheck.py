"""Export the answers people should check by hand.

    python -m policy_benchmark handcheck

Writes two CSVs to policy_benchmark/results/handcheck/ (never overwrites a file
that already has human answers in it):

reader_sample.csv    20 time-comparison answers picked by some policy, sampled
                     with a fixed seed across case kinds. Read each answer and fill
                     human_same_place (yes/no/uncertain/not_stated) and
                     human_changed (yes/no/uncertain/not_applicable), using the same
                     definitions as the reader. `report` then shows the agreement.
changed_answers.csv  every distinct answer that any policy picked on a changed pair.
                     Fill human_named_real_change (yes/partly/no) by comparing with
                     true_change, and human_invented_change (yes/no).
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict

from policy_benchmark.common import read_csv, write_csv
from policy_benchmark.report import evaluate

SAMPLE_SIZE = 20


def _kind(c) -> str:
    if c.expected_behavior == "abstain":
        return "abstain"
    if c.same_building is False:
        return "different"
    return "changed" if c.changed else "unchanged"


def _has_human(path, col: str) -> bool:
    return path.exists() and any(r.get(col) for r in read_csv(path))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m policy_benchmark handcheck")
    ap.add_argument("--force", action="store_true", help="overwrite even if human answers exist")
    args = ap.parse_args(argv)
    ev = evaluate()
    out = ev.cfg["results_dir"] / "handcheck"
    out.mkdir(parents=True, exist_ok=True)

    # distinct (case, model) answers chosen by any policy
    chosen: dict[tuple[str, str], list[str]] = defaultdict(list)
    for p, picks in ev.picks.items():
        for c, pk in zip(ev.cases, picks):
            if c.query_type == "temporal_comparison" and pk.model and pk.outcome.status not in ("error", "missing"):
                chosen[(c.case_id, pk.model)].append(p)
    by_id = {c.case_id: c for c in ev.cases}

    def row(cid, model):
        a = ev.answers[cid][model]
        c = by_id[cid]
        f = a.outcome.form if a.outcome else {}
        return {"case_id": cid, "model": model, "policies": "|".join(chosen[(cid, model)]),
                "true_change": c.labels.get("true_change", ""), "answer": a.text,
                "reader_same_place": f.get("same_place", ""), "reader_changed": f.get("changed", "")}

    f1 = out / "reader_sample.csv"
    if _has_human(f1, "human_same_place") and not args.force:
        print(f"kept {f1} (already has human answers; --force to overwrite)")
    else:
        rng = random.Random(ev.cfg["seed"])
        strata: dict[str, list] = defaultdict(list)
        for cid, model in sorted(chosen):
            if by_id[cid].in_metrics:
                strata[_kind(by_id[cid])].append((cid, model))
        picked, kinds = [], sorted(strata)
        pools = {k: rng.sample(v, len(v)) for k, v in strata.items()}
        while len(picked) < SAMPLE_SIZE and any(pools.values()):
            for k in kinds:  # round-robin over kinds so rare kinds are represented
                if pools[k] and len(picked) < SAMPLE_SIZE:
                    picked.append(pools[k].pop())
        rows = [{**row(cid, m), "kind": _kind(by_id[cid]), "human_same_place": "", "human_changed": "", "notes": ""}
                for cid, m in picked]
        for r in rows:  # people should not see the label or the reader's answer first
            r.pop("true_change")
        write_csv(f1, rows, ["case_id", "model", "policies", "kind", "answer", "human_same_place", "human_changed",
                             "reader_same_place", "reader_changed", "notes"])
        print(f"wrote {f1} ({len(rows)} answers)")

    f2 = out / "changed_answers.csv"
    if _has_human(f2, "human_named_real_change") and not args.force:
        print(f"kept {f2} (already has human answers; --force to overwrite)")
    else:
        rows = [{**row(cid, m), "in_metrics": by_id[cid].in_metrics, "human_named_real_change": "",
                 "human_invented_change": "", "notes": ""}
                for cid, m in sorted(chosen) if by_id[cid].changed]
        write_csv(f2, rows, ["case_id", "in_metrics", "model", "policies", "true_change", "answer", "reader_changed",
                             "human_named_real_change", "human_invented_change", "notes"])
        print(f"wrote {f2} ({len(rows)} answers)")
    return 0
