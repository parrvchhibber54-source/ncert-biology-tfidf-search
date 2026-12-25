"""Independently audit a saved official Page Recall report (post-ranking only).

The audit never generates or changes rankings. Fraction arithmetic provides a
second implementation of the aggregate and per-question recall calculation.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path


def load_by_id(path: Path, field: str) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    indexed = {row[field]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Duplicate {field} in {path}")
    return indexed


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify(questions, labels, passages, rankings, report):
    require(questions.keys() == labels.keys(), "Question/label IDs differ")
    require(rankings.keys() <= questions.keys(), "Unknown ranked question")
    per_question = {row["question_id"]: row for row in report["per_question"]}
    require(len(per_question) == len(report["per_question"]), "Duplicate report question")
    require(per_question.keys() == questions.keys(), "Report question IDs differ")
    cutoffs = report["k_values"]
    require(cutoffs == [1, 3, 5, 10], "Expected cutoffs 1, 3, 5, 10")
    sums = {k: Fraction(0) for k in cutoffs}
    answerable = excluded = missing = 0
    for qid in questions:
        label = labels[qid]
        eligible = label["answerable"]
        gold = set(label["relevant_page_ids"])
        ranks = rankings.get(qid, {"passage_ids": []})["passage_ids"]
        require(len(ranks) <= 10 and len(ranks) == len(set(ranks)), f"Invalid ranked IDs: {qid}")
        require(set(ranks) <= passages.keys(), f"Unknown passage: {qid}")
        actual = per_question[qid]
        require(actual["answerable"] is eligible, f"Answerable flag mismatch: {qid}")
        require(actual["retrieval_result_present"] is (qid in rankings), f"Presence mismatch: {qid}")
        missing += int(qid not in rankings)
        if not eligible:
            excluded += 1
            require(not gold and all(actual["page_recall"][str(k)] is None for k in cutoffs),
                    f"Unsupported question must be excluded: {qid}")
            continue
        answerable += 1
        require(bool(gold), f"Answerable question has no gold pages: {qid}")
        previous = Fraction(0)
        for k in cutoffs:
            covered = set()
            for pid in ranks[:k]:
                covered.update(passages[pid]["source_page_ids"])
            fraction = Fraction(len(gold.intersection(covered)), len(gold))
            require(previous <= fraction <= 1, f"Non-monotonic or invalid recall: {qid}")
            require(math.isclose(float(fraction), actual["page_recall"][str(k)],
                                 rel_tol=0, abs_tol=1e-12), f"Recall@{k} mismatch: {qid}")
            sums[k] += fraction
            previous = fraction
    require(answerable > 0, "No answerable questions")
    for field, value in (("answerable_questions", answerable),
                         ("unanswerable_questions_excluded", excluded),
                         ("missing_retrieval_results", missing)):
        require(report[field] == value, f"Count mismatch: {field}")
    averages = {k: total / answerable for k, total in sums.items()}
    for k, fraction in averages.items():
        require(math.isclose(float(fraction), report["overall_page_recall"][str(k)],
                             rel_tol=0, abs_tol=1e-12), f"Overall Recall@{k} mismatch")
    return answerable, excluded, missing, averages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("questions", "qrels", "passages", "results", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        answerable, excluded, missing, averages = verify(
            load_by_id(args.questions, "question_id"), load_by_id(args.qrels, "question_id"),
            load_by_id(args.passages, "passage_id"), load_by_id(args.results, "question_id"),
            json.loads(args.report.read_text(encoding="utf-8")),
        )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"Audit failed: {exc}\n")
    print(f"Audit passed: {answerable} answerable, {excluded} excluded, {missing} missing")
    for k, value in averages.items():
        print(f"Page Recall@{k}: {float(value):.4f} (exact fraction {value})")


if __name__ == "__main__":
    main()
