"""Check the post-ranking auditor without using NCERT labels or passages."""
from fractions import Fraction
import unittest

from tools.audit_recall import verify


class RecallAuditTests(unittest.TestCase):
    def setUp(self):
        self.questions = {key: {"question_id": key} for key in ("a", "b", "c")}
        self.labels = {
            "a": {"answerable": True, "relevant_page_ids": ["page-1", "page-2"]},
            "b": {"answerable": True, "relevant_page_ids": ["page-3"]},
            "c": {"answerable": False, "relevant_page_ids": []},
        }
        self.passages = {key: {"source_page_ids": pages} for key, pages in (
            ("p1", ["page-1"]), ("p2", ["page-1"]), ("p3", ["page-2"]),
        )}
        self.rankings = {"a": {"passage_ids": ["p1", "p2", "p3"]},
                         "c": {"passage_ids": []}}
        self.report = {
            "k_values": [1, 3, 5, 10], "answerable_questions": 2,
            "unanswerable_questions_excluded": 1, "missing_retrieval_results": 1,
            "overall_page_recall": {"1": .25, "3": .5, "5": .5, "10": .5},
            "per_question": [
                {"question_id": "a", "answerable": True, "retrieval_result_present": True,
                 "page_recall": {"1": .5, "3": 1., "5": 1., "10": 1.}},
                {"question_id": "b", "answerable": True, "retrieval_result_present": False,
                 "page_recall": {str(k): 0. for k in (1, 3, 5, 10)}},
                {"question_id": "c", "answerable": False, "retrieval_result_present": True,
                 "page_recall": {str(k): None for k in (1, 3, 5, 10)}},
            ],
        }

    def audit(self):
        return verify(self.questions, self.labels, self.passages, self.rankings, self.report)

    def test_partial_full_missing_and_excluded(self):
        self.assertEqual(self.audit(), (2, 1, 1, {1: Fraction(1, 4), 3: Fraction(1, 2),
                                                 5: Fraction(1, 2), 10: Fraction(1, 2)}))

    def test_incorrect_aggregate_fails(self):
        self.report["overall_page_recall"]["10"] = 0.9
        with self.assertRaisesRegex(ValueError, "Overall Recall@10 mismatch"):
            self.audit()

    def test_incorrect_per_question_score_fails(self):
        self.report["per_question"][0]["page_recall"]["1"] = 1.
        with self.assertRaisesRegex(ValueError, "Recall@1 mismatch"):
            self.audit()

    def test_duplicate_ranked_passage_fails(self):
        self.rankings["a"]["passage_ids"] = ["p1", "p1"]
        with self.assertRaisesRegex(ValueError, "Invalid ranked IDs"):
            self.audit()


if __name__ == "__main__":
    unittest.main()
