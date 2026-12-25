"""Synthetic, label-independent regression checks for Task 05 batch rankings."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from librarian import Librarian, Passage, main, read_jsonl


class BenchmarkContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.passages = self.root / "passages.jsonl"
        self.questions = self.root / "questions.jsonl"
        self.results = self.root / "results.jsonl"
        self.corpus = [
            {"passage_id": f"p-{i:02}", "document_id": "doc", "text": f"cell ATP marker{i}",
             "source_page_ids": [f"page-{i:02}"]}
            for i in range(15)
        ]
        self.write_jsonl(self.passages, self.corpus)

    @staticmethod
    def write_jsonl(path, records):
        path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")

    def rank(self, questions, top_k=10):
        self.write_jsonl(self.questions, questions)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["--passages", str(self.passages), "--questions", str(self.questions),
                                   "--output", str(self.results), "--top-k", str(top_k),
                                   "--preview-length", "0"]), 0)
        return list(read_jsonl(self.results))

    def test_complete_batch_with_no_match_rows(self):
        q = [{"question_id": f"query-{i}", "question": "ATP" if i < 50 else "zzqxxunseen"}
             for i in range(60)]
        rows = self.rank(q)
        self.assertEqual(len(rows), 60)
        self.assertEqual([r["question_id"] for r in rows], [x["question_id"] for x in q])
        self.assertTrue(all(len(r["passage_ids"]) == 10 for r in rows[:50]))
        self.assertTrue(all(r["passage_ids"] == [] for r in rows[50:]))
        for row in rows:
            self.assertEqual(set(row), {"question_id", "passage_ids"})
            self.assertEqual(len(row["passage_ids"]), len(set(row["passage_ids"])))
            self.assertTrue(set(row["passage_ids"]) <= {p["passage_id"] for p in self.corpus})

    def test_question_id_is_not_a_ranking_feature(self):
        rows = self.rank([{"question_id": "marker0", "question": "ATP"},
                          {"question_id": "marker14", "question": "ATP"}])
        self.assertEqual(rows[0]["passage_ids"], rows[1]["passage_ids"])

    def test_extraneous_label_fields_do_not_influence_ranking(self):
        original = {"question_id": "q", "question": "ATP"}
        expected = self.rank([original])
        altered = {**original, "relevant_page_ids": ["page-14"], "answerable": False,
                   "metadata": {"chapter": "marker14"}}
        self.assertEqual(self.rank([altered]), expected)

    def test_reordering_questions_does_not_change_individual_rankings(self):
        qs = [{"question_id": "a", "question": "marker3"},
              {"question_id": "b", "question": "marker7"},
              {"question_id": "c", "question": "unseenword"}]
        self.assertEqual(self.rank(qs), list(reversed(self.rank(list(reversed(qs))))))

    def test_rankings_repeat_byte_for_byte_and_ignore_passage_order(self):
        q = [{"question_id": "q", "question": "ATP"}]
        self.rank(q)
        expected = self.results.read_bytes()
        self.rank(q)
        self.assertEqual(self.results.read_bytes(), expected)
        self.write_jsonl(self.passages, list(reversed(self.corpus)))
        self.rank(q)
        self.assertEqual(self.results.read_bytes(), expected)

    def test_cutoffs_are_prefixes_of_same_ordering(self):
        index = Librarian([Passage.from_record(row) for row in self.corpus])
        full = index.search("ATP marker3", 10)
        self.assertEqual(len(full), 10)
        self.assertEqual(full[0].passage.passage_id, "p-03")
        for k in (1, 3, 5):
            self.assertEqual(index.search("ATP marker3", k), full[:k])

    def test_distinct_passages_share_page_without_deduplication(self):
        ps = [Passage("a", "doc", "ATP", ("page-1",)),
              Passage("b", "doc", "ATP", ("page-1",)),
              Passage("c", "doc", "ATP", ("page-2",))]
        hits = Librarian(ps).search("ATP", 3)
        self.assertEqual([h.passage.passage_id for h in hits], ["a", "b", "c"])
        self.assertEqual([h.passage.source_page_ids for h in hits],
                         [("page-1",), ("page-1",), ("page-2",)])


if __name__ == "__main__":
    unittest.main()
