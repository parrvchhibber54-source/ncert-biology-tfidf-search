import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from librarian import (
    InputError, Librarian, Passage, Question, check_output, main, read_jsonl,
    tokenize, preview,
)


def passage(pid, text, pages=("page-1",)):
    return Passage(pid, "doc-1", text, pages)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            passage("p-b", "chloroplast photosynthesis chlorophyll"),
            passage("p-a", "mitochondria cristae ATP respiration"),
            passage("p-c", "Guard cells stomata"),
            passage("p-d", "stomata opening closing"),
        ]
        self.index = Librarian(self.docs)

    def test_exact_terms_rank_relevant_document_first(self):
        self.assertEqual(self.index.search("Where do mitochondria produce ATP?")[0].passage.passage_id,
                         "p-a")

    def test_unknown_terms_return_empty(self):
        self.assertEqual(self.index.search("zzqxxunfound"), [])

    def test_only_stop_words_return_empty(self):
        self.assertEqual(self.index.search("what is the"), [])

    def test_blank_question_returns_empty_at_search_layer(self):
        self.assertEqual(self.index.search("  "), [])

    def test_unknown_tokens_do_not_change_known_token_weights(self):
        self.assertEqual(self.index.search("stomata"), self.index.search("stomata unknownxyz"))

    def test_top_k_and_fewer_than_k(self):
        self.assertEqual(len(self.index.search("stomata", 1)), 1)
        self.assertEqual(len(self.index.search("stomata", 100)), 2)

    def test_scores_are_positive_bounded_and_sorted(self):
        scores = [hit.score for hit in self.index.search("stomata guard opening", 20)]
        self.assertTrue(all(0 < score <= 1 for score in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_exact_vector_similarity_is_one(self):
        hit = self.index.search("chloroplast photosynthesis chlorophyll")[0]
        self.assertAlmostEqual(hit.score, 1.0, places=12)

    def test_ties_use_passage_id_not_input_order(self):
        docs = [passage("z", "ATP mitochondria"), passage("a", "ATP mitochondria")]
        want = ["a", "z"]
        for ordered in (docs, list(reversed(docs))):
            result = Librarian(ordered).search("ATP", 2)
            self.assertEqual([hit.passage.passage_id for hit in result], want)

    def test_shared_page_preserved_in_distinct_hits(self):
        result = Librarian([passage("1", "cell"), passage("2", "cell")]).search("cell", 2)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].passage.source_page_ids, result[1].passage.source_page_ids)

    def test_two_adjacent_page_ids_preserved(self):
        p = passage("joined", "bridge text", ("page-2", "page-3"))
        self.assertEqual(Librarian([p]).search("bridge")[0].passage.source_page_ids,
                         ("page-2", "page-3"))

    def test_rare_term_higher_idf(self):
        idx = Librarian([passage("p1", "cell cristae"),
                         passage("p2", "cell"), passage("p3", "cell")])
        self.assertGreater(idx.idf["cristae"], idx.idf["cell"])
        self.assertAlmostEqual(idx.idf["cristae"], math.log(4/2) + 1)

    def test_sublinear_tf_and_l2_cosine(self):
        idx = Librarian([passage("p1", "cell cell ATP")])
        expected = (1 + math.log(2)) / math.sqrt((1 + math.log(2))**2 + 1)
        self.assertAlmostEqual(idx.search("CELL")[0].score, expected)

    def test_unicode_normalization_fullwidth_and_case(self):
        self.assertEqual(tokenize("ＡＴＰ: Café  Mitochondria"), ["atp", "café", "mitochondria"])
        self.assertEqual(self.index.search("ＡＴＰ"), self.index.search("atp"))

    def test_invalid_top_k(self):
        for k in (0, -1, 1.5, True):
            with self.subTest(top_k=k), self.assertRaises(InputError):
                self.index.search("ATP", k)

    def test_duplicate_passage_id_rejected(self):
        with self.assertRaises(InputError):
            Librarian([passage("same", "cell"), passage("same", "ATP")])

    def test_empty_corpus_or_vocab_rejected(self):
        for corpus in ([], [passage("p", "the and")]):
            with self.subTest(corpus=corpus), self.assertRaises(InputError):
                Librarian(corpus)

    def test_passage_missing_fields_and_bad_source_ids(self):
        base = {"passage_id":"p", "document_id":"doc", "text":"cell", "source_page_ids":["p1"]}
        for bad in (None, [], ["p1","p1"], ["a","b","c"], [3], "p1"):
            with self.subTest(bad=bad), self.assertRaises(InputError):
                Passage.from_record({**base,"source_page_ids":bad})
        with self.assertRaises(InputError):
            Passage.from_record({**base,"text":" "})

    def test_question_schema(self):
        self.assertEqual(Question.from_record({"question_id":"q","question":"cell"}).question, "cell")
        with self.assertRaises(InputError):
            Question.from_record({"question_id":"q","question":" "})

    def test_preview_truncation(self):
        self.assertEqual(preview("word\n\n word", 5), "word…")


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.passages = self.root / "passages.jsonl"
        self.questions = self.root / "questions.jsonl"
        self.results = self.root / "results.jsonl"
        self.passages.write_text(
            json.dumps({"passage_id":"p1","document_id":"d1","text":"cell mitochondria ATP",
                        "source_page_ids":["page-001"]}) + "\n", encoding="utf-8",
        )
        self.questions.write_text(
            '{"question_id":"unrelated-id","question":"ATP"}\n'
            '{"question_id":"no-match","question":"zzquux"}\n', encoding="utf-8",
        )

    def run_cli(self, *extra):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = main(["--passages", str(self.passages), "--questions", str(self.questions),
                           "--output", str(self.results), "--preview-length", "0", *extra])
        return status, stdout.getvalue(), stderr.getvalue()

    def test_cli_contract_and_no_match(self):
        status, output, _ = self.run_cli()
        self.assertEqual(status, 0)
        rows = list(read_jsonl(self.results))
        self.assertEqual(rows, [{"question_id":"unrelated-id","passage_ids":["p1"]},
                                {"question_id":"no-match","passage_ids":[]}])
        self.assertIn("document=d1", output)
        self.assertIn("page-001", output)
        self.assertNotIn("cell mitochondria ATP", output)
        self.assertIn("[]", output)

    def test_duplicate_question_ids_fail_without_overwriting_output(self):
        self.questions.write_text('{"question_id":"q","question":"ATP"}\n'*2, encoding="utf-8")
        self.results.write_text("existing", encoding="utf-8")
        code, _, errors = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("Duplicate question_id", errors)
        self.assertEqual(self.results.read_text(), "existing")

    def test_invalid_jsonl_is_reported_with_line_number(self):
        self.questions.write_text('{"question_id":"q","question":"ATP"}\nnot-json\n')
        code, _, errors = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("questions.jsonl:2", errors)
        self.assertFalse(self.results.exists())

    def test_input_cannot_be_output_even_via_symlink(self):
        alias = self.root / "alias.jsonl"
        alias.symlink_to(self.passages)
        with self.assertRaises(InputError):
            check_output(alias, self.passages)

    def test_non_jsonl_destination_rejected(self):
        with self.assertRaises(InputError):
            check_output(self.root / "results.pdf", self.passages)

    def test_hard_link_output_rejected(self):
        import os
        os.link(self.passages, self.results)
        with self.assertRaises(InputError):
            check_output(self.results, self.passages)

    def test_cli_single_question(self):
        with contextlib.redirect_stdout(io.StringIO()):
            status = main(["--passages", str(self.passages), "--question", "ATP",
                           "--question-id", "single", "--output", str(self.results)])
        self.assertEqual(status, 0)
        self.assertEqual(list(read_jsonl(self.results)),
                         [{"question_id":"single","passage_ids":["p1"]}])


if __name__ == "__main__":
    unittest.main()
