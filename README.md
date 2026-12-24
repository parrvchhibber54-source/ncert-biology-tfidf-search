# NCERT Biology TF-IDF Librarian

A compact, deterministic, CPU-only passage retriever for [OpenCode'26 RAG Under Pressure — Task 04](https://github.com/opencodeiiita/RAGUnderPressure/issues/136).

Enter a biology question or an input JSONL of questions, and retrieve up to K relevant passages with scores, document IDs and official source Page IDs. This is lexical retrieval, not answer generation: a high cosine score does not certify factual relevance.

## How it works

1. Normalize Unicode (NFKC and case folding), tokenize into alphanumeric words, and remove a small explicit set of common function words. Domain terms and negation remain.
2. Treat each passage as one document. Learn the vocabulary and smoothed inverse document frequency from passages only:

   `idf(t) = log((N + 1) / (df(t) + 1)) + 1`

3. Represent each term with sublinear term frequency, `(1 + log(count)) * idf(t)`, and L2-normalize each sparse vector.
4. Apply the same learned vocabulary and weights to a question. For unit-length vectors, their dot product is cosine similarity.
5. Return positive-scoring results only, sorted by descending similarity, then lexical passage ID for ties. Keep original page IDs and distinct passages, even when two share a page. An unknown or all-stop-word query returns an empty list.

No model, external API, GPU, answer-key labels or hardcoded results are used. The index uses sparse postings rather than building a dense query-by-document matrix.

## Requirements

Python 3.12 (retriever uses only its standard library). The upstream PDF extractor separately requires PyMuPDF; follow its [starter instructions](https://github.com/opencodeiiita/RAGUnderPressure/blob/main/starter/README.md).

These checks were executed in a Linux cloud workspace using Python 3.12.16 with already-installed PyMuPDF 1.26.6. Upstream recommends Python 3.12.10 and PyMuPDF 1.28.2; the exact recommended combination was not tested. The original PDF checksums, extraction and retrieval contracts passed on the available versions.

## Reproduce

Use sibling folders named `RAGUnderPressure` and `ncert-biology-tfidf-search`. Run these from their common parent:

```bash
git clone https://github.com/parrvchhibber54-source/ncert-biology-tfidf-search.git
git clone https://github.com/opencodeiiita/RAGUnderPressure.git
cd RAGUnderPressure
git checkout 0000485fab47cf8011ad0b766171a3201672fd54
# Follow starter/README.md to create an isolated Python environment,
# install starter/requirements.txt and download the complete project dataset.
# Put NCERT_RAG_DATA (including the original manifest) in this repository.
python scripts/extract_pages.py --output generated/task04-passages.jsonl
python scripts/validate_retrieval.py --passages generated/task04-passages.jsonl
cd ..
```

From the common parent, with the same active environment:

```bash
# Start with the official practice set; expected winners are sample-001 and sample-002.
python ncert-biology-tfidf-search/librarian.py \
  --passages RAGUnderPressure/examples/retrieval/passages-valid.jsonl \
  --questions RAGUnderPressure/examples/retrieval/queries.jsonl \
  --top-k 1 --preview-length 0 \
  --output RAGUnderPressure/generated/task04-practice-results.jsonl

# Run two independently authored questions, a rephrase, and an unknown term.
python ncert-biology-tfidf-search/librarian.py \
  --passages RAGUnderPressure/generated/task04-passages.jsonl \
  --questions ncert-biology-tfidf-search/examples/questions.jsonl \
  --top-k 3 --preview-length 0 \
  --output RAGUnderPressure/generated/task04-results.jsonl

cd RAGUnderPressure
python scripts/validate_retrieval.py --passages examples/retrieval/passages-valid.jsonl \
  --results generated/task04-practice-results.jsonl
python scripts/validate_retrieval.py --passages generated/task04-passages.jsonl \
  --results generated/task04-results.jsonl
cd ../ncert-biology-tfidf-search
python -m unittest discover -s tests -v
```

The practice search returned both expected top hits. The full run verified 32 PDF checksums, 480 extracted passages, and four validated ranking records. The unfamiliar term returned `[]`. All 27 unit/CLI tests passed.

For a one-off question (from the implementation directory), use:

```bash
python librarian.py --passages ../RAGUnderPressure/generated/task04-passages.jsonl \
  --question "What contributes to aerobic respiration?" --question-id local-001 \
  --top-k 3 --output ../RAGUnderPressure/generated/task04-one-query.jsonl
```

The default preview is short and local. Set `--preview-length 0` to hide extracted textbook text. Rankings use exactly the official JSONL schema: one object with `question_id` and ordered `passage_ids` per question. Score and provenance are printed separately.

## Limitations

- TF-IDF matches words rather than meaning; rephrasing can change ranking even if a question's intent is similar.
- Page-level chunks can contain several subjects, and the largest score is not a calibrated probability.
- This tool assumes the input provenance has been verified by the official validator. It checks local record shape and uniqueness but does not invent source pages.
- Keep the original PDFs, extracted text, generated rankings and any large outputs local; only source code, tests and original query examples belong in this implementation repository.

## Attribution

The corpus metadata, extractor, and retrieval validator are supplied by RAG Under Pressure. This implementation is separate from the upstream repository and uses its public retrieval contract.

## AI assistance disclosure

AI assistance was used to better understand the issue and strengthen test coverage. I worked on the fix, reviewed the changes, and confirmed that all 27 tests passed.
