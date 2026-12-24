"""Deterministic, CPU-only TF-IDF search over source-linked JSONL passages."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unicodedata


# Only common function words; keep domain words and negation.
STOP_WORDS = frozenset(
    "a an the and or of to in on at for from by with as is are was were be been "
    "being it its this that these those which what who where when how why do does "
    "did can could would should will has have had into about than then there "
    "their them they you your".split()
)
TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


class InputError(ValueError):
    """Invalid inputs or unsafe output destination."""


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [token for token in TOKEN_PATTERN.findall(normalized) if token not in STOP_WORDS]


def read_jsonl(path: Path):
    """Yield JSON objects, keeping actual line numbers in error messages."""
    with path.open(encoding="utf-8") as stream:
        for line_num, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InputError(f"{path}:{line_num}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise InputError(f"{path}:{line_num}: expected a JSON object")
            yield record


def required_string(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"Missing or empty string field: {key}")
    return value


@dataclass(frozen=True)
class Passage:
    passage_id: str
    document_id: str
    text: str
    source_page_ids: tuple[str, ...]

    @classmethod
    def from_record(cls, record: dict) -> Passage:
        source_pages = record.get("source_page_ids")
        if (
            not isinstance(source_pages, list)
            or len(source_pages) not in (1, 2)
            or any(not isinstance(page, str) or not page.strip() for page in source_pages)
            or len(set(source_pages)) != len(source_pages)
        ):
            raise InputError("source_page_ids must contain one or two distinct non-empty strings")
        return cls(
            required_string(record, "passage_id"),
            required_string(record, "document_id"),
            required_string(record, "text"),
            tuple(source_pages),
        )


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str

    @classmethod
    def from_record(cls, record: dict) -> Question:
        return cls(required_string(record, "question_id"), required_string(record, "question"))


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


class Librarian:
    """Build sparse, L2-normalized TF-IDF vectors and an inverted index once."""

    def __init__(self, passages: list[Passage]):
        if not passages:
            raise InputError("At least one passage is required")
        self.passages = {passage.passage_id: passage for passage in passages}
        if len(self.passages) != len(passages):
            raise InputError("Duplicate passage_id")
        counts = {p.passage_id: Counter(tokenize(p.text)) for p in passages}
        document_frequency: Counter[str] = Counter()
        for terms in counts.values():
            document_frequency.update(terms.keys())
        n = len(passages)
        self.idf = {term: math.log((n + 1) / (frequency + 1)) + 1
                    for term, frequency in document_frequency.items()}
        if not self.idf:
            raise InputError("Passage collection contains no searchable terms")
        self.postings: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for passage_id, terms in counts.items():
            for term, weight in self._vector(terms).items():
                self.postings[term].append((passage_id, weight))

    def _vector(self, terms: Counter[str]) -> dict[str, float]:
        # Use the vocabulary learned from the corpus; unknown terms have no weight.
        weights = {term: (1 + math.log(count)) * self.idf[term]
                   for term, count in terms.items() if term in self.idf}
        norm = math.sqrt(math.fsum(weight * weight for weight in weights.values()))
        return {term: weight / norm for term, weight in weights.items()} if norm else {}

    def search(self, question: str, top_k: int = 3) -> list[Hit]:
        if type(top_k) is not int or top_k < 1:
            raise InputError("top_k must be a positive integer")
        query_vector = self._vector(Counter(tokenize(question)))
        if not query_vector:
            return []
        contributions: dict[str, list[float]] = defaultdict(list)
        for term in sorted(query_vector):
            for passage_id, weight in self.postings[term]:
                contributions[passage_id].append(query_vector[term] * weight)
        scores = {pid: min(1.0, math.fsum(parts)) for pid, parts in contributions.items()}
        # Score descending, then lexical passage ID for deterministic ties.
        ranked = sorted((pid for pid in scores if scores[pid] > 0),
                        key=lambda pid: (-scores[pid], pid))
        return [Hit(self.passages[pid], scores[pid]) for pid in ranked[:top_k]]


def preview(text: str, limit: int) -> str:
    tidy = " ".join(text.split())
    return tidy if len(tidy) <= limit else tidy[:limit - 1] + "…"


def check_output(path: Path, *inputs: Path) -> Path:
    resolved = path.resolve()
    if resolved.suffix.lower() != ".jsonl":
        raise InputError("Results output must end in .jsonl")
    if any(resolved == record.resolve() for record in inputs):
        raise InputError("Results would overwrite an input")
    if resolved.exists() and (not resolved.is_file() or resolved.stat().st_nlink > 1):
        raise InputError("Choose an ordinary, non-hard-linked output file")
    return resolved


def write_results(path: Path, results: list[dict]) -> None:
    """Write complete results atomically, without leaving a partially written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=".rankings-", delete=False) as stream:
            temporary = Path(stream.name)
            for record in results:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", type=Path, required=True, help="Official passage JSONL")
    query_group = parser.add_mutually_exclusive_group(required=True)
    query_group.add_argument("--questions", type=Path, help="Question JSONL")
    query_group.add_argument("--question", help="One ad-hoc query")
    parser.add_argument("--question-id", default="interactive-001", help="ID for --question")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True, help="Ranked results JSONL")
    parser.add_argument("--preview-length", type=int, default=160,
                        help="Local text preview length (0 hides textbook text)")
    args = parser.parse_args(argv)
    try:
        if args.top_k < 1 or args.preview_length < 0:
            raise InputError("top_k must be positive and preview-length cannot be negative")
        inputs = [args.passages] + ([args.questions] if args.questions is not None else [])
        output = check_output(args.output, *inputs)
        passages = [Passage.from_record(record) for record in read_jsonl(args.passages)]
        if args.questions is not None:
            questions = [Question.from_record(record) for record in read_jsonl(args.questions)]
        else:
            questions = [Question.from_record({"question_id": args.question_id, "question": args.question})]
        if not questions:
            raise InputError("At least one question is required")
        if len({question.question_id for question in questions}) != len(questions):
            raise InputError("Duplicate question_id")
        librarian = Librarian(passages)
        print(f"Indexed {len(passages)} passages | vocabulary: {len(librarian.idf)} terms | K={args.top_k}")
        results = []
        for question in questions:
            hits = librarian.search(question.question, args.top_k)
            print(f"\n{question.question_id}: {question.question}")
            if not hits:
                print("  No positive-scoring matches: []")
            for rank, hit in enumerate(hits, 1):
                p = hit.passage
                print(f"  {rank}. {p.passage_id} | score={hit.score:.8f} | document={p.document_id}")
                print(f"     Page ID(s): {', '.join(p.source_page_ids)}")
                if args.preview_length:
                    print(f"     {preview(p.text, args.preview_length)}")
            results.append({"question_id": question.question_id,
                            "passage_ids": [hit.passage.passage_id for hit in hits]})
        write_results(output, results)
        print(f"\nSaved {len(results)} ranked results to {output}")
    except (InputError, OSError, UnicodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
