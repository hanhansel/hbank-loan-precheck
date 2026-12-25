"""RAG without the API: chunking, tokenizing and BM25 keyword search on the real documents."""

from collections import Counter
from pathlib import Path

import pytest

from src.rag import BM25, DocIndex, chunk_by_heading, parse_doc, tokenize

DOCS = sorted(Path("docs/hbank_public").glob("*.md"))


def _all_chunks():
    return [c for p in DOCS for c in chunk_by_heading(p)]


def test_chunk_by_heading_gives_33_chunks():
    assert len(_all_chunks()) == 33


def test_chunk_by_heading_keeps_every_word():
    for path in DOCS:
        _, body = parse_doc(path)
        lines = [line for line in body.splitlines() if not line.startswith("# ")]
        headings = [line[3:].strip() for line in lines if line.startswith("## ")]
        expected = Counter(w for line in lines if not line.startswith("## ") for w in line.split())

        chunks = chunk_by_heading(path)
        kept = Counter(w for c in chunks for w in c["text"].split())
        assert kept == expected, path.name
        assert set(headings) <= {c["section"] for c in chunks}, path.name


def test_tokenize_drops_dollar_sign_and_thousands_separator():
    assert tokenize("$35,000") == ["35000"]


def test_bm25_ranks_fees_section_first():
    chunks = _all_chunks()
    texts = [f"{c['header']}\n{c['text']}" for c in chunks]  # the same text DocIndex searches (add_header=True)
    scores = BM25(texts).scores("late payment fee $15")
    best = chunks[int(scores.argmax())]
    assert (best["source"], best["section"]) == ("rates_and_fees.md", "Fees")


def test_doc_index_needs_the_embedding_model_setting(monkeypatch):
    monkeypatch.delenv("GEMINI_EMBED_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with pytest.raises(RuntimeError, match="GEMINI_EMBED_MODEL"):
        DocIndex("docs/hbank_public", "models/docs_index")
