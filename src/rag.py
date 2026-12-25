"""RAG over HBank's public documents.

Four steps:
  1. CHUNK  - split each markdown file into pieces (default: one piece per "## " section)
  2. EMBED  - turn each chunk into a vector (a list of numbers that captures its meaning) with Gemini
  3. STORE  - save the vectors to disk, so they're only rebuilt when a document or a setting changes
  4. SEARCH - find the chunks that best match the question, in one of three ways:
       vector  : embed the question the same way, closest vectors first (matches MEANING)
       keyword : BM25, a smarter word count (matches EXACT WORDS and numbers)
       hybrid  : both rankings merged with Reciprocal Rank Fusion

Each chunk keeps its document's `topic` (from the front matter), so a search can be filtered by topic,
and the list of `sections` it contains, so the evaluation can tell whether it holds the right answer.

Settings come from the environment (or `.env`): GEMINI_API_KEY and GEMINI_EMBED_MODEL (the embedding model).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
EMBED_DIM = 768  # shorter vectors: smaller index, almost the same quality

Chunk = dict[str, Any]
Chunker = Callable[[Path], list[Chunk]]


def embed_model() -> str:
    """The embedding model name from GEMINI_EMBED_MODEL; raises a clear error if it isn't set."""
    model = os.getenv("GEMINI_EMBED_MODEL")
    if not model:
        raise RuntimeError("GEMINI_EMBED_MODEL is not set. Add it to .env (see .env.example) or to the environment.")
    return model


# ---------------------------------------------------------------- 1. chunking
def parse_doc(path: str | Path) -> tuple[dict[str, str], str]:
    """Split a markdown file into its front matter (title, topic, ...) and its body."""
    text = Path(path).read_text(encoding="utf-8")
    meta = {}
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
        text = text[m.end() :]
    return meta, text


def chunk_by_heading(path: str | Path) -> list[Chunk]:
    """One chunk per "## " section; text before the first section becomes the "Overview" chunk."""
    meta, body = parse_doc(path)
    title = meta.get("title", Path(path).stem)
    topic = meta.get("topic", "general")
    chunks, section, lines = [], "Overview", []

    def flush() -> None:
        content = "\n".join(lines).strip()
        if content:
            chunks.append(
                {
                    "source": Path(path).name,
                    "title": title,
                    "topic": topic,
                    "section": section,
                    "sections": [section],
                    "header": f"{title} - {section}",
                    "text": content,
                }
            )

    for line in body.splitlines():
        if line.startswith("# "):  # the document title: already in the metadata
            continue
        if line.startswith("## "):
            flush()
            section, lines = line[3:].strip(), []
        else:
            lines.append(line)
    flush()
    return chunks


def _words_with_sections(path: str | Path) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Every word of the document body, each labelled with the section it belongs to."""
    meta, body = parse_doc(path)
    words, section = [], "Overview"
    for line in body.splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            section = line[3:].strip()
            line = line[3:]  # a plain chunker keeps the heading text as ordinary words
        words += [(w, section) for w in line.split()]
    return meta, words


def _make_chunk(
    path: str | Path,
    meta: dict[str, str],
    piece: list[tuple[str, str]],
    section_sizes: dict[str, int],
    label: str,
) -> Chunk:
    """A chunk from a list of (word, section) pairs. It "contains" a section if it holds at least half
    of that section's words, or if at least half of the chunk itself comes from that section."""
    counts = {}
    for _, s in piece:
        counts[s] = counts.get(s, 0) + 1
    sections = [s for s, n in counts.items() if n >= 0.5 * min(section_sizes[s], len(piece))]
    title = meta.get("title", Path(path).stem)
    return {
        "source": Path(path).name,
        "title": title,
        "topic": meta.get("topic", "general"),
        "section": label,
        "sections": sections,
        "header": title,
        "text": " ".join(w for w, _ in piece),
    }


def chunk_fixed(path: str | Path, size: int = 60, overlap: int = 15) -> list[Chunk]:
    """Fixed-size windows of `size` words, each overlapping the previous one by `overlap` words.
    The usual approach for long, unstructured text: it ignores headings completely."""
    meta, words = _words_with_sections(path)
    section_sizes = {}
    for _, s in words:
        section_sizes[s] = section_sizes.get(s, 0) + 1
    chunks, start = [], 0
    while start < len(words):
        piece = words[start : start + size]
        chunks.append(_make_chunk(path, meta, piece, section_sizes, f"words {start + 1}-{start + len(piece)}"))
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


def chunk_whole(path: str | Path) -> list[Chunk]:
    """The whole document as one chunk."""
    meta, words = _words_with_sections(path)
    section_sizes = {}
    for _, s in words:
        section_sizes[s] = section_sizes.get(s, 0) + 1
    return [_make_chunk(path, meta, words, section_sizes, "(whole document)")]


def _describe(chunker: Chunker) -> str:
    """A short text that changes whenever the chunking settings change (part of the index fingerprint)."""
    func = getattr(chunker, "func", chunker)  # functools.partial keeps the settings
    return f"{func.__name__}{sorted(getattr(chunker, 'keywords', {}).items())}"


# ---------------------------------------------------------------- keyword search (BM25)
def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers. "$35,000" → "35000", "6.62%" → "6.62". No stemming: "month" ≠ "months"."""
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower().replace(",", ""))


class BM25:
    """Keyword search. Basically TF-IDF with two tweaks:
    - a word that repeats in a chunk counts less and less (k1 controls how fast it saturates)
    - long chunks don't win just because they contain more words (b controls the length penalty)"""

    def __init__(self, texts: Iterable[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]  # word counts per chunk
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_length = self.lengths.mean()
        n_docs, df = len(self.docs), Counter(w for d in self.docs for w in d)
        # IDF: a word found in few chunks is informative, a word found everywhere ("the") is not
        self.idf = {w: np.log(1 + (n_docs - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def scores(self, query: str) -> np.ndarray:
        """One score per chunk; 0 = no word in common with the query."""
        s = np.zeros(len(self.docs))
        for w in set(tokenize(query)):
            if w not in self.idf:
                continue
            tf = np.array([d[w] for d in self.docs], dtype=float)
            s += (
                self.idf[w]
                * tf
                * (self.k1 + 1)
                / (tf + self.k1 * (1 - self.b + self.b * self.lengths / self.avg_length))
            )
        return s


RRF_K = 60  # the usual constant in Reciprocal Rank Fusion: 1st place = 1/61, 2nd = 1/62, ...


# ---------------------------------------------------------------- 2-4. embed, store, search
class DocIndex:
    """Chunks, vectors and a BM25 index for one folder of markdown documents.

    The index is saved in `index_dir` and reused while its fingerprint matches; otherwise the
    documents are chunked and embedded again (an API call).
    """

    def __init__(
        self,
        docs_dir: str | Path = "docs/hbank_public",
        index_dir: str | Path = "models/docs_index",
        chunker: Chunker = chunk_by_heading,
        add_header: bool = True,
        mode: str = "vector",
    ) -> None:
        self.docs_dir, self.index_dir = Path(docs_dir), Path(index_dir)
        self.chunker, self.add_header = chunker, add_header  # add_header: put the title (+ section) above each chunk
        self.mode = mode  # default search: "vector", "keyword" or "hybrid"
        self.embed_model = embed_model()
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self._load_or_build()

    @property
    def topics(self) -> list[str]:
        """Every topic found in the documents' front matter, sorted."""
        return sorted({c["topic"] for c in self.chunks})

    def _fingerprint(self) -> str:
        # Changes whenever a document, the chunking, the embedding model or the vector size changes → rebuild
        h = hashlib.sha256(f"{self.embed_model}|{EMBED_DIM}|{_describe(self.chunker)}|{self.add_header}".encode())
        for p in sorted(self.docs_dir.glob("*.md")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
        return h.hexdigest()

    def _embed(self, texts: list[str], task_type: str, batch_size: int = 100) -> np.ndarray:
        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            for attempt in range(3):  # free tier: wait and retry on temporary errors
                try:
                    result = self.client.models.embed_content(
                        model=self.embed_model,
                        contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
                    )
                    break
                except Exception as e:
                    if attempt < 2 and any(
                        c in str(e) for c in ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")
                    ):
                        time.sleep(20 * (attempt + 1))
                        continue
                    raise
            vectors.extend(e.values for e in result.embeddings)
        v = np.array(vectors, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)  # length 1 → dot product = cosine similarity

    def _load_or_build(self) -> None:
        chunks_path, vectors_path = self.index_dir / "chunks.json", self.index_dir / "vectors.npy"
        fingerprint = self._fingerprint()
        if chunks_path.exists() and vectors_path.exists():
            saved = json.loads(chunks_path.read_text(encoding="utf-8"))
            if saved.get("fingerprint") == fingerprint:  # documents unchanged → reuse the saved index
                self.chunks, self.vectors = saved["chunks"], np.load(vectors_path)
                self.bm25 = BM25(self._texts())
                self.rebuilt = False
                return

        self.chunks = [c for p in sorted(self.docs_dir.glob("*.md")) for c in self.chunker(p)]
        self.vectors = self._embed(self._texts(), "RETRIEVAL_DOCUMENT")
        self.bm25 = BM25(self._texts())
        self.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(vectors_path, self.vectors)
        chunks_path.write_text(
            json.dumps({"fingerprint": fingerprint, "chunks": self.chunks}, indent=1), encoding="utf-8"
        )
        self.rebuilt = True

    def _texts(self) -> list[str]:
        """What gets embedded and keyword-searched: the chunk, with its header on top if add_header."""
        return [
            f"{c.get('header', c['title'] + ' - ' + c['section'])}\n{c['text']}" if self.add_header else c["text"]
            for c in self.chunks
        ]

    def embed_queries(self, queries: Iterable[str]) -> np.ndarray:
        """Embed many questions in ONE API call (used by the evaluation); returns one row per question."""
        return self._embed(list(queries), "RETRIEVAL_QUERY")

    def search(self, query: str, top_k: int = 3, topic: str | None = None, mode: str | None = None) -> list[Chunk]:
        """The top_k best chunks for the query, optionally only from one topic."""
        mode = mode or self.mode
        q = None if mode == "keyword" else self.embed_queries([query])[0]  # keyword search needs no API call
        return self.search_with(query, q, top_k, topic, mode)

    def search_by_vector(self, q: np.ndarray, top_k: int = 3, topic: str | None = None) -> list[Chunk]:
        """Vector search for a question that is already embedded."""
        return self.search_with(None, q, top_k, topic, "vector")

    def _ranking(self, query: str | None, q: np.ndarray | None, mode: str) -> tuple[np.ndarray, np.ndarray]:
        """Chunk numbers from best to worst, and the score of every chunk."""
        if mode in ("vector", "hybrid"):
            vec_scores = self.vectors @ q  # cosine similarity with every chunk
            vec_order = np.argsort(-vec_scores)
        if mode in ("keyword", "hybrid"):
            kw_scores = self.bm25.scores(query)
            kw_order = [i for i in np.argsort(-kw_scores) if kw_scores[i] > 0]  # only chunks sharing a word
        if mode == "vector":
            return vec_order, vec_scores
        if mode == "keyword":
            return np.array(kw_order, dtype=int), kw_scores  # a chunk with no word in common is never returned
        # hybrid: Reciprocal Rank Fusion. Each list gives a chunk 1 / (RRF_K + its rank); the totals decide.
        # Ranks, not raw scores, because cosine (~0.7) and BM25 (~12) are on different scales.
        rrf = np.zeros(len(self.chunks))
        for rank, i in enumerate(vec_order, start=1):
            rrf[i] += 1 / (RRF_K + rank)
        for rank, i in enumerate(kw_order, start=1):
            rrf[i] += 1 / (RRF_K + rank)
        return np.argsort(-rrf), rrf

    def search_with(
        self,
        query: str | None,
        q: np.ndarray | None,
        top_k: int = 3,
        topic: str | None = None,
        mode: str = "vector",
    ) -> list[Chunk]:
        """The search itself: query = the question's text (for keyword), q = its vector (for vector)."""
        order, scores = self._ranking(query, q, mode)
        results = []
        for i in order:  # best first
            c = self.chunks[i]
            if topic and c["topic"] != topic:
                continue
            results.append(
                {
                    "source": c["source"],
                    "title": c["title"],
                    "section": c["section"],
                    "sections": c.get("sections", [c["section"]]),
                    "topic": c["topic"],
                    "text": c["text"],
                    "score": round(float(scores[i]), 4),
                }
            )
            if len(results) == top_k:
                break
        return results
