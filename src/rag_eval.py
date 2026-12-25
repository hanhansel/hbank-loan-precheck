"""Retrieval evaluation: does search() find the section a human said it should find?

The answer key is eval/retrieval_questions.json. For each question:
  expected = the sections that answer it ("file.md > Section"); [] = the documents can't answer it.

For every question we record the RANK of the first correct section in the top MAX_K results. Then:
  hit@k = share of questions whose correct section is somewhere in the top k
  MRR   = average of 1/rank (1st → 1, 2nd → 0.5, 3rd → 0.33, not in the top MAX_K → 0)
Both are computed on the answerable questions only. The unanswerable ones are used for the
"I don't know" question instead: is their best similarity score lower than for real questions?

A retrieved chunk counts as correct if it contains one of the expected sections (see `sections` in rag.py),
so the same answer key works for any chunking.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from src.rag import Chunk, DocIndex

MAX_K = 5

Question = dict[str, Any]


def load_questions(path: str | Path = "eval/retrieval_questions.json") -> list[Question]:
    """The answer key: a list of questions with their expected sections."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def chunk_key(result: Chunk) -> str:
    """A search result as "file.md > Section"."""
    return f"{result['source']} > {result['section']}"


def contains_answer(result: Chunk, expected: Sequence[str]) -> bool:
    """True if the result holds one of the expected sections."""
    return any(f"{result['source']} > {s}" in expected for s in result["sections"])


def evaluate(
    index: DocIndex,
    questions: list[Question],
    max_k: int = MAX_K,
    query_vectors: Sequence[np.ndarray | None] | np.ndarray | None = None,
    mode: str = "vector",
) -> pd.DataFrame:
    """One row per question: where the first correct chunk landed, what came first, and how many words
    the top 3 chunks hold (= roughly what Gemini has to read). mode = "vector", "keyword" or "hybrid"."""
    if mode == "keyword":
        query_vectors = [None] * len(questions)  # keyword search needs no embeddings
    elif query_vectors is None:  # one API call for all questions
        query_vectors = index.embed_queries([q["question"] for q in questions])
    rows = []
    for q, vec in zip(questions, query_vectors):
        results = index.search_with(q["question"], vec, top_k=max_k, mode=mode)
        rank = next((i + 1 for i, r in enumerate(results) if contains_answer(r, q["expected"])), None)
        keys = [chunk_key(r) for r in results]
        rows.append(
            {
                "id": q["id"],
                "group": q["id"][:2],
                "lang": q["lang"],
                "answerable": bool(q["expected"]),
                "question": q["question"],
                "expected": q["expected"],
                "rank": rank,
                "top1": keys[0] if keys else None,  # keyword search can find nothing
                "top1_score": results[0]["score"] if results else 0.0,
                "top3": keys[:3],
                "words_top3": sum(len(r["text"].split()) for r in results[:3]),
            }
        )
    df = pd.DataFrame(rows)
    df["rank"] = df["rank"].astype("Int64")  # whole numbers; <NA> = not in the top max_k
    return df


def summarize(df: pd.DataFrame, ks: Sequence[int] = (1, 3, 5)) -> pd.DataFrame:
    """hit@k and MRR on the answerable questions: all of them, then English vs Indonesian."""
    ans = df[df["answerable"]].copy()
    cols = []
    for k in ks:
        ans[f"hit@{k}"] = ans["rank"].le(k).fillna(False).astype(bool)  # not found counts as a miss
        cols.append(f"hit@{k}")
    ans["MRR"] = (1 / ans["rank"]).fillna(0).astype(float)
    cols.append("MRR")
    table = pd.concat([ans[cols].mean().rename("all"), ans.groupby("lang")[cols].mean().T], axis=1)
    table.loc["questions"] = [len(ans)] + ans["lang"].value_counts().reindex(table.columns[1:]).tolist()
    return table.round(3)


def language_pairs(df: pd.DataFrame, questions: list[Question]) -> pd.DataFrame:
    """The same question in English and Indonesian, side by side."""
    pairs = {q["id"]: q["note"].removeprefix("pair of ").strip() for q in questions if q["note"].startswith("pair of")}
    d = df.set_index("id")
    return pd.DataFrame(
        [
            {
                "english": en,
                "indonesian": i,
                "rank_en": d.at[en, "rank"],
                "rank_id": d.at[i, "rank"],
                "score_en": d.at[en, "top1_score"],
                "score_id": d.at[i, "top1_score"],
            }
            for i, en in pairs.items()
        ]
    )


def score_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Best similarity score: questions the documents CAN answer vs questions they can't."""
    g = df.groupby("answerable")["top1_score"].agg(["count", "min", "mean", "max"])
    return g.rename(index={True: "answerable", False: "not answerable"})


def compare_chunking(
    strategies: dict[str, tuple[Callable[..., list[Chunk]], bool]],
    questions: list[Question],
    docs_dir: str | Path = "docs/hbank_public",
    base_dir: str | Path = "models/chunk_experiments",
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build one index per chunking strategy and score them all on the same questions.
    strategies = {name: (chunker, add_header)}. The questions are embedded once and reused:
    a question's vector doesn't depend on how the documents were cut."""
    rows, results, query_vectors = [], {}, None
    for name, (chunker, add_header) in strategies.items():
        index = DocIndex(docs_dir, f"{base_dir}/{name}", chunker=chunker, add_header=add_header)
        if query_vectors is None:
            query_vectors = index.embed_queries([q["question"] for q in questions])
        res = evaluate(index, questions, query_vectors=query_vectors)
        s = summarize(res)["all"]
        answerable = res[res["answerable"]]
        rows.append(
            {
                "strategy": name,
                "chunks": len(index.chunks),
                "avg_words_per_chunk": round(sum(len(c["text"].split()) for c in index.chunks) / len(index.chunks)),
                "hit@1": s["hit@1"],
                "hit@3": s["hit@3"],
                "MRR": s["MRR"],
                "words_sent_top3": round(answerable["words_top3"].mean()),
            }
        )
        results[name] = res
    return pd.DataFrame(rows).set_index("strategy"), results


def compare_modes(
    index: DocIndex, questions: list[Question], modes: Sequence[str] = ("vector", "keyword", "hybrid")
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Score the same index with each search mode. Groups: en = English customer words,
    id = Bahasa Indonesia, ex = questions with exact terms and numbers."""
    query_vectors = index.embed_queries([q["question"] for q in questions])  # embedded once, reused
    rows, results = [], {}
    for mode in modes:
        res = evaluate(index, questions, query_vectors=query_vectors, mode=mode)
        ans = res[res["answerable"]]
        hit3 = ans["rank"].le(3).fillna(False).astype(bool)
        row = {
            "mode": mode,
            "hit@1": ans["rank"].le(1).fillna(False).astype(bool).mean(),
            "hit@3": hit3.mean(),
            "MRR": (1 / ans["rank"]).fillna(0).astype(float).mean(),
        }
        for g in sorted(ans["group"].unique()):  # hit@3 per question group
            row[f"hit@3 ({g})"] = hit3[ans["group"] == g].mean()
        rows.append(row)
        results[mode] = res
    return pd.DataFrame(rows).set_index("mode").round(3), results
