"""Answer evaluation: is Gemini's FINAL ANSWER faithful to what it was given, and correct?

rag_eval.py asked about retrieval: did search find the right passage?
This file asks about generation, the "G" in RAG:
  - faithfulness : share of the answer's claims that the sources (passages + tool results) support
  - grounded     : the answer has NO unsupported claim at all
  - correct      : the answer contains the main point of the reference answer in the answer key
  - cites source : the answer names the document the answer comes from
  - for questions the documents can't answer: does it say so, without inventing anything?

The claims are checked by a second Gemini call, the "judge" (LLM-as-a-judge). The judge is also an LLM and can
be wrong, so read some of its verdicts yourself before trusting the numbers.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import TYPE_CHECKING, Any, Iterable

import pandas as pd
from google import genai
from google.genai import types

from src.assistant import HBankAssistant
from src.llm import DEFAULT_MODEL

if TYPE_CHECKING:
    from src.engine import Customer, PrecheckEngine
    from src.rag import DocIndex
    from src.rag_eval import Question

JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", DEFAULT_MODEL)
TEMPORARY = ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "overloaded")

JUDGE_PROMPT = """You check answers written by a bank's assistant against the SOURCES it was given.

QUESTION: {question}

SOURCES (the only information the assistant had):
{sources}

ANSWER:
{answer}

REFERENCE (a correct answer written by a human; may be empty):
{reference}

Do this:
1. Split the ANSWER into its factual claims. Skip greetings, offers to help, and suggestions to contact the bank.
2. For each claim, "supported" is true only if the SOURCES state it or it follows directly from them
   (simple arithmetic on numbers in the SOURCES counts). A claim that might be true in real life but is not in
   the SOURCES is NOT supported.
3. "covers_reference" is true if the ANSWER contains the main point of the REFERENCE (null if the REFERENCE is empty).
4. "says_no_info" is true if the ANSWER says it doesn't have the information that was asked for.

Reply with JSON only, in this shape:
{{"claims": [{{"claim": "...", "supported": true}}], "covers_reference": true, "says_no_info": false}}"""


def ask_assistant(
    engine: PrecheckEngine, customer: Customer, doc_index: DocIndex, question: str
) -> tuple[str, list[dict[str, Any]]]:
    """A fresh assistant for every question (no earlier conversation), like a new chat."""
    bot = HBankAssistant(engine, customer, doc_index=doc_index)
    return bot.ask(question) or "", bot.tool_log


def sources_text(tool_log: list[dict[str, Any]]) -> str:
    """Everything the tools returned during the answer: this is all Gemini knew."""
    parts = []
    for step in tool_log:
        if step["tool"] == "search_hbank_docs":
            for r in step["result"].get("results", []):
                parts.append(f"[{r['title']} > {r['section']}]\n{r['text']}")
        else:
            parts.append(f"[{step['tool']} result]\n{json.dumps(step['result'])}")
    return "\n\n".join(parts) or "(no sources: no tool was called)"


def parse_json(text: str | None) -> dict[str, Any] | None:
    """The judge's reply as a dict (None if it isn't valid JSON)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def judge(
    client: genai.Client, question: str, sources: str, answer: str, reference: str = "", retries: int = 3
) -> dict[str, Any] | None:
    """Ask the judge model to check one answer's claims against its sources; None if the reply isn't JSON."""
    prompt = JUDGE_PROMPT.format(question=question, sources=sources, answer=answer, reference=reference)
    config = types.GenerateContentConfig(temperature=0, response_mime_type="application/json")
    for attempt in range(retries):
        try:
            response = client.models.generate_content(model=JUDGE_MODEL, contents=prompt, config=config)
            return parse_json(response.text)
        except Exception as e:
            if attempt < retries - 1 and any(c in str(e) for c in TEMPORARY):
                time.sleep(20 * (attempt + 1))
                continue
            raise


def evaluate_answers(
    engine: PrecheckEngine,
    customer: Customer,
    doc_index: DocIndex,
    questions: list[Question],
    ids: Iterable[str],
    pause: float = 4,
) -> pd.DataFrame:
    """Ask the assistant each selected question, then let the judge check the answer. One row per question."""
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    titles = {c["source"]: c["title"] for c in doc_index.chunks}
    rows = []
    for q in [q for q in questions if q["id"] in ids]:
        answer, log = ask_assistant(engine, customer, doc_index, q["question"])
        verdict = judge(client, q["question"], sources_text(log), answer, q.get("reference", "")) or {}
        claims = verdict.get("claims", [])
        n, ok = len(claims), sum(bool(c.get("supported")) for c in claims)
        expected_titles = {titles[e.split(" > ")[0]] for e in q["expected"]}
        rows.append(
            {
                "id": q["id"],
                "answerable": bool(q["expected"]),
                "question": q["question"],
                "answer": answer,
                "tools": [s["tool"] for s in log],
                "claims": n,
                "supported": ok,
                "faithfulness": ok / n if n else 1.0,  # no claims at all (e.g. "I don't know") = nothing invented
                "unsupported": [c.get("claim") for c in claims if not c.get("supported")],
                "correct": verdict.get("covers_reference"),
                "cites_source": any(t.lower() in answer.lower() for t in expected_titles) if expected_titles else None,
                "says_no_info": verdict.get("says_no_info"),
                "judge_ok": bool(verdict),
            }
        )
        time.sleep(pause)  # stay under the free tier's requests per minute
    return pd.DataFrame(rows)


def summarize_answers(df: pd.DataFrame) -> pd.Series:
    """The answer-quality summary: one number per metric."""
    a, u = df[df["answerable"]], df[~df["answerable"]]

    def flag(s: pd.Series) -> pd.Series:  # True only for True; False and None (no verdict) count as False
        return s.eq(True)

    return pd.Series(
        {
            "answerable questions": len(a),
            "faithfulness (avg share of supported claims)": a["faithfulness"].mean(),
            "grounded (no unsupported claim)": (a["supported"] == a["claims"]).mean(),
            "correct (covers the reference answer)": flag(a["correct"]).mean(),
            "names the right document": flag(a["cites_source"]).mean(),
            "unanswerable questions": len(u),
            "says 'no information' without inventing": (
                flag(u["says_no_info"]) & (u["supported"] == u["claims"])
            ).mean(),
            "judge replies that failed to parse": int((~df["judge_ok"]).sum()),
        }
    ).round(3)
