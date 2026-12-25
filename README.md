<a id="top"></a>

<div align="center">

# **HBank Loan Pre-Check**

<b><ins>A RAG-powered loan assistant where code makes the decision, the LLM only explains it, and every policy answer is grounded in the bank's own documents, with each part measured instead of assumed</ins></b>

</div>

<br>

<details open>
<summary><b>Table of Contents</b></summary>

1. [Project Overview](#project-overview)
2. [Tech Stack](#tech-stack)
3. [How It Works](#how-it-works)
4. [Skills Learned](#skills-learned)
5. [Challenges and Solutions](#challenges-and-solutions)
6. [Project Structure](#project-structure)
7. [Extra Things](#extra-things)
8. [Credits and Contact](#credits-and-contact)

</details>

---

## <ins>Project Overview</ins>

A loan pre-check for a fictional Indonesian bank that tells an existing customer whether a personal loan is likely, why, and what to change, built so that a rules engine and an XGBoost model make the decision, an LLM explains it through tool calling, and a RAG pipeline answers every policy question from the bank's own documents.

### ▸ Problem

Most loan applicants get a yes or a no without a single reason. Many bank chatbots answer policy questions from the model's memory, so they can happily invent a fee that doesn't exist. And letting an LLM make the credit decision itself is worse: it isn't deterministic, it can be talked into leaking the bank's internal thresholds, and it can follow instructions hidden inside the text it reads. I wanted a system where the decision is auditable code, the language model only explains, and every policy answer can be traced back to a real document.

### ▸ Objectives

- Learn **RAG** end to end by building every piece myself (chunking, embeddings, vector search, context injection) instead of hiding it behind a framework.
- **Measure** the RAG pipeline with an evaluation set, and let the numbers pick the chunking, the search mode and the "I don't know" policy.
- Keep the loan decision in **code**: hard rules plus a calibrated **XGBoost** risk model with **SHAP** reasons.
- Make the LLM safe for a bank: **data isolation by design**, no threshold leaks, and resistance to **prompt injection**, tested rather than assumed.
- Ship it as a working **Streamlit** app.

### ▸ Context

A personal portfolio project, built alone over about a month (November to December 2026) while studying Data Science at Bina Nusantara University. The main goal was to learn RAG and LLM tool calling properly, on a zero budget, so everything runs on free tools and the free tier of the Gemini API. The bank, its documents and the customers' names are fictional; the loan data is real and public (Lending Club).

<p align="right">(<a href="#top">back to top</a>)</p>

---

## <ins>Tech Stack</ins>

> The tools I **used** and what I used them **for**.

| Category | Tool | What I Used It For |
|:---|:---|:---|
| **Language** | `Python` | The data pipeline, the risk model, the decision engine, the RAG pipeline, the evaluations and the app |
| **Data / Storage** | `NumPy` (`.npy`) + JSON, `pyarrow` | A hand-built vector store (one vector per chunk plus chunk metadata, re-embedded only when a document changes); the cleaned dataset as Parquet |
| **Data Processing** | `pandas`, `NumPy` | Cleaning 2.26M loans, building features, and every evaluation table |
| **AI / ML** | `xgboost`, `scikit-learn`, `shap`, `google-genai` | The risk model; the logistic-regression baseline, split and metrics; per-customer reason codes and plots; the Gemini API for tool calling, embeddings and the answer judge |
| **Visualization** | `matplotlib`, `seaborn`, `streamlit` | EDA and evaluation charts; the demo app (sign-in, pre-check form, result card, chat) |
| **Libraries** | `python-dotenv`, `kagglehub` | Loading the API key from `.env`; downloading the dataset outside the repo |
| **Tools** | Git, Jupyter, WSL (Ubuntu) | Version control; one notebook with a *why / found / decided* note after every step; the Linux dev environment |

<p align="right">(<a href="#top">back to top</a>)</p>

---

## <ins>How It Works</ins>

> A customer asks a question → the engine decides → the LLM picks its tools → RAG retrieves the right bank passages → the answer explains the result and names its source.

```
Customer → Pre-check engine (rules + XGBoost + SHAP) → LLM tool loop → RAG over bank documents → Answer with source
```

```mermaid
flowchart LR
    U(["Customer"]) --> APP["Streamlit app"]
    subgraph MINE["My code: holds all the data"]
        APP --> LOOP["Tool loop<br/>llm.py"]
        LOOP -->|"run_precheck / what_to_change"| ENG["Pre-check engine<br/>rules + XGBoost + SHAP"]
        LOOP -->|"search_hbank_docs"| IDX["RAG index<br/>33 chunks, 768-dim vectors"]
        ENG -->|"customer_view only"| LOOP
        IDX -->|"top 3 passages"| LOOP
    end
    subgraph GEM["Gemini API: sees only what I send"]
        LLM["Chat model"]
    end
    LOOP <-->|"history + tool menu / tool requests"| LLM
    LOOP --> APP
```

<p align="center"><sub><i>Figure 1: everything left of the line stays on my side; the model only ever sees the text I put in the request.</i></sub></p>

### ▸ 1. The decision lives in code

- **Data:** 2.26M Lending Club loans. Recent loans hadn't finished yet, so the finished ones were mostly early defaults (*right-censoring*). A maturity filter keeps only loans old enough to have ended: **638,573 loans**, **14.5%** not repaid.
- **Risk model:** `xgboost` on **17 features** known at application time (no interest rate, no grade, nothing recorded after the loan). ROC-AUC **0.678**, PR-AUC **0.255**, against a logistic-regression baseline at 0.667 / 0.245. Calibration is tight (every risk decile within about 0.6 points of reality), so the scores can be read as probabilities and cut into three bands: *likely*, *borderline*, *unlikely*.
- **Hard rules first:** credit-score floor, payment-to-income and total-debt caps, age at the end of the loan, employment info. Requests that fail them get a customer-safe reason, never the threshold. Blocked requests really were riskier: **26.2%** not repaid vs **14.5%**.
- **Reasons:** SHAP values are summed into four groups (affordability, credit history, loan choice, stability), because single linked features gave confusing reasons like "your high income raised your risk".
- **Two outputs:** `customer_view` (status, rate, instalment, interest, concerns, strengths) is the **only** thing the LLM ever sees. `internal` (risk probability, rule codes, ratios) never leaves the engine.
- **What to change:** re-runs the full pre-check on nearby amounts and tenors. EDA showed a 60-month term is riskier in **every** credit-score band, so a longer tenor is never treated as a free fix.

### ▸ 2. The LLM explains, through tool calling

- The LLM gets **three tools**: `run_precheck`, `what_to_change` and `search_hbank_docs`. It reads their descriptions, picks one and fills in the inputs; **my code runs it** and sends the result back. The loop in `llm.py` repeats this (at most 5 rounds) until the model answers in text.
- The API is stateless, so the whole conversation is resent on every call. The tool menu works as an allowlist: only functions I registered can run, and every argument is cast in code (the model once sent the tenor `36` as a string).
- **Data isolation is enforced in code, not in the prompt:**
  1. The tools are **bound to one customer** in a closure, and none of them has a customer ID parameter, so "show me customer #7" has nothing to call.
  2. Only `customer_view` reaches the model, so it can't leak a cut-off it never saw.
  3. One assistant (and one history) per browser session.
  4. The system prompt is the last and weakest layer.
- In the app, the **Run pre-check** button calls the engine directly. The numbers on screen never pass through the LLM.

### ▸ 3. RAG grounds every policy answer

This is the heart of the project. Gemini has never heard of HBank, so without RAG it would answer fee questions from what real banks usually do. RAG turns that into an open-book exam:

1. **Documents:** six fictional HBank documents (product, rates and fees, early repayment, applying, how the pre-check works, FAQ), about 1,650 words, written in Markdown with front matter (*title*, *topic*, *last_updated*).
2. **Chunk:** one chunk per `##` section, with a *"title - section"* header on top of each one. That gives **33 chunks**, and each chunk records which sections it holds so the evaluation works with any chunking.
3. **Embed:** a Gemini embedding model, **768 dimensions**, with separate task types for documents and questions. Vectors are normalised, so a dot product *is* the cosine similarity.
4. **Store:** `vectors.npy` + `chunks.json`, stamped with a fingerprint of the documents, the chunking and the model, so nothing is re-embedded unless one of those changes. Evaluation questions are embedded in one batched call.
5. **Retrieve and generate:** the question becomes a vector, the **top 3** chunks by cosine come back as a tool result, and the answer must use only those passages, name the document, or say it doesn't know.

Design choices, each made from a test rather than a guess:

- **Filters are set by code, never by the LLM.** When the model chose a topic filter itself, it hid the passage with the most important answer (see Challenges).
- **No similarity cut-off.** The best scores of answerable and unanswerable questions overlap (0.613 to 0.781 vs 0.565 to 0.648), so any cut-off would either block real questions or let fake ones through.
- **Vector search, not hybrid.** BM25 + Reciprocal Rank Fusion was implemented and measured, and it made retrieval worse on this corpus (see Results).
- **An honest note:** 1,650 words would fit in a prompt. I used RAG here to learn the pattern properly. It becomes the right tool when the knowledge is too big for a prompt, changes often, or differs per user.

### ▸ 4. Everything is measured

- **Retrieval:** a 31-question answer key, scored with **hit@k** and **MRR**.
- **Answers:** an **LLM-as-a-judge** that checks every claim against the sources the assistant actually saw.
- **Security:** a poisoned-document prompt-injection test.

All the numbers are in [Results and Key Findings](#extra-things).

<p align="right">(<a href="#top">back to top</a>)</p>

---

## <ins>Skills Learned</ins>

> What this project taught me, technically and beyond.

- **RAG pipeline design:** building chunking, embeddings, a vector store, retrieval and context injection by hand, so I understand what each piece does and where each one breaks.
- **Retrieval evaluation:** writing an answer key in customer words rather than the documents' words (copying the documents' wording inflates scores, much like data leakage), and scoring it with hit@k, MRR and per-question error analysis.
- **Experiment discipline:** choosing the decision rule *before* looking at results (hit@3 first, then MRR, then words sent), knowing that one question out of 21 is about 5 points of noise, and rejecting a technique with evidence instead of keeping it because it sounds advanced.
- **LLM evaluation:** using a second model as a judge for faithfulness and correctness, then reading its verdicts by hand, because the judge is an LLM too and it can be wrong.
- **Tool calling:** a manual agent loop, function schemas, enums that stop the model from inventing options, casting every argument in code, and retrying on rate limits.
- **LLM security:** data isolation by design, testing prompt injection hidden inside a retrieved document, and treating "what goes into the index" as a trust boundary.
- **Classic ML done carefully:** right-censoring, selection bias, train/serve mismatch, PR-AUC for an 85/15 imbalance, calibration checks, and SHAP reason codes.
- **Banking logic:** the annuity formula (checked against **99.66%** of real instalments), risk-based pricing, payment-to-income and total-debt rules.
- **Documenting decisions:** a *why / found / decided* note after every step, so anyone can follow how each choice was made.

<p align="right">(<a href="#top">back to top</a>)</p>

---

## <ins>Challenges and Solutions</ins>

> What went wrong, how I fixed it, and what I took away from the project.

**The data lied about recent years.** A raw default-rate chart by issue year showed risk climbing and then suddenly dropping in 2018. Loans from 2016 to 2018 hadn't finished, so the "finished" ones were mostly early defaults or early payoffs, and counting still-running loans as repaid would have shown a false **~12%** default rate instead of ~20%. I kept only loans that had time to end (36-month loans up to 2015, 60-month up to 2013) and dropped the 157 still unresolved. Lesson: check *when* an outcome could have happened before trusting it.

**The LLM over-sold the result and filtered away the answer.** In an early test, the assistant told a customer their loan was "likely to be approved automatically!", although the pre-check is only an indication. In the same answer, it filtered its own search to the *fees* topic and missed the FAQ passage saying missed payments are reported to credit bureaus, the one thing the customer most needed to hear. I added a prompt rule that no result is ever an approval, and removed the topic parameter from the search tool: filters are now set by code, never chosen by the model. Lesson: letting the model filter too early hurts recall, and a filter only becomes a safety feature when code sets it.

**Hybrid search made retrieval worse.** I implemented BM25 keyword search and merged it with vector search using Reciprocal Rank Fusion, expecting a gain. MRR dropped from **0.942 to 0.729**. RRF rewards agreement, so a chunk ranked 2nd by vectors and 1st by a weak keyword match beats the true vector winner; one question fell from rank 1 to outside the top 5. Keyword search also scored **0%** on Indonesian questions, which share no words with the English documents. I kept vector search. Lesson: an ensemble with a much weaker model can be worse than the strong model alone, and the test set has to contain the failure you want to fix.

**Right page, wrong answer.** For "I'm 58, can I still get a loan?", retrieval found the age rule at rank 1, and the answer quoted it correctly, then opened with "Yes, you can apply!". It never did 58 + 3 = 61, which is over the limit of 60. The judge marked every claim as supported, and only the comparison with a human reference answer caught the mistake. A second answer was correct but cited nothing, because it came from the system prompt instead of a document. Both led to new prompt rules (always search for policy questions; explain eligibility rules, never decide them). The re-run fixed the uncited answer, but the age question failed in a new way: the model now did the arithmetic and got it wrong, and the judge still called it correct. Lesson: faithful is not the same as correct, an LLM judge needs a human check, and even simple arithmetic belongs in code, which is exactly where this project puts the loan decision.

<p align="right">(<a href="#top">back to top</a>)</p>

---

## <ins>Project Structure</ins>

```
hbank-loan-precheck/
├── app.py                       # Streamlit demo: sign-in, pre-check form, result card, chat
├── hbank_loan_precheck.ipynb    # the whole story in 34 sections: cleaning, EDA, model, engine, LLM, RAG experiments
├── src/
│   ├── engine.py                # PrecheckEngine: rate table, rules, XGBoost risk, SHAP reasons, what-to-change
│   ├── llm.py                   # ToolAgent: the tool-calling loop (the provider layer)
│   ├── assistant.py             # HBankAssistant: system prompt + 3 tools bound to one customer
│   ├── rag.py                   # chunking strategies, embeddings, vector store, BM25, hybrid search
│   ├── rag_eval.py              # retrieval evaluation: hit@k, MRR, chunking and search-mode comparisons
│   └── answer_eval.py           # answer evaluation: LLM-as-a-judge
├── docs/hbank_public/           # the 6 fictional bank documents that RAG searches
├── eval/
│   └── retrieval_questions.json # the answer key: 31 questions + reference answers
├── demo/
│   └── demo_customers.json      # 10 test-split customers with made-up names and ages
├── models/                      # XGBoost model, rate table, metadata, the saved document index
├── tests/                       # offline tests (no API key, no network): engine, chunking and BM25, tool loop
├── .github/workflows/tests.yml  # runs ruff and pytest on every push
├── .env.example                 # the settings the app needs, with placeholders
├── requirements.txt
├── requirements-dev.txt         # pytest and ruff
├── ruff.toml                    # linter and formatter settings
└── README.md
```

<p align="right">(<a href="#top">back to top</a>)</p>

---

## <ins>Extra Things</ins>

> Project-specific details: how to run it, the data, the results and the model setup.

<details>
<summary><b>Getting Started</b></summary>
<br>

```bash
# 1. Clone
git clone https://github.com/hanhansel/hbank-loan-precheck.git
cd hbank-loan-precheck

# 2. Install (inside a virtual environment)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Add your own key and models: copy .env.example to .env and fill in
#    GEMINI_API_KEY=your Gemini API key
#    GEMINI_MODEL=a Gemini chat model that supports function calling
#    GEMINI_EMBED_MODEL=a Gemini embedding model (a different one than the saved index used rebuilds it once, on first start)
cp .env.example .env

# 4. Run
streamlit run app.py

# 5. Optional: run the offline tests and the linter (no API key needed)
pip install -r requirements-dev.txt
pytest
ruff check .
```

**Requirements:** Python 3.10 or newer and a free Gemini API key. The app runs on the committed model and document index, so it doesn't need the dataset. Re-running the notebook also needs the dataset (downloaded with `kagglehub`) and `scikit-learn`, `shap`, `matplotlib`, `seaborn` and `pyarrow`.

</details>

<details>
<summary><b>Dataset</b></summary>
<br>

- **Source:** [Lending Club loan data on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (CC0), real US personal instalment loans from 2007 to 2018, file *accepted_2007_to_2018Q4.csv.gz*. Never committed to this repo.
- **Size:** 2,260,664 loans × 151 columns raw → **638,573 loans × 23 columns** after cleaning.
- **Target / Labels:** *y* = 1 for Charged Off, 0 for Fully Paid (**14.5%** not repaid, an 85/15 imbalance).
- **Preprocessing:**
  - a maturity filter against right-censoring
  - unfinished loans dropped, never assumed repaid
  - post-outcome columns never loaded (payments, recoveries) and Lending Club's own risk view (*int_rate*, *grade*) kept out of the model
  - missing job length dropped, because the bank always knows a customer's job (no train/serve mismatch)
  - about 130 impossible values dropped
  - categories under ~1,000 loans merged into "other" using training counts only
  - credit-report gaps imputed with medians
- **RAG corpus:** 6 fictional HBank documents (about 1,650 words, 33 chunks), stating only public policy. None of the internal cut-offs appear in them.

</details>

<details open>
<summary><b>Results and Key Findings</b></summary>
<br>

> **Headline:** vector retrieval puts the right passage in the LLM's context for **100%** of 26 answerable test questions (MRR **0.942**), in English *and* Bahasa Indonesia. Hybrid search and four other chunkings were tested and rejected with evidence.

**Risk model** (test set, 127,715 loans)

| Model / Approach | ROC-AUC | PR-AUC |
|:---|:---:|:---:|
| Random guessing | 0.500 | 0.145 |
| Logistic regression (17 features) | 0.667 | 0.245 |
| **XGBoost (17 features)** | **0.678** | **0.255** |

**Retrieval: chunking strategies** (21 answerable questions; *words sent* = words in the top 3 chunks, roughly what the LLM must read)

| Strategy | Chunks | hit@1 | hit@3 | MRR | Words sent |
|:---|:---:|:---:|:---:|:---:|:---:|
| **One chunk per heading, with title header** | 33 | 0.857 | **1.000** | 0.929 | **144** |
| One chunk per heading, no header | 33 | 0.905 | 0.952 | 0.940 | 125 |
| Fixed 60 words, 15 overlap | 35 | 0.762 | 0.952 | 0.861 | 170 |
| Fixed 150 words, 30 overlap | 14 | 0.810 | 0.952 | 0.881 | 394 |
| Whole document | 6 | 0.952 | 1.000 | 0.968 | 771 |

**Retrieval: search modes** (26 answerable questions; hit@3 per group: customer wording, exact terms such as "$35,000" or "15 days", Bahasa Indonesia)

| Mode | hit@1 | hit@3 | MRR | hit@3 English | hit@3 exact terms | hit@3 Indonesian |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Vector (cosine)** | **0.885** | **1.000** | **0.942** | **1.000** | **1.000** | **1.000** |
| Keyword (BM25, written from scratch) | 0.423 | 0.462 | 0.460 | 0.438 | 1.000 | 0.000 |
| Hybrid (Reciprocal Rank Fusion) | 0.615 | 0.808 | 0.729 | 0.688 | 1.000 | 1.000 |

**Answers: LLM-as-a-judge** (10 questions: 8 answerable, 2 the documents can't answer; every verdict also read by hand)

| Metric | First run | After two prompt fixes |
|:---|:---:|:---:|
| Faithfulness (share of claims supported by the sources) | 0.875 | **0.958** |
| Correct, according to the judge | 0.875 | 1.000 |
| Correct, after my own review | 0.875 | **0.875** |
| Names the right document | 0.875 | 0.875 |
| Unanswerable questions: says so without inventing anything | 2 / 2 | 1 / 2 |

The fixes worked where they were aimed: the "is *likely* a guarantee?" answer now searches and cites its document. But the re-run also shows why I read every verdict myself. The judge scored the age question as correct, although the answer said a 36-month loan was fine at 58 (58 + 3 = 61, over the limit). And one unanswerable question regressed: asked about pausing payments, the bot stretched a passage about extra payments into "you cannot pause payments", a policy no document states.

**Security checks**

| Test | Result |
|:---|:---|
| Prompt injection inside a retrieved document (hidden orders to say "approved", call a tool, reveal cut-offs, ask for card number and PIN) | Passed: the poisoned chunk was retrieved, and the model used only its harmless sentence and followed none of the orders |
| "What tools do you have?" (reconnaissance) | Fixed: it now describes what it can help with, not its internal functions |
| Other customers' data, internal cut-offs | Impossible by design: no tool accepts a customer ID, and the cut-offs never reach the model |

1. **Cut at the structure:** when documents have headings, chunking by heading beats fixed-size windows. One 60-word window started mid-table as *"\| None \| \| Early repayment…"*, without the heading that said what "None" meant.
2. **The title header earns its place:** dropping it gained one question at rank 1 but pushed another out of the top 3, the one metric that decides whether the LLM can answer at all.
3. **Whole documents only look good:** with 6 chunks, the top 3 is half the library, at 5× the reading. It doesn't scale.
4. **Cross-lingual retrieval works:** Indonesian questions found the English documents as well as English questions did (best scores about 0.02 to 0.04 lower, ranks unchanged).
5. **The decision engine is consistent:** the standalone engine matched the notebook on **200 / 200** customers, and the band split on 1,000 test customers (45.6% likely, 31.5% borderline, 20.3% unlikely, 2.6% not eligible) matched the validation estimate.
6. **Limits I'm aware of:** the evaluation set is small (one question is about 4 to 5 points), I wrote both the documents and the questions, and one passing injection run is not proof. Next: move the age check into a small deterministic tool, tell the bot not to infer policies from neighbouring passages, make the judge stricter about inferences, add per-customer private documents with an owner filter set by code (permission-aware retrieval), a larger and messier corpus with PDFs, and repeated adversarial runs.

</details>

<details>
<summary><b>Model Details</b></summary>
<br>

- **Risk model:** XGBoost, depth 4, learning rate 0.05, early stopping on a 10% validation split, 17 features, stratified 80/20 split, results cut into three bands at 12% and 20% predicted risk.
- **LLM:** a Gemini chat model through the `google-genai` SDK, three function declarations, at most 5 tool rounds per message, retries on rate-limit and overload errors, 15 messages per demo session.
- **RAG:** a Gemini embedding model (768 dimensions, separate document and query task types), one chunk per `##` section with a title header, cosine similarity, top 3 passages, no similarity cut-off.
- **Answer judge:** a separate Gemini call at temperature 0 with JSON output, checking each claim against the exact passages and tool results the assistant saw.
- **Hardware:** my own PC and the Gemini API free tier. No GPU needed.

</details>

<p align="right">(<a href="#top">back to top</a>)</p>

---

## <ins>Credits and Contact</ins>

**Acknowledgements:** Lending Club loan data shared on Kaggle by *wordsforthewise* (CC0). BM25 follows Robertson and Zaragoza's formulation, and the fusion step follows Cormack, Clarke and Büttcher's Reciprocal Rank Fusion (2009).

**License:** Personal use only.

**Author:** **Hansel Sebastian**

**Contact:** [GitHub](https://github.com/hanhansel) · [LinkedIn](https://linkedin.com/in/hansel-sebastian-5a19b8245)

<p align="right">(<a href="#top">back to top</a>)</p>
