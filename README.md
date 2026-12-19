# FinInsight

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent_Workflow-6C63FF)
![Azure OpenAI](https://img.shields.io/badge/Azure_OpenAI-GPT--5--Mini-0078D4?logo=microsoftazure)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit)
![LangSmith](https://img.shields.io/badge/LangSmith-Observability-green)

**A RAG-based financial question-answering system for Indian IT-services companies. It pairs a fact-checking verifier agent with a 52-question benchmark and complete tracking of cost and latency.**

Pose plain-English questions about the annual reports, investor decks, and earnings-call transcripts of TCS, Infosys, and Wipro (FY24–FY26). Answers come only from the source filings, get cross-checked by a separate verifier, and are delivered with a confidence level, citations, response time, and the cost of that single query.

> **Scope note:** This is a demonstration covering **3 companies across 3 fiscal years**. The emphasis is on getting answers right despite financial subtleties: standalone vs consolidated, reported vs constant-currency, full-year vs quarterly, and attributable vs total profit.

---

# Results at a Glance

On a hand-curated evaluation set verified against the original filings, accuracy rose from a **77% starting point to 89%** after fixing root causes in retrieval and query routing.

| Category | Score |
| :--- | :--- |
| `single_year_fact` | **9/9 (100%)** |
| `constant_currency` | **3/3 (100%)** |
| `guidance` | **2/2 (100%)** |
| `narrative` | **3/3 (100%)** |
| `unanswerable` | **5/5 (100%)** |
| `single_fact` | **9/10 (90%)** |
| `quarterly` | **8/9 (89%)** |
| `table_sourced` | **5/6 (83%)** |
| `comparison` | **3/5 (60%)** |

- **Hallucination rate:** **0/5** on questions with no answer in the filings. Instead of inventing numbers, the system responds with a clear refusal (*"not available in the retrieved context"*).
- **By company:** **TCS:** 16/16 · **Infosys:** 14/15 · **Wipro:** 13/15

---

# Demo

### Question About One Company

<p align="center">
  <img src="docs/single-company.png" width="900">
</p>

### Asking for Clarification Before Searching

<p align="center">
  <img src="docs/clarification.png" width="900">
</p>

### Comparing Companies

<p align="center">
  <img src="docs/comparison.png" width="900">
</p>

### LangSmith Trace

<p align="center">
  <img src="docs/dashboard.png" width="900">
</p>

### A Single Run's Trace

<p align="center">
  <img src="docs/individual.png" width="900">
</p>

Every response displays its confidence, grounding status, response time, query cost, and sources. When a question is vague (*"What was the revenue?"*), the system asks a follow-up (*"Which company - TCS, Infosys, or Wipro?"*) rather than guessing.

---

# Architecture

The system is a LangGraph agent pipeline that includes a verification loop.

### Indexing Pipeline (Offline)

<p align="center">
  <img src="docs/offline.png" width="900">
</p>

### Query Pipeline (Runtime)

<p align="center">
  <img src="docs/query.png" width="900">
</p>

### Technology Stack

<p align="center">
  <img src="docs/stack.png" width="500">
</p>

1. **Query decomposition:** A rule-driven decomposer identifies the company, metric, fiscal period, and reporting basis (standalone vs consolidated, reported vs constant-currency), then generates expanded retrieval sub-queries. A per-company memory preserves context so follow-up questions work across turns.

2. **Retrieval:** Dense search (ChromaDB with bge-small) is combined with sparse BM25 search, and results are reordered by a cross-encoder reranker (`ms-marco-MiniLM`) whose top-k widens automatically for comparison questions. A progressive filter-relaxation cascade ensures a graceful fallback whenever a strict metadata filter matches nothing.

3. **Answer generation:** The LLM responds using only the retrieved context and follows explicit disambiguation rules covering period, basis, and line item.

4. **Verification:** A second, independent LLM reviews the draft on two counts: existence (is the value actually in the context?) and relevance (does it fit the company, period, and metric requested?). If an answer is not grounded, a limited retry runs with broader retrieval.

5. **Clarification layer:** If the company or fiscal year is unclear, the user is asked before any retrieval takes place.

---

## How Accuracy Went from 77% to 89%

Every change below addressed one class of failures and was validated using the eval harness:

* **Statement-type routing:** Standalone questions were being steered to consolidated chunks. Detecting the qualifier and sending these queries to standalone-tagged chunks resolved that group.
* **Query-classification bug:** Questions such as *"...Services business"* were wrongly sent to generic company-overview retrieval, because the keyword *"business"* triggered classification too aggressively. Correcting this lifted the `narrative` category from **67% to 100%**.
* **Constant-currency routing:** CC numbers appear in earnings-call transcripts, not in annual reports. Adding CC-specific retrieval vocabulary raised `constant_currency` from **33% to 100%**.
* **Superlative comparison routing:** A question like *"Which company had the highest revenue"* now evaluates every company, rather than asking *"Which company?"* and narrowing down to just one.
* **Progressive filter relaxation:** The old two-step filter fallback was replaced by a cascade that loosens filters one group at a time and finally drops to unfiltered search, so an overly strict filter can no longer yield zero results.
* **Table-chunk enrichment:** Chunks made up of dense number grids were almost impossible to retrieve. Adding a descriptive text prefix to each made them findable.

---

## Observability

* **LangSmith tracing:** Each run is traced from start to finish (retrieval → generation → verification), recording token counts, cost, and latency percentiles for every call. It is turned on with one `wrap_openai` call on the client.
* **Built-in instrumentation:** Every answer shows its token usage, estimated cost, and elapsed time, making the per-query economics clear.

---

## Evaluation Methodology

The eval set (`src/eval/eval_questions.json`) holds **52 questions spanning 9 categories**. Each includes an expected answer verified against the source, the expected source document, and a note giving the exact figure plus any near-miss values that must be told apart from it.

Answerable questions are graded on two things: whether the value matches and whether the right source was retrieved. Unanswerable questions are graded on whether the system properly declines. Each run's results are saved to `eval/results/`, so changes can be compared over time.

### Run it

```bash
python -m src.eval.runner src/eval/eval_questions.json
```

---

## Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set credentials in .env
# AZURE_OPENAI_API_KEY
# AZURE_OPENAI_ENDPOINT
# AZURE_OPENAI_API_VERSION
# AZURE_OPENAI_DEPLOYMENT

# 3. Build or rebuild the vector store
python -m src.app.main --reset

# 4a. Terminal Chat
python -m src.app.chat

# 4b. Streamlit UI
streamlit run streamlit_app.py

# 4c. FastAPI
uvicorn src.api.main:app --port 8000
```

---

## Tech Stack

- **Orchestration:** LangGraph
- **Retrieval:** ChromaDB + BM25 + Cross-Encoder Reranker
- **Embeddings:** `BAAI/bge-small-en-v1.5`
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L6-v2`
- **LLM:** Azure OpenAI (`gpt-5-mini`)
- **Serving:** FastAPI · Streamlit
- **Observability:** LangSmith
- **Ingestion:** pdfplumber · PyMuPDF · Camelot

---

## Limitations & Future Work

1. **Picking the wrong line item:** Most remaining errors occur when retrieval finds the right document but the model chooses a neighboring figure, such as large-deal TCV instead of total TCV, attributable instead of total profit, or a segment number instead of the consolidated total. The verifier dependably flags a wrong company, period, or metric category, but it misses subtle line-item variations.

2. **Unit mismatch across companies:** Wipro reports in ₹ million while TCS and Infosys use ₹ crore. For now, the system refuses to rank across mismatched units instead of converting them.

3. **Confidence calibration:** The verifier outputs confidence scores, and tuning them against the evaluation set is a planned next step.