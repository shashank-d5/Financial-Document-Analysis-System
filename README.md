# Financial Document Analysis System

**Financial Intelligence | AI-Powered Document Analysis** is a modular, end-to-end financial NLP and Retrieval-Augmented Generation (RAG) platform built with **LangChain**, **FAISS**, **Sentence Transformers**, **FinBERT (`ProsusAI/finbert`)**, **PyMuPDF**, **Pydantic**, and **Streamlit**.

Upload annual reports, quarterly filings, memos, or financial statements (PDF, DOCX, TXT) to perform semantic search, grounded question answering with page-level citations, passage-level financial sentiment analysis, and schema-validated structured financial extraction.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Key Features](#key-features)
3. [Technology Stack](#technology-stack)
4. [System Architecture](#system-architecture)
5. [Core Workflows](#core-workflows)
6. [Project Directory Structure](#project-directory-structure)
7. [Installation](#installation)
8. [Environment Configuration (LLM Setup)](#environment-configuration-llm-setup)
9. [Running the Application](#running-the-application)
10. [Running Tests & Evaluation](#running-tests--evaluation)
11. [Example Financial Questions](#example-financial-questions)
12. [Screenshots](#screenshots)
13. [Limitations](#limitations)
14. [Future Improvements](#future-improvements)

---

## Problem Statement

Financial reports (10-K/10-Q filings, earnings summaries, investor memos) contain dense, unstructured prose mixed with financial tables and forward-looking guidance. Manually searching across documents to verify revenue drivers, risk factors, cash flow trends, and overall management tone is slow and error-prone.

This system accelerates financial document review by combining:
- **Exact-source semantic retrieval** (Sentence-Transformers + FAISS),
- **Grounded, citation-backed RAG** (LangChain + configurable LLM),
- **Domain-specific financial sentiment analysis** (FinBERT), and
- **Validated structured metric extraction** (Pydantic schemas with strict `null` handling).

---

## Key Features

- **Robust Document Ingestion**: Supports **PDF** (PyMuPDF), **DOCX** (python-docx, including tables), and **TXT** (multi-encoding + form-feed page splitting). Detects empty, corrupted, unsupported, and **scanned/image-based PDFs** (flags `OCR Required` instead of silently failing).
- **Duplicate Detection & Clean Index Rebuilds**: Uses SHA-256 hashing to prevent duplicate uploads. Deleting a document removes its file and rebuilds the FAISS index cleanly so deleted content can never appear in retrieval results.
- **Metadata-Rich Chunking**: LangChain `RecursiveCharacterTextSplitter` (default `1000` chars, `200` overlap, configurable from the UI) preserving `document_name`, `page_number`, `chunk_id`, `doc_id`, and `source_file`.
- **Safe FAISS Vector Indexing**: Cosine similarity search (`IndexFlatIP` on L2-normalized `all-MiniLM-L6-v2` vectors). Persists vectors as FAISS binary (`index.faiss`) and metadata strictly as JSON (`metadata.json`) — avoiding unsafe pickle deserialization.
- **Grounded RAG Pipeline**: LangChain LCEL orchestration with a strict analyst system prompt requiring inline `[Document Name, Page X]` citations, distinguishing facts from interpretations, and explicitly refusing to fabricate figures.
- **Graceful Fallback Without API Keys**: When no LLM API key is configured, document ingestion, FAISS indexing, semantic retrieval (with cited excerpts), and FinBERT sentiment analysis remain **100% functional**.
- **FinBERT Sentiment Analysis**: Batched CPU inference using `ProsusAI/finbert` across segmented financial passages (not one truncated whole-document prediction). Aggregates proportions, net sentiment score, average confidence, document comparisons, and top positive/negative highlights.
- **Structured Financial Extraction**: Extracts company metadata, core financial metrics (Revenue, Net Income, Operating Income, Total Assets, Total Liabilities, Cash Flow, EPS, Profit Margin), key developments, risks, and management outlook into strict **Pydantic** schemas. Missing values are returned as `null` (never invented or coerced to `0`). Exportable as **JSON** or **CSV**.
- **Modern Streamlit Dashboard**: Multi-view interface with KPI cards, interactive Plotly charts, document filtering, chat history, expandable source excerpts, and model caching via `@st.cache_resource`.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python 3.11+ (tested on Python 3.13) |
| Orchestration | LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-groq`, `langchain-openai`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | FAISS CPU (`IndexFlatIP` cosine similarity + JSON sidecar) |
| Sentiment NLP | Hugging Face Transformers + PyTorch (`ProsusAI/finbert`) |
| Validation & Config | Pydantic v2, `python-dotenv` |
| Document Parsing | PyMuPDF (`fitz`), `python-docx`, Pandas |
| Frontend & Charts | Streamlit, Plotly |
| Testing | pytest, ReportLab (synthetic PDF test generation) |

---

## System Architecture

```mermaid
flowchart TD
    U[User / Financial Analyst] --> UI[Streamlit Dashboard]

    subgraph Ingestion["Document Ingestion & Indexing"]
        UI --> DL["DocumentLoader<br/>(PyMuPDF / python-docx / TXT)"]
        DL --> VAL["Validation, Cleaning,<br/>SHA-256 Dedupe & OCR Check"]
        VAL --> TP["TextProcessor<br/>(RecursiveCharacterTextSplitter)"]
        TP --> EMB["SentenceTransformer<br/>(all-MiniLM-L6-v2)"]
        EMB --> VS["FAISS Vector Store<br/>(IndexFlatIP + metadata.json)"]
    end

    subgraph RAG["RAG Question Answering"]
        UI --> QP["Query Preprocessing"]
        QP --> VS
        VS --> CTX["Top-K Cited Context"]
        CTX --> LLM{"LLM Configured?<br/>(Groq / OpenAI-Compatible)"}
        LLM -- Yes --> GEN["LangChain LCEL Chain<br/>(Grounded Answer + Citations)"]
        LLM -- No --> FB["Semantic Retrieval Fallback<br/>(Cited Excerpts + Notice)"]
        GEN --> UI
        FB --> UI
    end

    subgraph Sentiment["FinBERT Sentiment Analysis"]
        VAL --> SEG["Passage Segmentation"]
        SEG --> FIN["ProsusAI/finbert<br/>(Batched CPU Inference)"]
        FIN --> AGG["Aggregated Distribution<br/>& Highlights"]
        AGG --> UI
    end

    subgraph Extract["Structured Extraction"]
        VS --> EXQ["Targeted Financial Retrieval"]
        EXQ --> EXL["LLM JSON Generation"]
        EXL --> PYD["Pydantic Validation<br/>(null for missing, source pages)"]
        PYD --> UI
    end
```

---

## Core Workflows

### Document Ingestion Workflow
1. User uploads one or more PDF, DOCX, or TXT files.
2. Files are validated (extension, size limit, non-emptiness) and hashed with SHA-256 to skip duplicates.
3. Text is extracted page-by-page (PyMuPDF for PDF, explicit breaks & tables for DOCX, form-feed pages for TXT).
4. Scanned PDFs with embedded images and minimal extracted text are flagged as `ocr_required`.
5. Extracted text is cleaned, split into overlapping chunks with full source metadata, embedded on CPU, and added to FAISS.

### RAG Question-Answering Workflow
1. User submits a natural-language question (optionally filtered to specific documents and configurable `top_k`).
2. The query is normalized and embedded with `all-MiniLM-L6-v2`.
3. FAISS retrieves the most similar chunks with cosine similarity scores.
4. If no LLM API key is configured, the pipeline transparently returns the top cited passages in **Semantic Retrieval Fallback Mode**.
5. If top similarity falls below `MIN_SIMILARITY_SCORE`, the system avoids hallucination and reports insufficient context.
6. Otherwise, LangChain passes numbered, source-attributed excerpts and the strict grounding system prompt to the configured LLM and returns a cited answer alongside expandable source passages.

### FinBERT Integration
- Long documents are segmented into coherent financial passages/sentences (rather than truncating an entire document to 512 tokens).
- Passages are classified in CPU batches with `truncation=True` and `max_length=512`.
- Outputs are aggregated into positive/negative/neutral counts, proportions, average confidence, normalized net sentiment score `[-1, +1]`, and top strongly positive/negative passages.

### Structured Financial Extraction
- High-signal chunks covering headers, income statements, balance sheets, cash flows, risks, and outlook are gathered from FAISS.
- The LLM outputs schema-constrained JSON validated by `FinancialExtractionResult` (Pydantic).
- Explicit `0` values are distinguished from unavailable (`null`) metrics.
- Results can be downloaded directly as **JSON** or flattened **CSV**.

---

## Project Directory Structure

```text
financial-document-analysis-system/
├── app.py                          # Streamlit entry point & session/cache orchestration
├── requirements.txt                # Dependency constraints
├── pytest.ini                      # Pytest configuration
├── .env.example                    # Environment variable template (no secrets)
├── .gitignore                      # Excludes secrets, venvs, caches, indexes, uploads
│
├── config/
│   └── settings.py                 # Typed environment settings loader
├── core/
│   ├── document_loader.py          # PDF, DOCX, TXT extraction + cleaning + OCR detection
│   ├── text_processor.py           # LangChain chunking + FinBERT passage segmentation
│   ├── embeddings.py               # all-MiniLM-L6-v2 embedding wrapper
│   ├── vector_store.py             # Safe FAISS IndexFlatIP store with JSON persistence
│   ├── llm_provider.py             # Modular LLM abstraction (Groq / OpenAI-compatible)
│   ├── rag_pipeline.py             # End-to-end LangChain RAG + semantic fallback
│   ├── sentiment_analyzer.py       # ProsusAI/finbert batched inference & aggregation
│   └── financial_extractor.py      # Pydantic structured extraction module
├── prompts/
│   ├── rag_prompt.py               # Grounded financial QA prompt template
│   └── extraction_prompt.py        # Schema-constrained JSON extraction prompt
├── models/
│   └── financial_schemas.py        # Pydantic models for all domain objects
├── ui/
│   ├── styles.py                   # Dark/light-compatible CSS theme
│   ├── components.py               # Reusable KPI cards, badges, citation expanders
│   ├── dashboard.py                # Executive overview dashboard
│   ├── document_manager.py         # Upload, library, remove & rebuild controls
│   ├── chat_interface.py           # Conversational RAG Q&A view
│   ├── sentiment_view.py           # FinBERT charts, highlights & custom tester
│   └── insights_view.py            # Structured extraction view & JSON/CSV export
├── utils/
│   ├── file_utils.py               # Hashing, safe filenames, registry persistence
│   ├── helpers.py                  # Formatting, JSON extraction, CSV flattening
│   └── logger.py                   # Structured logging
├── scripts/
│   └── evaluate_rag.py             # Automated retrieval & source-attribution evaluation
├── sample_data/
│   ├── acme_corp_fy2025_report.txt # Redistributable synthetic sample report (5 pages)
│   └── README.md                   # Guide for using public SEC EDGAR filings
└── tests/
    ├── conftest.py
    ├── test_document_loader.py
    ├── test_chunking.py
    ├── test_vector_store.py
    ├── test_rag.py
    ├── test_sentiment.py
    └── test_extraction.py
```

---

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/shashank-d5/Financial-Document-Analysis-System.git
   cd Financial-Document-Analysis-System
   ```

2. **Create and activate a virtual environment**
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

> **Note:** On the first run of embeddings or FinBERT, `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) and `ProsusAI/finbert` (~440 MB) will be downloaded once and cached locally by Hugging Face.

---

## Environment Configuration (LLM Setup)

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

### Option A: Groq (Recommended)
1. Create a free API key at https://console.groq.com/keys
2. Update `.env`:
   ```env
   LLM_PROVIDER=groq
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=llama-3.3-70b-versatile
   ```

### Option B: OpenAI-Compatible Endpoint (OpenAI, Together, Ollama, vLLM)
```env
LLM_PROVIDER=openai_compatible
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=
OPENAI_MODEL=gpt-4o-mini
```

### Option C: No API Key (Offline / Semantic Fallback Mode)
Leave `GROQ_API_KEY` and `OPENAI_API_KEY` blank. Document ingestion, FAISS indexing, semantic retrieval with source citations, and FinBERT sentiment analysis all work without any API key.

> **Security:** Never commit `.env` or real API keys. `.env` is excluded by `.gitignore`.

---

## Running the Application

```bash
streamlit run app.py
```

Open the displayed local URL (typically `http://localhost:8501`).
For a quick demo, go to **Document Management** and click **Load Sample Report (Acme FY2025)**.

---

## Running Tests & Evaluation

### Unit & Integration Tests
```bash
# Run full test suite (includes real ProsusAI/finbert CPU inference)
pytest

# Run fast unit tests only (skip loading Hugging Face weights)
pytest -m "not slow"
```

### Automated RAG Retrieval Evaluation
```bash
python scripts/evaluate_rag.py
```
Evaluates Hit@K, MRR, full expected-term recall, and source-citation metadata coverage against the synthetic report (`sample_data/acme_corp_fy2025_report.txt`). This script explicitly separates automated retrieval checks from human evaluation of generated LLM prose.

Verified local automated results (`top_k=4`, `sentence-transformers/all-MiniLM-L6-v2` + FAISS `IndexFlatIP`, 7 benchmark questions):

| Metric | Value | Notes |
|---|---|---|
| Page Hit@4 | **6/7 (85.7%)** | Expected source page appeared in top-4 retrieved chunks |
| Mean Reciprocal Rank (MRR) | **0.8571** | Rank-1 hits on 6/7 queries |
| Full Term Recall@4 | **6/7 (85.7%)** | All expected figures/keywords present in retrieved context |
| LLM Answer Faithfulness | *Not evaluated* | Requires human review with a configured LLM API key |

---

## Example Financial Questions

- *What was the company's total revenue during the reporting period?*
- *What were the main factors affecting profitability?*
- *What risks did management identify?*
- *Summarize the company's cash flow position.*
- *What is the overall sentiment of the financial report?*
- *What is management's FY2026 revenue and margin guidance?*

---

## Screenshots

Screenshots can be captured locally after launching `streamlit run app.py` and placed in `assets/`:
- Dashboard Overview (`assets/dashboard.png`)
- Ask Financial AI with Source Citations (`assets/rag_chat.png`)
- FinBERT Sentiment Distribution (`assets/sentiment.png`)
- Structured Financial Insights (`assets/insights.png`)

---

## Limitations

- **Scanned PDFs**: Scanned/image-only PDFs are detected and flagged as `OCR Required`; built-in OCR (e.g., Tesseract / `ocrmypdf`) is not executed automatically.
- **Complex Financial Tables**: Dense multi-column financial statement tables in PDFs may lose perfect column alignment during plain text extraction.
- **Context Window Scope**: Structured extraction selects up to `12` high-signal chunks to stay within typical LLM context limits; very long 200-page 10-K filings may omit footnote details.
- **External LLM Dependency**: Generative QA and structured extraction require an API key (`GROQ_API_KEY` or `OPENAI_API_KEY`). No fake responses are substituted when credentials are absent.
- **Single-User Local Storage**: Document registry and FAISS index are stored locally on disk under `data/` rather than in a multi-tenant database.

---

## Future Improvements

- Integrate optional OCR pipeline (`ocrmypdf` / Tesseract / DocTR) for scanned PDFs.
- Add hybrid retrieval (BM25 + dense vector similarity with reciprocal rank fusion) and cross-encoder reranking.
- Support structured PDF table extraction (`pdfplumber` / Camelot) with DataFrame previews.
- Add multi-document comparative financial ratios and period-over-period charts.
- Containerize with Docker and add GitHub Actions CI for automated pytest runs.
