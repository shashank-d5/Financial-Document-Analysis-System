"""Automated retrieval & source-attribution evaluation script for the RAG pipeline.

Runs a curated set of benchmark financial questions against the included synthetic
report (sample_data/acme_corp_fy2025_report.txt) using real Sentence-Transformer
embeddings and FAISS retrieval.

NOTE: This script evaluates *automated retrieval relevance and source attribution*
(Hit@K, MRR, expected page match, keyword coverage). It does NOT fabricate human
evaluation scores or LLM answer quality scores when an LLM API key is absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running directly via `python scripts/evaluate_rag.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from core.document_loader import DocumentLoader
from core.embeddings import SentenceTransformerEmbeddingService
from core.llm_provider import create_llm_provider
from core.rag_pipeline import FinancialRAGPipeline
from core.text_processor import TextProcessor
from core.vector_store import FinancialVectorStore

BENCHMARK_QUESTIONS = [
    {
        "question": "What was Acme Cloud Technologies' total revenue in FY2025?",
        "expected_pages": [1, 2],
        "expected_terms": ["486.4", "revenue"],
    },
    {
        "question": "What was the company's diluted earnings per share (EPS)?",
        "expected_pages": [1, 2],
        "expected_terms": ["2.14", "EPS"],
    },
    {
        "question": "Summarize the company's operating cash flow and free cash flow.",
        "expected_pages": [2],
        "expected_terms": ["104.7", "85.3", "cash flow"],
    },
    {
        "question": "What were the company's total assets and total liabilities at year end?",
        "expected_pages": [2],
        "expected_terms": ["612.8", "214.3", "assets", "liabilities"],
    },
    {
        "question": "Why did gross margin decline slightly in FY2025?",
        "expected_pages": [3],
        "expected_terms": ["71.8", "gross margin", "GPU"],
    },
    {
        "question": "What major risks did management identify?",
        "expected_pages": [4],
        "expected_terms": ["Cybersecurity", "Competition", "Macroeconomic"],
    },
    {
        "question": "What is management's FY2026 revenue guidance?",
        "expected_pages": [5],
        "expected_terms": ["560.0", "580.0", "FY2026"],
    },
]


def run_evaluation(top_k: int = 4) -> dict:
    settings = get_settings()
    sample_path = settings.sample_data_dir / "acme_corp_fy2025_report.txt"
    if not sample_path.exists():
        raise FileNotFoundError(f"Sample document not found: {sample_path}")

    loader = DocumentLoader()
    loaded = loader.load_from_path(sample_path, persist_file=False)
    processor = TextProcessor(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    chunks = processor.chunk_document(loaded)

    embeddings = SentenceTransformerEmbeddingService(model_name=settings.embedding_model, device=settings.device)
    store = FinancialVectorStore(embedding_service=embeddings, model_name=settings.embedding_model)
    store.build_from_documents(chunks)

    llm_provider = create_llm_provider(settings)
    pipeline = FinancialRAGPipeline(
        vector_store=store,
        llm_provider=llm_provider,
        top_k=top_k,
        min_similarity_score=settings.min_similarity_score,
    )

    page_hits = 0
    term_hits = 0
    reciprocal_ranks: list[float] = []
    details: list[dict] = []

    print(f"\n=== Automated RAG Retrieval Evaluation (top_k={top_k}) ===")
    print(f"Document: {sample_path.name} | Pages: {loaded.record.page_count} | Chunks: {len(chunks)}")
    print(f"LLM Available: {llm_provider.is_available()} ({llm_provider.status_message()})\n")

    for idx, case in enumerate(BENCHMARK_QUESTIONS, start=1):
        q = case["question"]
        expected_pages = set(case["expected_pages"])
        expected_terms = [t.lower() for t in case["expected_terms"]]

        results = pipeline.retrieve(q, top_k=top_k)
        retrieved_pages = [r.page_number for r in results]
        combined_text = " ".join(r.content.lower() for r in results)

        # Page Hit@K and MRR
        rr = 0.0
        for rank, hit in enumerate(results, start=1):
            if hit.page_number in expected_pages:
                rr = 1.0 / rank
                break
        page_hit = rr > 0.0
        page_hits += int(page_hit)
        reciprocal_ranks.append(rr)

        # Term coverage across retrieved context
        matched_terms = [t for t in expected_terms if t in combined_text]
        term_ok = len(matched_terms) == len(expected_terms)
        term_hits += int(term_ok)

        # Check source metadata presence
        citations_present = all(bool(r.document_name) and r.page_number is not None for r in results)

        status = "PASS" if (page_hit and term_ok and citations_present) else "PARTIAL"
        print(
            f"[{idx}] {status:7s} | Pages={retrieved_pages} (exp {sorted(expected_pages)}) "
            f"| Terms={len(matched_terms)}/{len(expected_terms)} | RR={rr:.2f} | Q: {q}"
        )

        details.append(
            {
                "question": q,
                "expected_pages": sorted(expected_pages),
                "retrieved_pages": retrieved_pages,
                "top_similarity": round(results[0].score, 4) if results else 0.0,
                "reciprocal_rank": round(rr, 4),
                "matched_terms": matched_terms,
                "total_expected_terms": len(expected_terms),
                "citations_present": citations_present,
            }
        )

    n = len(BENCHMARK_QUESTIONS)
    summary = {
        "evaluation_type": "automated_retrieval_only",
        "human_evaluation_included": False,
        "document": sample_path.name,
        "top_k": top_k,
        "total_questions": n,
        "page_hit_at_k": round(page_hits / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "full_term_recall_at_k": round(term_hits / n, 4),
        "llm_available": llm_provider.is_available(),
        "results": details,
    }

    print("\n--- Automated Metrics Summary ---")
    print(f"Page Hit@{top_k}:          {page_hits}/{n} ({summary['page_hit_at_k'] * 100:.1f}%)")
    print(f"MRR:                   {summary['mrr']:.4f}")
    print(f"Full Term Recall@{top_k}:  {term_hits}/{n} ({summary['full_term_recall_at_k'] * 100:.1f}%)")
    print("Note: Generative answer faithfulness requires human review with a configured LLM API key.\n")
    return summary


if __name__ == "__main__":
    settings = get_settings()
    report = run_evaluation(top_k=settings.top_k)
    out_path = PROJECT_ROOT / "data" / "eval_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {out_path}")
