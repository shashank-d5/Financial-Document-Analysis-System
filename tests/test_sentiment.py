"""Tests for FinBERT sentiment analysis inference and aggregation."""

from __future__ import annotations

import pytest

from core.sentiment_analyzer import FinBERTSentimentAnalyzer
from models.financial_schemas import PassageSentiment, SentimentLabel


def test_aggregate_sentiments_computes_ratios_and_highlights() -> None:
    passages = [
        PassageSentiment(text="Record revenue growth.", label=SentimentLabel.POSITIVE, confidence=0.95),
        PassageSentiment(text="Margins expanded sharply.", label=SentimentLabel.POSITIVE, confidence=0.88),
        PassageSentiment(text="Litigation risk increased.", label=SentimentLabel.NEGATIVE, confidence=0.91),
        PassageSentiment(text="The quarter ended December 31.", label=SentimentLabel.NEUTRAL, confidence=0.80),
    ]
    summary = FinBERTSentimentAnalyzer.aggregate_sentiments(passages, document_name="test.pdf")

    assert summary.total_passages == 4
    assert summary.positive_count == 2
    assert summary.negative_count == 1
    assert summary.neutral_count == 1
    assert summary.net_sentiment_score == pytest.approx(0.25, abs=1e-3)
    assert summary.overall_label == SentimentLabel.POSITIVE
    assert summary.top_positive[0].confidence == 0.95
    assert summary.top_negative[0].confidence == 0.91


@pytest.mark.slow
def test_finbert_real_inference_cpu() -> None:
    analyzer = FinBERTSentimentAnalyzer(model_name="ProsusAI/finbert", device="cpu", batch_size=2)
    texts = [
        "Operating profit jumped 35% year-over-year, exceeding analyst expectations.",
        "The company reported a sharp loss and warned of deteriorating liquidity.",
        "The fiscal year ended on December 31, 2025.",
    ]
    preds = analyzer.analyze_texts(texts)
    assert len(preds) == 3
    assert preds[0].label == SentimentLabel.POSITIVE
    assert preds[1].label == SentimentLabel.NEGATIVE
    assert all(0.0 <= p.confidence <= 1.0 for p in preds)
    assert all(abs(sum(p.scores.values()) - 1.0) < 0.02 for p in preds)
