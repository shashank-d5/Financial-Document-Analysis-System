"""Financial sentiment analysis using ProsusAI/finbert with batched CPU inference."""

from __future__ import annotations

import torch

from models.financial_schemas import (
    DocumentSentimentSummary,
    LoadedDocument,
    PassageSentiment,
    SentimentLabel,
)
from core.text_processor import TextProcessor
from utils.logger import get_logger

logger = get_logger(__name__)


class SentimentModelError(RuntimeError):
    """Raised when FinBERT cannot be loaded or inference fails."""


class FinBERTSentimentAnalyzer:
    """Runs passage-level financial sentiment analysis with ProsusAI/finbert."""

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        device: str = "cpu",
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = max(1, batch_size)
        self.max_length = min(512, max(16, max_length))
        self._tokenizer = None
        self._model = None
        self._id2label: dict[int, str] = {}

    def _load_model(self) -> None:
        """Lazily load FinBERT tokenizer and model weights."""
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            logger.info("Loading FinBERT model '%s' on '%s'...", self.model_name, self.device)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            self._id2label = {
                int(idx): str(label).strip().lower()
                for idx, label in self._model.config.id2label.items()
            }
            logger.info("FinBERT loaded successfully with labels: %s", self._id2label)
        except Exception as exc:
            msg = (
                f"Failed to load FinBERT model '{self.model_name}'. "
                f"Verify network access for first download or local Hugging Face cache. Details: {exc}"
            )
            logger.error(msg)
            raise SentimentModelError(msg) from exc

    def analyze_texts(
        self,
        texts: list[str],
        metadata_list: list[dict] | None = None,
    ) -> list[PassageSentiment]:
        """Classify a batch of financial texts into positive/negative/neutral with confidence."""
        if not texts:
            return []

        self._load_model()
        assert self._tokenizer is not None and self._model is not None

        results: list[PassageSentiment] = []
        meta_list = metadata_list if metadata_list and len(metadata_list) == len(texts) else [{} for _ in texts]

        for start in range(0, len(texts), self.batch_size):
            batch_texts = [t.strip() for t in texts[start : start + self.batch_size]]
            batch_metas = meta_list[start : start + self.batch_size]

            encoded = self._tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                logits = self._model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

            for text, meta, prob_row in zip(batch_texts, batch_metas, probs):
                score_map: dict[str, float] = {}
                for idx, prob in enumerate(prob_row):
                    label_str = self._id2label.get(idx, "neutral")
                    score_map[label_str] = round(float(prob), 4)

                best_label_str = max(score_map, key=score_map.get)
                try:
                    label_enum = SentimentLabel(best_label_str)
                except ValueError:
                    label_enum = SentimentLabel.NEUTRAL

                results.append(
                    PassageSentiment(
                        text=text,
                        label=label_enum,
                        confidence=float(score_map[best_label_str]),
                        scores=score_map,
                        document_name=str(meta.get("document_name", "")),
                        page_number=meta.get("page_number"),
                        doc_id=str(meta.get("doc_id", "")),
                    )
                )

        return results

    def analyze_document(
        self,
        loaded_doc: LoadedDocument,
        max_passages: int = 120,
        top_n_highlights: int = 5,
    ) -> DocumentSentimentSummary:
        """Analyze a full document by segmenting into passages and aggregating predictions."""
        passage_dicts = TextProcessor.extract_passages_for_sentiment(
            loaded_doc, max_passages=max_passages
        )
        if not passage_dicts:
            return DocumentSentimentSummary(document_name=loaded_doc.record.document_name)

        texts = [p["text"] for p in passage_dicts]
        predictions = self.analyze_texts(texts, metadata_list=passage_dicts)
        return self.aggregate_sentiments(
            predictions,
            document_name=loaded_doc.record.document_name,
            top_n_highlights=top_n_highlights,
        )

    @staticmethod
    def aggregate_sentiments(
        passages: list[PassageSentiment],
        document_name: str = "All Documents",
        top_n_highlights: int = 5,
    ) -> DocumentSentimentSummary:
        """Aggregate passage-level predictions into a document/corpus sentiment summary."""
        total = len(passages)
        if total == 0:
            return DocumentSentimentSummary(document_name=document_name)

        pos = [p for p in passages if p.label == SentimentLabel.POSITIVE]
        neg = [p for p in passages if p.label == SentimentLabel.NEGATIVE]
        neu = [p for p in passages if p.label == SentimentLabel.NEUTRAL]

        pos_count, neg_count, neu_count = len(pos), len(neg), len(neu)
        avg_conf = sum(p.confidence for p in passages) / total
        net_score = (pos_count - neg_count) / total

        if net_score > 0.10:
            overall = SentimentLabel.POSITIVE
        elif net_score < -0.10:
            overall = SentimentLabel.NEGATIVE
        else:
            overall = SentimentLabel.NEUTRAL

        top_positive = sorted(pos, key=lambda x: x.confidence, reverse=True)[:top_n_highlights]
        top_negative = sorted(neg, key=lambda x: x.confidence, reverse=True)[:top_n_highlights]

        return DocumentSentimentSummary(
            document_name=document_name,
            total_passages=total,
            positive_count=pos_count,
            negative_count=neg_count,
            neutral_count=neu_count,
            positive_ratio=round(pos_count / total, 4),
            negative_ratio=round(neg_count / total, 4),
            neutral_ratio=round(neu_count / total, 4),
            avg_confidence=round(avg_conf, 4),
            net_sentiment_score=round(net_score, 4),
            overall_label=overall,
            top_positive=top_positive,
            top_negative=top_negative,
            passages=passages,
        )
