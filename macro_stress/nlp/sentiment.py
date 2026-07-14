"""FOMC hawkish-dovish sentiment scorer.

Uses ``gtfintechlab/FOMC-RoBERTa`` to classify each sentence of an FOMC
statement as hawkish / dovish / neutral, then aggregates to a single per-meeting
stance score on a [-1, +1] scale (+1 = strongly hawkish, -1 = strongly dovish).

Two aggregate scores are produced per document:
  * ``score``: mean(p_hawkish - p_dovish) over sentences. Smooth, continuous,
    well-suited as the sentiment input to a VAR (Step 3).
  * ``hds``  : (N_hawkish - N_dovish) / (N_hawk + N_dove + N_neut). Count-based
    Hawkish-Dovish Score reported in the event-study literature.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import pandas as pd

from ..config import FOMC_SENTIMENT_MODEL

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Sentence tokenization with a graceful fallback.
# --------------------------------------------------------------------------- #
def _split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences.

    Prefers NLTK's Punkt tokenizer; falls back to a regex splitter if NLTK or
    its Punkt model isn't available, so the scorer never hard-fails on setup.
    """
    try:
        from nltk.tokenize import sent_tokenize  # noqa: WPS433 (lazy import)

        try:
            return [s.strip() for s in sent_tokenize(text) if s.strip()]
        except LookupError:
            logger.warning(
                "NLTK Punkt not found — falling back to regex sentence splitter. "
                "Run `python -m nltk.downloader punkt` for better accuracy."
            )
    except ImportError:
        logger.warning("nltk not installed — using regex sentence splitter.")

    # Fallback: split on ., !, ? followed by whitespace + capital.
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [s.strip() for s in raw if s.strip()]


# --------------------------------------------------------------------------- #
# Scorer.
# --------------------------------------------------------------------------- #
class FOMCSentimentScorer:
    """Sentence-level hawkish-dovish scorer backed by FOMC-RoBERTa.

    The model loads once on construction (~500MB download the first time, cached
    thereafter by Hugging Face). Raw ``LABEL_0/1/2`` outputs are normalized to
    hawkish/dovish/neutral by matching on the label *string*, not the index, so
    a model swap (e.g. to a model with different label ordering) works without
    code changes.
    """

    def __init__(self, model_name: str = FOMC_SENTIMENT_MODEL):
        self.model_name = model_name
        self._pipeline: Any = None
        self._label_map: dict[str, str] = {}

    # --- lazy model loading -------------------------------------------------
    def _load(self) -> None:
        if self._pipeline is not None:
            return
        logger.info("Loading sentiment model %s ...", self.model_name)
        try:
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                pipeline,
            )
        except ImportError as exc:
            raise ImportError(
                "transformers/torch not installed. Run "
                "`pip install transformers torch` to use FOMCSentimentScorer."
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._pipeline = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            top_k=None,  # return scores for all classes
        )

        # Build a label-string -> canonical-role map from the model config.
        # e.g. {"LABEL_1": "hawkish", "LABEL_0": "dovish", "LABEL_2": "neutral"}
        id2label = getattr(model.config, "id2label", {})
        for role in ("hawkish", "dovish", "neutral"):
            for _idx, raw_label in id2label.items():
                if role in raw_label.lower():
                    self._label_map[raw_label.lower()] = role
        # Safety net: if string matching missed anything, fall back to the
        # canonical FOMC-RoBERTa ordering (LABEL_0=Dovish, LABEL_1=Hawkish,
        # LABEL_2=Neutral).
        if len(self._label_map) < 3:
            logger.warning(
                "Could not auto-detect all label roles from config; "
                "using FOMC-RoBERTa default ordering."
            )
            self._label_map = {
                "label_0": "dovish",
                "label_1": "hawkish",
                "label_2": "neutral",
            }
        logger.info("Label map resolved: %s", self._label_map)

    # --- classification of a single batch of sentences ----------------------
    def _classify(self, sentences: list[str]) -> list[dict[str, float]]:
        """Return ``[{hawkish: p, dovish: p, neutral: p}, ...]`` per sentence."""
        self._load()
        if not sentences:
            return []
        # FOMC-RoBERTa has a 512-token limit. Truncate long sentences to avoid
        # tokenizer warnings / index errors; monetary sentences are rarely this long.
        results = self._pipeline(sentences, truncation=True)
        per_sentence: list[dict[str, float]] = []
        for row in results:
            probs = {"hawkish": 0.0, "dovish": 0.0, "neutral": 0.0}
            # `row` is a list of {label, score} dicts (top_k=None).
            for entry in row:
                role = self._label_map.get(entry["label"].lower())
                if role in probs:
                    probs[role] = float(entry["score"])
            per_sentence.append(probs)
        return per_sentence

    # --- public scoring API -------------------------------------------------
    def score_text(self, text: str) -> dict:
        """Score a single FOMC statement.

        Returns a dict with the document-level ``score`` and ``hds`` plus the
        per-sentence breakdown used to compute them.
        """
        sentences = _split_sentences(text)
        probs = self._classify(sentences)

        n_hawk = sum(1 for p in probs if max(p, key=p.get) == "hawkish")
        n_dove = sum(1 for p in probs if max(p, key=p.get) == "dovish")
        n_neut = sum(1 for p in probs if max(p, key=p.get) == "neutral")

        sentence_scores = [p["hawkish"] - p["dovish"] for p in probs]
        score = float(pd.Series(sentence_scores).mean()) if sentence_scores else 0.0

        denom = n_hawk + n_dove + n_neut
        hds = (n_hawk - n_dove) / denom if denom else 0.0

        return {
            "score": score,          # mean(p_hawk - p_dove), in [-1, +1]
            "hds": hds,              # count-based, in [-1, +1]
            "n_sentences": len(sentences),
            "n_hawkish": n_hawk,
            "n_dovish": n_dove,
            "n_neutral": n_neut,
            "sentence_scores": sentence_scores,
        }

    def score_corpus(self, corpus: pd.DataFrame) -> pd.DataFrame:
        """Score every statement in a corpus DataFrame (cols: date, url, text).

        Returns ``[date, score, hds, n_sentences, n_hawkish, n_dovish, n_neutral, url]``
        sorted by date — the hawkish-dovish time series the VAR will consume.
        """
        records: list[dict] = []
        for _, row in corpus.iterrows():
            res = self.score_text(row["text"])
            records.append(
                {
                    "date": row["date"],
                    "score": res["score"],
                    "hds": res["hds"],
                    "n_sentences": res["n_sentences"],
                    "n_hawkish": res["n_hawkish"],
                    "n_dovish": res["n_dovish"],
                    "n_neutral": res["n_neutral"],
                    "url": row.get("url", ""),
                }
            )
            logger.info(
                "Scored %s: score=%.3f hds=%.3f (%d hawk / %d dove / %d neut)",
                pd.to_datetime(row["date"]).date(),
                res["score"],
                res["hds"],
                res["n_hawkish"],
                res["n_dovish"],
                res["n_neutral"],
            )

        out = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
        return out


if __name__ == "__main__":
    # Quick smoke test on a single hawkish / dovish sentence pair.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    scorer = FOMCSentimentScorer()
    hawkish = "The Committee decided to raise the target range for the federal funds rate."
    dovish = "In light of the implications for the labor market, the Committee decided to lower the target range."
    for s in (hawkish, dovish):
        print(f"\n{text_repr(s)}")
        print(scorer.score_text(s))


def text_repr(s: str) -> str:
    return repr(s)
