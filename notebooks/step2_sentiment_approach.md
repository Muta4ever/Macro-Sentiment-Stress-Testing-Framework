# Step 2 — FOMC Sentiment Approach & Model Choice

This note explains the choices behind the hawkish-dovish scorer: which model we
use, why we rejected the obvious alternative, how raw model outputs become a
single numeric score, and how that score feeds the downstream VAR.

---

## 1. Why not generic FinBERT?

The original project brief mentioned "FinBERT (Hugging Face) or VADER." Both are
reasonable starting points for *sentiment*, but neither measures what a monetary
stress test actually needs:

| Model | Trained on | Labels | Fit for hawkish/dovish? |
|-------|-----------|--------|-------------------------|
| **ProsusAI/finbert** | Financial PhraseBank (firm-level news headlines) | positive / negative / neutral | ❌ Firm-news sentiment is unrelated to monetary stance. A rate hike is "negative" for borrowers but the *statement* is hawkish. |
| **VADER** | General social-media lexicon | pos / neg / neu compound | ❌ Same mismatch — no concept of policy tone. |
| **FOMC-RoBERTa** | FOMC sentences (Shah et al., ACL 2023) | hawkish / dovish / neutral | ✅ Built for exactly this task. |

A central bank saying *"the Committee decided to raise the target range"* is
unambiguously **hawkish**, but generic FinBERT would score it based on whether
the sentence reads like good/bad firm news. That's the wrong axis entirely, so
we use a model trained on the right one.

---

## 2. Model: `karoldobiczek/roberta-large-fomc`

We use **`karoldobiczek/roberta-large-fomc`** — a RoBERTa-large model
fine-tuned on FOMC communications for hawkish/dovish/neutral stance
classification.

- **Base:** `roberta-large` fine-tuned on FOMC sentences.
- **Labels:** `{0: dovish, 1: hawkish, 2: neutral}` — explicit, human-readable.
- **Open access:** not gated, no auth or approval required.
- **Verified empirically** on held-out sentences: "raise the target range" →
  hawkish (0.79); "lower the target range" → dovish (0.82); voting roster →
  neutral (0.99).

### Why not the alternatives we tried first

| Model | Why rejected |
|-------|--------------|
| `gtfintechlab/FOMC-RoBERTa` (the ACL-2023 paper model) | **Gated** (`gated=manual`) — requires manual access approval. Blocks the pipeline until the maintainer grants it. |
| `ZiweiChen/FinBERT-FOMC` | Outputs **Positive/Negative/Neutral** (the original FinBERT firm-news labels), not hawkish/dovish. It's a generic sentiment classifier fine-tuned on FOMC text, not a monetary-stance model — "the Committee raised rates" scored 99% Neutral. Wrong task. |

The lesson: a model's *name* does not tell you its output labels. We always read
`model.config.id2label` and verify on a few test sentences before trusting a
model in the pipeline.

---

## 3. Why sentence-level, then aggregate

We classify **each sentence** of a statement and combine, rather than feeding
the whole document in one pass:

1. **Token limit.** RoBERTa accepts 512 tokens; a typical FOMC statement is
   500–900 words (~700–1,300 tokens). Whole-document inference would silently
   truncate the end of the statement.
2. **Stance is sentence-local.** "The Committee decided to raise…" is hawkish
   whether or not the next sentence is dovish ("…but will monitor incoming
   data"). Sentence-level scoring captures this mixed tone instead of averaging
   it away.
3. **Paper methodology.** Sentence-level aggregation is the approach in *Trillion
   Dollar Words* and most FOMC-text event studies.

Sentence splitting uses NLTK Punkt, with a regex fallback so a missing NLTK data
download never hard-blocks the pipeline.

---

## 4. From probabilities to a score

For each sentence the model emits softmax probabilities
`(p_hawkish, p_dovish, p_neutral)`. We produce two aggregate metrics:

### Continuous score (primary — used by the VAR)

```
sentence_score  = p_hawkish − p_dovish          ∈ [-1, +1]
document_score  = mean(sentence_score)          ∈ [-1, +1]
```

- **+1** = every sentence strongly hawkish
- **0** = neutral, or balanced hawkish/dovish
- **-1** = every sentence strongly dovish

**Why this form:** it's continuous and reacts to *intensity* (a sentence that's
55% hawkish contributes less than one at 95%), which gives the VAR a smoothly
varying stance series rather than a jumpy integer count. That's important for
Step 4, where a "1-σ hawkish shock" is literally one standard deviation of this
series.

### Count-based Hawkish-Dovish Score (HDS, for comparability)

```
HDS = (N_hawkish − N_dovish) / (N_hawkish + N_dovish + N_neutral)   ∈ [-1, +1]
```

where `N_*` counts sentences whose *argmax* label is each class. This is the
discrete formulation reported in much of the event-study literature; we compute
it alongside the continuous score so results can be cross-checked against
published numbers, but the VAR consumes the continuous `score`.

---

## 5. How the score feeds the VAR (preview — Step 3)

The per-meeting score series is **irregularly spaced** (8 FOMC meetings/year)
while the Step 1 macro/market panel is **monthly**. Step 3 will:

1. Forward-fill the latest statement score into each month until the next
   meeting (the "standing sentiment" until the Fed speaks again), and
2. Use the **change** in that standing score as the monetary-sentiment shock
   variable in the VAR — a sudden hawkish shift is exactly the impulse whose
   sector-by-sector response Step 4's IRFs will trace out.

---

## 6. Caveats & known limits

- **Model selection was data-driven.** Two "obvious" candidates were rejected
  after empirical testing: `gtfintechlab/FOMC-RoBERTa` is gated (manual access
  approval required), and `ZiweiChen/FinBERT-FOMC` emits generic
  Positive/Negative/Neutral labels, not hawkish/dovish. The chosen
  `karoldobiczek/roberta-large-fomc` is open and produces correct stance labels.
- **Pre-2006 statements** live under a different URL scheme on the Fed site and
  aren't scraped by the current `fomc_scraper`. Our default window starts in
  2015, so this is fine for now; extending backwards is a documented follow-up.
- **Minutes vs. statements:** we score the post-meeting *press statement*
  (terse, market-moving), not the longer *minutes* released three weeks later.
  Statements are the right instrument for capturing immediate policy-tone shocks.
