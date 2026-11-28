# Aspect-Based Sentiment Analysis — from benchmarks to luxury reviews

> NLP final project (CentraleSupélec × ESSEC, AIDAMS) — Project 7: Aspect-Based Sentiment Analysis for Product Reviews.
> Status: 🚧 work in progress — pipeline model implemented, experiments running.

## Overview

*(3–4 paragraphs to write at the end. Suggested flow:)*

1. **Problem.** A star rating says *whether* a customer is happy, not *why*. ABSA finds the aspects a review talks about ("battery", "stitching", "service") and the sentiment towards each one.
2. **What this project does.** Two approaches, compared on the SemEval-2014 benchmark: a two-stage **pipeline** (extract aspects → classify each one) and a **joint multi-task** model (both at once with a shared encoder).
3. **Real-world test.** The best model is applied to luxury and fashion reviews, a domain it never saw in training, to measure how well it transfers.
4. **Key results.** *(fill in: best F1 scores, main finding of the ablations, main error types)*

## Installation

Prerequisites: Python 3.10+, and optionally a GPU (Google Colab works).

```bash
git clone <repo-url> && cd absa-luxury-reviews
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest            # all tests should pass
```

## Dataset

**SemEval-2014 Task 4** (Pontiki et al., 2014): English laptop and restaurant review sentences, annotated with aspect terms, their character offsets, and their polarity. Official page: https://alt.qcri.org/semeval2014/task4/

```bash
python data/scripts/download_semeval14.py   # downloads + checks SHA-256 checksums
python -m src.preprocessing                 # writes data/processed/*.jsonl
```

Statistics (after removing the 166 `conflict` aspects, as is standard):

| Split | Sentences | With ≥1 aspect | With ≥2 aspects | Aspects | Positive | Negative | Neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| Laptops train | 3,045 | 1,462 | 545 | 2,313 | 987 | 866 | 460 |
| Laptops test | 800 | 411 | 152 | 638 | 341 | 128 | 169 |
| Restaurants train | 3,041 | 1,978 | 970 | 3,602 | 2,164 | 805 | 633 |
| Restaurants test | 800 | 600 | 315 | 1,120 | 728 | 196 | 196 |

**Preprocessing.** Sentences are split into word tokens with their character offsets. Aspect spans become BIO tags (`B-ASP`, `I-ASP`, `O`) for extraction; each (sentence, aspect) pair becomes one example for sentiment classification. 10% of each training set is held out for validation; the test sets are only used for final results.

**Out-of-domain data (luxury / fashion):** *(to be added)*

## Model Architecture

| Model | File | Idea |
|---|---|---|
| Pipeline (baseline) | `models/baseline.py` | BERT token classifier for aspects → BERT sentence-pair classifier for sentiment |
| Joint (advanced) | `models/advanced.py` | One shared encoder, a tagging head and a span-sentiment head (average of the span's vectors), trained with loss = tagging + λ · sentiment |

Hyperparameters live in `configs/config.yaml`; each experiment has its own file in `configs/experiments/`. *(add the tuning procedure and the final values)*

## Training

On a GPU (easiest: open `notebooks/train_colab.ipynb` in Google Colab):

```bash
python -m src.training --config configs/config.yaml --seed 42 --save-model
python -m src.training --config configs/config.yaml --limit 64 --epochs 1   # quick check
```

All experiments × 5 seeds (resumable if interrupted):

```bash
python -m src.run_experiments --output-dir outputs
```

Each run writes `outputs/<run_name>/seed_<seed>/metrics.json` (scores and training history) and `predictions_<domain>.jsonl` (every test sentence with correct and predicted aspects).

## Evaluation

| Metric | What it measures | Why |
|---|---|---|
| Aspect extraction F1 (exact match) | Are the aspect spans right? | Standard SemEval metric |
| Sentiment accuracy + macro-F1 | Is the polarity right, given gold aspects? | Macro-F1 because neutral is rare |
| End-to-end pair F1 | Span **and** polarity both right | The real-world task |

All numbers are reported as mean ± std over 5 seeds, with significance tests. *(results table to add)*

## Demo

```bash
MODEL_DIR=outputs/final_pipeline_roberta_both/seed_42 \
LUXURY_SUMMARY=outputs/luxury/analysis/luxury_aspect_summary.csv \
streamlit run app.py
```

Five tabs: *Read a review* (aspects highlighted in the text with their sentiment and confidence,
inference time, model size), *Under the hood* (the B/I/O tag of every word, then the sentiment
classifier's probabilities for each aspect), *Experiments* (ablation results and the domain-shift
chart), *Premium fashion* (opinions per aspect over 10,434 review sentences) and *Read a pile of
reviews* (upload a CSV, get the per-aspect summary).

*(screenshot to add)*

## Docker

```bash
docker build -t absa-demo .
docker run -p 8501:8501 -v /path/to/final_pipeline_roberta_both/seed_42:/app/model absa-demo
```

Then open http://localhost:8501.

## Project Structure

```
├── data/
│   ├── raw/              # downloaded XML (not committed)
│   ├── processed/        # JSONL produced by src/preprocessing.py (not committed)
│   └── scripts/          # download_semeval14.py
├── models/
│   ├── baseline.py       # pipeline: extractor + sentiment classifier
│   ├── advanced.py       # joint multi-task model
│   └── utils.py          # seeding, device, parameter count
├── src/
│   ├── preprocessing.py  # XML → tokens, BIO tags, aspect pairs
│   ├── data.py           # word → BERT piece label alignment, datasets
│   ├── training.py       # training entry point
│   ├── evaluation.py     # extraction F1, sentiment scores, pair F1
│   ├── run_experiments.py # all configs × all seeds
│   ├── results.py        # mean ± std tables, paired t-tests
│   └── inference.py      # predictor used by the demo
├── notebooks/
│   ├── exploration.ipynb # dataset statistics and examples
│   ├── train_colab.ipynb # trains the model on a Colab GPU
│   └── analysis.ipynb    # results, significance tests, error analysis
├── configs/
│   ├── config.yaml       # default hyperparameters
│   └── experiments/      # one file per experiment (baseline + ablations)
├── tests/                # unit tests (preprocessing, metrics, models)
├── docs/                 # project plan and report outline
├── app.py                # Streamlit demo
├── Dockerfile
├── requirements.txt
└── report.pdf            # technical report (final)
```

## Future Work

*(to write at the end)*

## References

- M. Pontiki et al. 2014. *SemEval-2014 Task 4: Aspect Based Sentiment Analysis.* SemEval.
- J. Devlin et al. 2019. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL.
- *(at least 10 papers in the report — see docs/report_outline.md)*
