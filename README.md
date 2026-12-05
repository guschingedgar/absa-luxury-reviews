# Aspect-Based Sentiment Analysis: from Benchmarks to Premium Fashion Reviews

> NLP final project (CentraleSupélec × ESSEC Business School, BSc AIDAMS), Project 7: Aspect-Based Sentiment Analysis for Product Reviews.
> Author: Edgar Gusching. The full technical report is [`report.pdf`](report.pdf).

## Overview

A star rating tells a brand whether a customer is happy, but not why. A review such as "The dial is stunning but the strap started peeling after a month" holds two opinions about two parts of the same product. Aspect-based sentiment analysis (ABSA) finds the parts a review talks about, here "dial" and "strap", and the opinion given on each one.

This project compares two ways of doing it on the SemEval-2014 benchmark (laptop and restaurant reviews). The **pipeline** uses two models in a row: one finds the aspects, the other judges each one. The **joint model** does both jobs with one shared encoder. A simple dictionary method serves as a baseline. Every configuration is trained with 5 random seeds and compared with paired t-tests.

The best model is then tested on **premium fashion reviews** (Amazon products priced at $150 or more), a domain it never saw in training, using 118 sentences labelled by hand for this project.

**Key results**

| | Laptops | Restaurants | Premium fashion |
|---|---:|---:|---:|
| Final model (RoBERTa pipeline, trained on both domains), end-to-end F1 | **0.685** | **0.783** | **0.595** |
| Aspect extraction F1 | 0.831 | 0.882 | 0.635 |
| Sentiment accuracy | 0.823 | 0.876 | 0.915 |

- The pipeline beats the joint model (0.614 against 0.575 end-to-end F1 on laptops, p = 0.001). The whole gap comes from aspect extraction; sentiment is the same.
- RoBERTa adds 6.8 points over BERT (p < 0.001) and handles an unseen domain much better.
- On premium fashion, sentiment carries over well but extraction drops, mostly because the model tags product names such as "earrings" or "dress" as aspects, a habit learned from restaurant reviews.
- Two thirds of the 142 analysed errors come from finding aspects, not from judging them.

## Installation

Requirements: Python 3.10 or newer. A GPU is only needed to train the models (Google Colab or Kaggle work).

```bash
git clone https://github.com/guschingedgar/absa-luxury-reviews.git
cd absa-luxury-reviews
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest            # 47 tests, all should pass
```

## Dataset

**SemEval-2014 Task 4** (Pontiki et al., 2014): English sentences from laptop and restaurant reviews, with the aspect terms, their position in the sentence and their polarity. Official page: https://alt.qcri.org/semeval2014/task4/

```bash
python data/scripts/download_semeval14.py   # downloads the 4 files and checks them
python -m src.preprocessing                 # writes data/processed/*.jsonl
```

After removing the 166 aspects labelled `conflict`, as is standard:

| Split | Sentences | With ≥1 aspect | With ≥2 aspects | Aspects | Positive | Negative | Neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| Laptops train | 3,045 | 1,462 | 545 | 2,313 | 987 | 866 | 460 |
| Laptops test | 800 | 411 | 152 | 638 | 341 | 128 | 169 |
| Restaurants train | 3,041 | 1,978 | 970 | 3,602 | 2,164 | 805 | 633 |
| Restaurants test | 800 | 600 | 315 | 1,120 | 728 | 196 | 196 |

**Preprocessing.** Each sentence is split into words, keeping their character positions. For extraction, every word gets a BIO tag (`B-ASP` for the first word of an aspect, `I-ASP` for the next ones, `O` otherwise), and the tags are aligned with the model's sub-word pieces. For sentiment, each sentence and aspect pair becomes one example. 10% of the training sentences are kept aside for validation; the test sets are only used for the final results.

**Premium fashion data.** The *Amazon Fashion* category of Amazon Reviews 2023 (Hou et al., 2024), filtered to products priced at $150 or more: 1,924 products, 3,000 reviews, 10,434 sentences. 120 sentences were sampled and labelled following [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md); an LLM drafted the labels and the author reviewed every one. The final set has 118 sentences and 59 aspects: [`data/luxury/annotation.csv`](data/luxury/annotation.csv).

```bash
python -m src.luxury prepare --out outputs/luxury
```

## Model Architecture

| Model | File | How it works |
|---|---|---|
| Pipeline | `models/baseline.py` | An encoder that tags each word (B/I/O) to find the aspects, then a second encoder that reads "sentence [SEP] aspect" and predicts the polarity |
| Joint model | `models/advanced.py` | One shared encoder with two heads: a tagging head, and a sentiment head that averages the vectors of the words inside each aspect. Trained with loss = tagging + λ · sentiment, λ = 1 |
| Dictionary baseline | `src/baselines.py` | No neural network: remembers every aspect term seen in training and always predicts the most common polarity (positive) |

**Training settings**, shared by all neural models (`configs/config.yaml`): AdamW, learning rate 3e-5 with 10% warm-up then linear decay, weight decay 0.01, batch size 16, 5 epochs (the best epoch on validation is kept), dropout 0.1, inputs of at most 128 pieces. Encoders: `bert-base-uncased` and `roberta-base`.

**Tuning.** The learning rate was checked with a search over 2e-5, 3e-5 and 5e-5 on the reference model (3 seeds each, validation scores only; `configs/tuning/`, section 11 of the training notebook). 2e-5 was slightly worse on extraction (p = 0.04); 5e-5 was slightly better on average but not significantly (p = 0.47 and 0.59) and less stable, so 3e-5 was kept.

## Training

The easiest way is to open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab with a T4 GPU and run it part by part. The same steps from a terminal:

```bash
python -m src.training --config configs/config.yaml --limit 64 --epochs 1   # quick check
python -m src.run_experiments --output-dir outputs                         # 5 experiments x 5 seeds
python -m src.training --config configs/final.yaml --seed 42 --save-model --output-dir outputs   # final model
```

| Experiment | What it tests |
|---|---|
| `pipeline_bert_laptops` | The reference model |
| `joint_bert_laptops` | Ablation 1: joint model instead of the pipeline |
| `pipeline_roberta_laptops` | Ablation 2: RoBERTa instead of BERT |
| `pipeline_bert_restaurants`, `pipeline_bert_both` | Ablation 3: the training domain |

Each run writes `outputs/<experiment>/seed_<seed>/metrics.json` (scores and training history) and one predictions file per test set. Runs that are already finished are skipped, so the script can be restarted after an interruption. The `metrics.json` of every trained model is copied in [`results/runs/`](results/runs).

## Evaluation

| Metric | What it measures | Why |
|---|---|---|
| Extraction F1 (exact match) | Are the aspect spans right? | The standard SemEval metric |
| Sentiment accuracy and macro-F1 | Is the polarity right, given the correct aspects? | Macro-F1 because neutral is rare |
| End-to-end F1 | Are the span **and** the polarity both right? | What a user actually sees |

Results are the mean ± standard deviation over 5 seeds (13, 42, 2026, 7, 99), and differences are tested with paired t-tests. Test scores:

| Model (training data) | Laptops end-to-end F1 | Restaurants end-to-end F1 |
|---|---:|---:|
| Dictionary baseline (laptops) | 0.347 | 0.159 |
| BERT pipeline, reference (laptops) | 0.614 ± 0.007 | 0.302 ± 0.029 |
| BERT joint model (laptops) | 0.575 ± 0.006 | 0.316 ± 0.055 |
| RoBERTa pipeline (laptops) | 0.683 ± 0.011 | 0.508 ± 0.023 |
| BERT pipeline (restaurants) | 0.268 ± 0.039 | 0.729 ± 0.013 |
| BERT pipeline (both) | 0.622 ± 0.016 | 0.750 ± 0.006 |
| **Final: RoBERTa pipeline (both)** | **0.685** | **0.783** |

[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb) recomputes every number of the report from the files in `results/`, with the significance tests, the premium fashion scores and the error analysis. It needs no GPU.

**Error analysis.** 142 errors of the final model (45 laptops, 45 restaurants, all 52 on premium fashion) were sorted into 11 categories: [`data/errors/errors_reviewed.csv`](data/errors/errors_reviewed.csv). Simple rules gave a first category, an LLM-assisted second pass changed 51 of them with a written reason, and the author checked every change.

## Demo

**Online demo: https://absa-luxury-reviews.streamlit.app** (Streamlit Community Cloud, CPU; if the app has been asleep, the first load takes about a minute).

A Streamlit app with five tabs: *Read a review* (aspects highlighted with their sentiment and confidence), *Under the hood* (the B/I/O tag of every word and the classifier's probabilities), *Experiments* (the results and the domain-shift chart), *Premium fashion* (opinions per aspect over 10,434 sentences) and *Read a pile of reviews* (upload a CSV and get a summary per aspect).

```bash
MODEL_DIR=outputs/final_pipeline_roberta_both/seed_42 \
LUXURY_SUMMARY=outputs/luxury/analysis/luxury_aspect_summary.csv \
streamlit run app.py
```

Section 16 of the training notebook starts the demo directly from Colab, with a temporary public link.

The online version runs [`deploy/streamlit_app.py`](deploy/streamlit_app.py) with [`deploy/requirements.txt`](deploy/requirements.txt): it downloads the final model from the public Hugging Face repository [`guschingedgar/absa-luxury-roberta`](https://huggingface.co/guschingedgar/absa-luxury-roberta) (uploaded by section 17 of the training notebook), then starts `app.py`.

## Docker

The image contains the app and its dependencies (CPU-only PyTorch). The trained model folder is mounted when the container starts, so the image stays small.

```bash
docker build -t absa-demo .
docker run -p 8501:8501 -v /path/to/final_pipeline_roberta_both/seed_42:/app/model absa-demo
```

Then open http://localhost:8501. A GitHub Actions check ([`.github/workflows/docker.yml`](.github/workflows/docker.yml)) builds the image, runs the tests inside it and starts the app after every push.

## Project Structure

```
├── data/
│   ├── scripts/download_semeval14.py   # downloads and checks SemEval-2014
│   ├── raw/, processed/                # created by the scripts (not committed)
│   ├── luxury/annotation.csv           # 118 labelled premium fashion sentences
│   └── errors/errors_reviewed.csv      # the 142 analysed errors
├── models/
│   ├── baseline.py                     # pipeline: aspect extractor + sentiment classifier
│   ├── advanced.py                     # joint multi-task model
│   └── utils.py                        # seeds, device, parameter count
├── src/
│   ├── preprocessing.py                # XML → words, BIO tags, aspect pairs
│   ├── data.py                         # word → sub-word label alignment, datasets
│   ├── training.py                     # trains and evaluates one configuration
│   ├── run_experiments.py              # all experiments × all seeds, resumable
│   ├── evaluation.py                   # extraction F1, sentiment scores, end-to-end F1
│   ├── results.py                      # mean ± std tables, paired t-tests, tuning table
│   ├── baselines.py                    # dictionary baseline
│   ├── luxury.py                       # premium fashion data, evaluation, per-aspect summary
│   ├── error_analysis.py               # error export and first categories
│   └── inference.py                    # predictor used by the demo
├── notebooks/
│   ├── exploration.ipynb               # a first look at the data
│   ├── train_colab.ipynb               # trains every model on a GPU
│   └── analysis.ipynb                  # every result of the report, recomputed
├── configs/                            # default settings, one file per experiment, final model, tuning
├── results/                            # scores of every trained model and of the fashion test
├── tests/                              # 47 unit tests
├── docs/                               # plan, annotation guidelines, baseline scores
├── report/                             # LaTeX source of the report
├── deploy/                             # entry point and packages for the online demo
├── app.py                              # Streamlit demo
├── Dockerfile
├── requirements.txt
└── report.pdf                          # technical report
```

## Future Work

- **Fashion data.** A few hundred labelled fashion sentences, or further pre-training on fashion reviews, should fix most extraction errors, starting with product names tagged as aspects.
- **Span boundaries.** Span-based extraction and a metric that accepts overlapping spans would reduce boundary errors and measure them more fairly.
- **A stronger fashion test.** A larger test set labelled by two people, with an agreement score, would make the out-of-domain results conclusive.
- **The joint model.** Tuning the weight λ between its two losses could close part of its gap with the pipeline while keeping its advantage in size and speed.

## References

The report cites 17 papers; the main ones are:

- M. Pontiki et al. 2014. SemEval-2014 Task 4: Aspect Based Sentiment Analysis. *SemEval 2014*.
- J. Devlin et al. 2019. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT 2019*.
- Y. Liu et al. 2019. RoBERTa: A Robustly Optimized BERT Pretraining Approach. *arXiv:1907.11692*.
- C. Sun, L. Huang and X. Qiu. 2019. Utilizing BERT for Aspect-Based Sentiment Analysis via Constructing Auxiliary Sentence. *NAACL-HLT 2019*.
- M. Hu et al. 2019. Open-Domain Targeted Sentiment Analysis via Span-Based Extraction and Classification. *ACL 2019*.
- Y. Hou et al. 2024. Bridging Language and Items for Retrieval and Recommendation. *arXiv:2403.03952*.
- R. Dror et al. 2018. The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing. *ACL 2018*.
