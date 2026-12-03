# Project plan — 3 weeks, solo

The report is written incrementally, one section per week.

## Week 1 — Data and pipeline baseline
- [x] Repo structure matching the brief
- [x] Download SemEval-2014 with checksums
- [x] Preprocessing: XML → tokens + BIO tags + aspect pairs (with tests)
- [x] Metrics: extraction F1, sentiment accuracy/macro-F1, pair F1 (with tests)
- [x] Run `notebooks/exploration.ipynb` (saved with its outputs)
- [x] Write `AspectExtractor` (models/baseline.py) + sub-word label alignment (src/data.py)
- [x] Write `AspectSentimentClassifier`
- [x] Write the training loop (src/training.py) + Colab notebook
- [x] Run notebooks/train_colab.ipynb on Colab → first real F1 scores on laptops
- [x] Un-skip the forward-pass tests in tests/test_model.py
- [ ] Report: Introduction + Methodology (dataset, preprocessing)

## Week 2 — Joint model, ablations, error analysis
- [x] Write `JointABSA` (models/advanced.py)
- [x] Experiment configs, runner (resumable) and results/significance helpers
- [x] Run notebook section 10 (all experiments, 25 runs on Colab)
- [x] Simple non-neural baseline: dictionary + majority sentiment (src/baselines.py)
- [ ] Learning-rate search 2e-5 / 3e-5 / 5e-5, 3 seeds, selected on validation (configs/tuning)
- [x] Ablation 1: pipeline vs joint
- [x] Ablation 2: encoder (BERT vs RoBERTa)
- [x] Ablation 3: training domain (laptops / restaurants / both → test on each)
- [x] 5 seeds per setting, mean ± std, significance tests (sections 11–12)
- [x] Error analysis script (src/error_analysis.py): split wrong sentences into individual errors, draft categories
- [x] 142 errors exported (45 laptops, 45 restaurants, 52 premium fashion); rule-based draft, second pass by an LLM (51 changed, with reasons): data/errors/errors_reviewed.csv, docs/error_analysis/
- [x] Author checked the 51 changed categories (agreed with all 51)
- [ ] Report: Related Work (10+ papers), Experiments, Error Analysis

## Week 3 — Luxury reviews, demo, delivery
- [x] Final model config (RoBERTa, laptops + restaurants): configs/final.yaml
- [x] Predictor (src/inference.py) and premium fashion pipeline (src/luxury.py): Amazon Reviews 2023, Amazon_Fashion, products ≥ $150
- [x] Run `src.luxury prepare` on Colab (1,924 products, 3,000 reviews, 10,434 sentences, median price $199.95); 118 labelled sentences
- [x] Run `src.luxury evaluate` and `src.luxury analyze` with the final model
- [x] Streamlit demo: 5 tabs (read a review, under the hood, experiments, premium fashion, analyse a file), reviewed at desktop and phone width, tested with AppTest
- [x] Docker build tested (GitHub Actions: build, tests inside the image, demo starts)
- [x] Report written in LaTeX (report/) → report.pdf
- [x] README final pass
- [ ] Record the 10–15 min video
- [ ] Send video + demo to the instructor

## Decisions log
- 2026-11-28 — Project 7 chosen, solo. Train/eval on SemEval-2014; luxury/fashion reviews for the out-of-domain demo.
- 2026-11-28 — `conflict` aspects removed (standard in the literature).
- 2026-11-28 — Joint model: sentiment from the mean of the span's piece vectors; trained on gold spans, predicts on found spans; best epoch chosen on validation end-to-end F1.
- 2026-11-28 — Out-of-domain data: Amazon Reviews 2023 (Hou et al., 2024), Amazon_Fashion category, products priced ≥ $150 as a proxy for premium fashion.
- 2026-11-28 — Ablations 2 and 3 run on the pipeline model.
- 2026-11-28 — Sub-word alignment: label the first piece of each word, -100 on the rest (standard choice).

## Results log
| Date | Run | Train | Test | Extraction F1 | Sentiment acc | End-to-end F1 | Notes |
|---|---|---|---|---:|---:|---:|---|
| 2026-11-28 | pipeline, bert-base, seed 42 | laptops | laptops | 0.7906 | 0.7539 | 0.6071 | 5 min on T4. Judge best at epoch 2, then overfits |
| 2026-11-28 | pipeline, bert-base, seed 42 | laptops | restaurants | 0.3386 | 0.7839 | 0.3070 | Extraction collapses out of domain, sentiment transfers well |

### All experiments, 5 seeds each (mean ± std), 2026-11-28

Test set: laptops
| Experiment | Extraction F1 | Sentiment acc | Sentiment macro-F1 | End-to-end F1 |
|---|---|---|---|---|
| pipeline_bert_laptops (baseline) | 0.7862 ± 0.0099 | 0.7677 ± 0.0114 | 0.7214 ± 0.0125 | 0.6144 ± 0.0072 |
| joint_bert_laptops | 0.7172 ± 0.0062 | 0.7690 ± 0.0093 | 0.7240 ± 0.0131 | 0.5751 ± 0.0060 |
| pipeline_roberta_laptops | 0.8327 ± 0.0056 | 0.8122 ± 0.0120 | 0.7755 ± 0.0186 | 0.6825 ± 0.0108 |
| pipeline_bert_restaurants | 0.3292 ± 0.0497 | 0.7627 ± 0.0071 | 0.7110 ± 0.0125 | 0.2678 ± 0.0389 |
| pipeline_bert_both | 0.7928 ± 0.0095 | 0.7777 ± 0.0144 | 0.7325 ± 0.0158 | 0.6224 ± 0.0162 |

Test set: restaurants
| Experiment | Extraction F1 | Sentiment acc | Sentiment macro-F1 | End-to-end F1 |
|---|---|---|---|---|
| pipeline_bert_laptops (baseline) | 0.3292 ± 0.0307 | 0.7959 ± 0.0071 | 0.6881 ± 0.0105 | 0.3016 ± 0.0288 |
| joint_bert_laptops | 0.3342 ± 0.0559 | 0.8037 ± 0.0098 | 0.6985 ± 0.0224 | 0.3155 ± 0.0548 |
| pipeline_roberta_laptops | 0.5520 ± 0.0242 | 0.8363 ± 0.0083 | 0.7294 ± 0.0254 | 0.5076 ± 0.0231 |
| pipeline_bert_restaurants | 0.8604 ± 0.0069 | 0.8368 ± 0.0064 | 0.7487 ± 0.0188 | 0.7294 ± 0.0126 |
| pipeline_bert_both | 0.8704 ± 0.0066 | 0.8529 ± 0.0067 | 0.7758 ± 0.0110 | 0.7502 ± 0.0058 |

Paired t-tests vs baseline (laptops test set, end-to-end F1): joint −0.039 (p = 0.001, worse);
RoBERTa +0.068 (p = 0.0006, better); both domains no significant difference on laptops.
Joint: extraction −0.069 (p = 0.0001), sentiment unchanged (p = 0.87).

### Final model (RoBERTa, laptops + restaurants, seed 42), 2026-11-28
| Test set | Extraction F1 | Sentiment acc | End-to-end F1 |
|---|---:|---:|---:|
| laptops | 0.8308 | 0.8229 | 0.6846 |
| restaurants | 0.8823 | 0.8759 | 0.7825 |

### Premium fashion test set (118 labelled sentences, 59 aspects), 2026-11-28
| Model | Extraction F1 | Sentiment acc | End-to-end F1 | Wrong aspects | of which product names |
|---|---:|---:|---:|---:|---:|
| Baseline: BERT, laptops only (seed 42) | 0.6875 | 0.8305 | 0.5781 | 25 | 3 |
| Final: RoBERTa, laptops + restaurants (seed 42) | 0.6351 | 0.9153 | 0.5946 | 42 | 11 |

Product names wrongly predicted as aspects by the final model: earrings ×6, dress ×2, ring ×2, bag ×1
(restaurant training labels food items as aspects → negative transfer to fashion).
Only 59 aspects: differences of a few points are within noise.
Analysis of all 10,434 sentences: 4,906 with at least one aspect, 1,883 distinct aspects.
Most positive: look (96% positive), fit (87%), quality (86%). Most negative: battery (25% positive),
band (32%), strap (37%). Product names (umbrella, dress, bag, watch) appear among predicted aspects.

### Simple baseline: dictionary of training aspects + majority sentiment (positive), 2026-11-29
| Trained on | Test set | Extraction F1 | Sentiment acc | End-to-end F1 |
|---|---|---:|---:|---:|
| laptops | laptops | 0.5556 | 0.5345 | 0.3468 |
| laptops | restaurants | 0.2232 | 0.6500 | 0.1586 |
| laptops | premium fashion | 0.5109 | 0.6441 | 0.3942 |
| laptops + restaurants | laptops | 0.5229 | 0.5345 | 0.3270 |
| laptops + restaurants | restaurants | 0.6094 | 0.6500 | 0.3986 |
| laptops + restaurants | premium fashion | 0.4605 | 0.6441 | 0.3553 |
