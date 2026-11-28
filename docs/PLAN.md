# Project plan — 3 weeks, solo

The report is written incrementally, one section per week.

## Week 1 — Data and pipeline baseline
- [x] Repo structure matching the brief
- [x] Download SemEval-2014 with checksums
- [x] Preprocessing: XML → tokens + BIO tags + aspect pairs (with tests)
- [x] Metrics: extraction F1, sentiment accuracy/macro-F1, pair F1 (with tests)
- [ ] Run `notebooks/exploration.ipynb`, write down observations
- [x] Write `AspectExtractor` (models/baseline.py) + sub-word label alignment (src/data.py)
- [x] Write `AspectSentimentClassifier`
- [x] Write the training loop (src/training.py) + Colab notebook
- [x] Run notebooks/train_colab.ipynb on Colab → first real F1 scores on laptops
- [x] Un-skip the forward-pass tests in tests/test_model.py
- [ ] Report: Introduction + Methodology (dataset, preprocessing)

## Week 2 — Joint model, ablations, error analysis
- [x] Write `JointABSA` (models/advanced.py)
- [x] Experiment configs, runner (resumable) and results/significance helpers
- [ ] Run notebook section 10 (all experiments, ~2–3 h on Colab)
- [ ] Ablation 1: pipeline vs joint
- [ ] Ablation 2: encoder (BERT vs RoBERTa / DeBERTa)
- [ ] Ablation 3: training domain (laptops / restaurants / both → test on each)
- [ ] 5 seeds per setting, mean ± std, significance tests (sections 11–12)
- [ ] Export errors, categorise 100+ of them (notebooks/analysis.ipynb)
- [ ] Report: Related Work (10+ papers), Experiments, Error Analysis

## Week 3 — Luxury reviews, demo, delivery
- [ ] Get luxury / fashion reviews, run the best model, aggregate per aspect
- [ ] Optional but strong: hand-label ~100 luxury sentences → out-of-domain F1
- [ ] Streamlit demo (checklist at the top of app.py)
- [ ] Docker build tested
- [ ] Report: Discussion, Conclusion, Abstract → export report.pdf
- [ ] README final pass
- [ ] Record the 10–15 min video
- [ ] Send video + demo to the instructor

## Decisions log
- 2026-11-28 — Project 7 chosen, solo. Train/eval on SemEval-2014; luxury/fashion reviews for the out-of-domain demo.
- 2026-11-28 — `conflict` aspects removed (standard in the literature).
- 2026-11-28 — Joint model: sentiment from the mean of the span's piece vectors; trained on gold spans, predicts on found spans; best epoch chosen on validation end-to-end F1.
- 2026-11-28 — Ablations 2 and 3 run on the pipeline model.
- 2026-11-28 — Sub-word alignment: label the first piece of each word, -100 on the rest (standard choice).

## Results log
| Date | Run | Train | Test | Extraction F1 | Sentiment acc | End-to-end F1 | Notes |
|---|---|---|---|---:|---:|---:|---|
| 2026-11-28 | pipeline, bert-base, seed 42 | laptops | laptops | 0.7906 | 0.7539 | 0.6071 | 5 min on T4. Judge best at epoch 2, then overfits |
| 2026-11-28 | pipeline, bert-base, seed 42 | laptops | restaurants | 0.3386 | 0.7839 | 0.3070 | Extraction collapses out of domain, sentiment transfers well |
