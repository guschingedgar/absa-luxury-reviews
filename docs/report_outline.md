# Technical report outline (5–10 pages + references)

Required sections from the brief, with what to put in each.

1. **Abstract** (150–200 words) — written last.
2. **Introduction** — why overall sentiment isn't enough; the 3 research questions:
   - RQ1: Does a joint model beat a pipeline, especially on multi-aspect sentences?
   - RQ2: How much do the encoder and the training domain matter?
   - RQ3: How well does a model trained on laptops/restaurants transfer to luxury reviews?
3. **Related Work** (≥10 papers). Starting list to read and cite:
   - Pontiki et al. 2014 (SemEval-2014 Task 4), 2015, 2016 (follow-up tasks)
   - Devlin et al. 2019 (BERT); Liu et al. 2019 (RoBERTa)
   - Sun et al. 2019 (BERT sentence-pair for ABSA)
   - Xu et al. 2019 (BERT post-training for review reading comprehension)
   - Li et al. 2019 (unified/joint E2E-ABSA with BERT)
   - Hu et al. 2019 (span-based extract-then-classify)
   - Zhang et al. 2019 (graph convolution over dependency trees for ABSA)
   - Zhang et al. 2022 (survey on aspect-based sentiment analysis)
   - *(verify every reference on Google Scholar before citing)*
4. **Methodology** — data + preprocessing, the two architectures, training procedure, implementation details.
5. **Experiments** — setup, baselines, 3 ablations, results with significance tests.
6. **Error Analysis** (≥2 pages) — 100+ errors, categories with counts (quantitative) and examples (qualitative). Categories in notebooks/analysis.ipynb.
7. **Discussion** — insights, limitations, ethics (e.g. using customer reviews, bias across product types).
8. **Conclusion and Future Work.**
