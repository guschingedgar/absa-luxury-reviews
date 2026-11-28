# Annotation guidelines — premium fashion sentences

Adapted from the SemEval-2014 Task 4 guidelines (Pontiki et al., 2014), so the
luxury test set follows the same rules as the training data.

## What to write

One row per sentence. In the `aspects` column, list every aspect term with its
polarity, separated by semicolons:

```
leather=positive; stitching=negative
```

Leave the cell empty if the sentence has no aspect term.

## What counts as an aspect term

An aspect term is a word or phrase **written in the sentence** that names a part,
feature or attribute of the product (or of the service around it) **that the
reviewer gives an opinion about**.

| Sentence | aspects |
|---|---|
| The leather is soft but the zipper broke. | `leather=positive; zipper=negative` |
| The watch face is huge. | `watch face=neutral` |
| Shipping took three weeks. | `Shipping=negative` |
| I bought it for my wife's birthday. | *(empty: no opinion on a feature)* |
| Love it! | *(empty: no feature named)* |
| It looks cheap. | *(empty: "it" is the whole product, not a feature)* |

## Rules

1. **Copy the words exactly** as they appear in the sentence (case does not matter).
   The script finds them in the sentence, so a typo makes it fail.
2. **Keep the full phrase**, nothing more: `battery life`, not `battery`; `leather strap`,
   not `the leather strap`. Leave out articles and possessives (`the`, `my`, `its`).
3. **Not the product itself**: words that mean the whole item (`it`, `this bag`,
   `the watch`, the brand name) are not aspects, unless a specific part is meant.
4. **Polarity** is the reviewer's opinion about that aspect:
   - `positive`, `negative`, or `neutral` (mentioned with no clear opinion, or a fact
     like "the strap is 20 mm").
   - If one aspect gets both a positive and a negative opinion, pick the dominant one.
5. **Implicit aspects** (an opinion about a feature that is not named, e.g. "it's heavy"
   about weight) are **not** labelled, as in SemEval. They are discussed in the report as
   a known limitation.
6. If an aspect appears twice in the sentence, write it once.

## How the luxury test set was built

- Source: 120 sentences sampled by `python -m src.luxury prepare` (seed 42) from premium
  fashion reviews (Amazon Reviews 2023, Amazon_Fashion, products ≥ $150), one sentence per review.
- Pre-annotation: an LLM drafted labels following these guidelines and flagged 24 debatable cases.
- Review: the author reviewed the draft, removed 2 non-English (Spanish) sentences and
  corrected 1 inconsistent label ("Beautiful and very good quality." → `quality=positive`,
  to match the other "quality" sentences).
- Result: 118 sentences, 46 with at least one aspect, 59 aspects
  (`data/luxury/annotation.csv`).
