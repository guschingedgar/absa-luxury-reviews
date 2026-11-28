"""Streamlit demo: find what customers talk about, and how they feel about each thing.

Run:
    streamlit run app.py
    MODEL_DIR=path/to/run_folder LUXURY_SUMMARY=path/to/luxury_aspect_summary.csv streamlit run app.py

Four tabs:
1. Analyse a review  - type or paste text, see each aspect highlighted with its sentiment.
2. Analyse a file    - upload a CSV of reviews, get an opinion summary per aspect.
3. Premium fashion   - results of the model on 10,434 premium fashion review sentences.
4. About the model   - architecture, size and test scores.
"""

from __future__ import annotations

import html
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "outputs/final_pipeline_roberta_both/seed_42"))
LUXURY_SUMMARY = Path(os.environ.get("LUXURY_SUMMARY", "outputs/luxury/luxury_aspect_summary.csv"))

MAX_CHARACTERS = 2000  # longer texts are refused (the model reads at most 128 pieces per sentence anyway)
MAX_FILE_ROWS = 2000  # keeps a file analysis under a few minutes on a CPU

# Colours checked for colourblind safety: blue = positive, red = negative, grey = neutral
COLORS = {"positive": "#257de0", "negative": "#ec4647", "neutral": "#9c9c9c"}
SYMBOLS = {"positive": "+", "negative": "−", "neutral": "○"}

EXAMPLES = {
    "Watch (two opinions)": "The dial is stunning but the strap started peeling after a month.",
    "Handbag (sarcasm)": "Ladies, if you want supple leather and comfortable straps, this is not the bag for you.",
    "Laptop": "The screen is amazing but the battery dies in two hours.",
    "Restaurant": "Great pasta, terrible service.",
    "Negation": "The price is not bad at all.",
    "Implicit aspect (a known limit)": "It died after two hours of use.",
}


# ---------------------------------------------------------------- model loading


@st.cache_resource(show_spinner="Loading the model (first time only)...")
def load_predictor():
    """Load the trained model once and keep it in memory between interactions."""
    from src.inference import ABSAPredictor

    return ABSAPredictor.from_checkpoint(MODEL_DIR)


def model_metrics() -> dict | None:
    """Scores saved by the training run, if available."""
    path = MODEL_DIR / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ---------------------------------------------------------------- display helpers


def highlight(text: str, aspects: list[dict]) -> str:
    """Return the text as HTML, with each aspect underlined in its sentiment colour.

    A small label (+, −, ○ and the confidence) follows each aspect, so the
    sentiment is readable without relying on colour alone.
    """
    parts, position = [], 0
    for aspect in sorted(aspects, key=lambda a: a["start"]):
        color = COLORS[aspect["sentiment"]]
        parts.append(html.escape(text[position : aspect["start"]]))
        parts.append(
            f'<span style="border-bottom: 3px solid {color}; background: {color}22; '
            f'padding: 1px 3px; border-radius: 4px;" '
            f'title="{aspect["sentiment"]} ({aspect["confidence"]:.0%})">'
            f'{html.escape(aspect["aspect"])}'
            f'<sup style="color: inherit; font-size: 0.7em; margin-left: 2px;">'
            f'{SYMBOLS[aspect["sentiment"]]} {aspect["confidence"]:.0%}</sup></span>'
        )
        position = aspect["end"]
    parts.append(html.escape(text[position:]))
    return f'<div style="font-size: 1.25em; line-height: 2.2;">{"".join(parts)}</div>'


def opinion_chart(summary: pd.DataFrame, title: str) -> go.Figure:
    """Horizontal stacked bars: how many positive / neutral / negative opinions per aspect."""
    data = summary.iloc[::-1]  # most mentioned aspect at the top
    figure = go.Figure()
    for sentiment in ["positive", "neutral", "negative"]:
        figure.add_trace(go.Bar(
            y=data["aspect"], x=data[sentiment], name=sentiment, orientation="h",
            marker={"color": COLORS[sentiment], "line": {"color": "white", "width": 2}},
            hovertemplate="%{y}: %{x} " + sentiment + "<extra></extra>",
        ))
    figure.update_layout(
        title=title, barmode="stack", height=max(320, 26 * len(data) + 120),
        legend={"orientation": "h", "y": 1.08, "x": 0}, margin={"l": 10, "r": 10, "t": 70, "b": 10},
        xaxis={"title": "number of opinions", "gridcolor": "#eeeeee"}, plot_bgcolor="white",
    )
    return figure


def summarise(predictions: list[list[dict]]) -> pd.DataFrame:
    """Count positive / negative / neutral opinions per aspect (lowercased, simple singular)."""
    from src.luxury import normalize_aspect

    counts = defaultdict(Counter)
    for aspects in predictions:
        for aspect in aspects:
            counts[normalize_aspect(aspect["aspect"])][aspect["sentiment"]] += 1
    rows = [{"aspect": name, "mentions": sum(c.values()), "positive": c["positive"],
             "negative": c["negative"], "neutral": c["neutral"],
             "share_positive": round(c["positive"] / sum(c.values()), 3)} for name, c in counts.items()]
    return pd.DataFrame(rows, columns=["aspect", "mentions", "positive", "negative", "neutral", "share_positive"]
                        ).sort_values("mentions", ascending=False)


# ---------------------------------------------------------------- page


st.set_page_config(page_title="Aspect-Based Sentiment Analysis", layout="wide")
st.title("Aspect-Based Sentiment Analysis")
st.caption("Find what customers talk about in a review, and how they feel about each thing.")

if not (MODEL_DIR / "extractor.pt").exists():
    st.error(f"No trained model found in `{MODEL_DIR}`. Set the MODEL_DIR environment variable "
             "to a run folder created with `python -m src.training --save-model`.")
    st.stop()

predictor = load_predictor()
review_tab, file_tab, luxury_tab, about_tab = st.tabs(
    ["Analyse a review", "Analyse a file", "Premium fashion insights", "About the model"]
)

# --- Tab 1: one review
with review_tab:
    choice = st.selectbox("Start from an example, or write your own below", ["(write your own)", *EXAMPLES])
    text = st.text_area("Review (English)", value=EXAMPLES.get(choice, ""), height=110,
                        placeholder="e.g. The leather is gorgeous but the stitching came apart.")

    if st.button("Analyse", type="primary"):
        if not text.strip():
            st.warning("Please write a review first.")
        elif len(text) > MAX_CHARACTERS:
            st.warning(f"This text has {len(text)} characters. Please keep it under {MAX_CHARACTERS}.")
        else:
            from src.luxury import split_sentences

            started = time.perf_counter()
            # Analyse sentence by sentence, as in training, then shift offsets back to the full text
            aspects, offset = [], 0
            for sentence in split_sentences(text):
                start = text.find(sentence, offset)
                for aspect in predictor.predict(sentence):
                    aspects.append({**aspect, "start": aspect["start"] + start, "end": aspect["end"] + start})
                offset = start + len(sentence)
            elapsed_ms = (time.perf_counter() - started) * 1000

            st.markdown(highlight(text, aspects), unsafe_allow_html=True)
            st.caption("Legend: + positive · − negative · ○ neutral, with the model's confidence. "
                       "Hover an aspect for details.")
            if aspects:
                st.dataframe(pd.DataFrame(aspects)[["aspect", "sentiment", "confidence"]],
                             hide_index=True, use_container_width=True)
            else:
                st.info("No aspect found. The model only detects aspects that are written explicitly "
                        "(e.g. 'the battery'), not implicit ones (e.g. 'it died quickly').")
            size = predictor.model_size()
            col1, col2 = st.columns(2)
            col1.metric("Inference time", f"{elapsed_ms:.0f} ms")
            col2.metric("Model size", f"{(size['extractor'] + size['classifier']) / 1e6:.0f} M parameters")

# --- Tab 2: a file of reviews
with file_tab:
    st.write(f"Upload a CSV file with one review per row (column named `text`, or the first column). "
             f"Up to {MAX_FILE_ROWS} rows.")
    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded)
        except Exception as error:  # a broken file should show a message, not crash the app
            st.error(f"Could not read this file as CSV: {error}")
            frame = None
        if frame is not None and frame.empty:
            st.error("The file is empty.")
        elif frame is not None:
            column = "text" if "text" in frame.columns else frame.columns[0]
            reviews = frame[column].dropna().astype(str).head(MAX_FILE_ROWS).tolist()
            from src.luxury import clean_text, split_sentences

            sentences = [s for review in reviews for s in split_sentences(clean_text(review))]
            with st.spinner(f"Analysing {len(sentences)} sentences from {len(reviews)} reviews..."):
                started = time.perf_counter()
                predictions = predictor.predict_many(sentences)
                elapsed = time.perf_counter() - started
            summary = summarise(predictions)
            st.success(f"{len(sentences)} sentences analysed in {elapsed:.1f} s. "
                       f"{len(summary)} distinct aspects found.")
            if not summary.empty:
                st.plotly_chart(opinion_chart(summary.head(15), "Most discussed aspects"), use_container_width=True)
                st.dataframe(summary, hide_index=True, use_container_width=True)
                st.download_button("Download the summary (CSV)", summary.to_csv(index=False),
                                   file_name="aspect_summary.csv", mime="text/csv")

# --- Tab 3: premium fashion results
with luxury_tab:
    st.write("The final model was run on **10,434 sentences** from 3,000 premium fashion reviews "
             "(Amazon Reviews 2023, *Amazon Fashion* category, products priced $150 or more: "
             "mostly watches, jewellery and handbags).")
    if not LUXURY_SUMMARY.exists():
        st.info(f"Summary file not found (`{LUXURY_SUMMARY}`). Run `python -m src.luxury analyze` "
                "and set the LUXURY_SUMMARY environment variable.")
    else:
        summary = pd.read_csv(LUXURY_SUMMARY)
        min_mentions = st.slider("Only aspects mentioned at least this many times", 5, 100, 30)
        shown = summary[summary["mentions"] >= min_mentions]
        st.plotly_chart(opinion_chart(shown.head(25), "What customers talk about in premium fashion"),
                        use_container_width=True)
        loved = shown.sort_values("share_positive", ascending=False).head(5)
        disliked = shown.sort_values("share_positive").head(5)
        col1, col2 = st.columns(2)
        col1.subheader("Most praised")
        col1.dataframe(loved[["aspect", "mentions", "share_positive"]], hide_index=True, use_container_width=True)
        col2.subheader("Most criticised")
        col2.dataframe(disliked[["aspect", "mentions", "share_positive"]], hide_index=True, use_container_width=True)
        st.caption("Note: product names (dress, bag, watch) sometimes appear as aspects. This is a known error "
                   "of the model, learned from restaurant reviews where food items are aspects.")

# --- Tab 4: about the model
with about_tab:
    size = predictor.model_size()
    st.markdown(
        "**Architecture: a two-stage pipeline.**\n\n"
        "1. *Aspect extractor*: RoBERTa-base + a linear layer that labels every word "
        "O / B-ASP / I-ASP (finds the aspect terms).\n"
        "2. *Sentiment classifier*: RoBERTa-base reading the pair (sentence, aspect) and predicting "
        "positive / negative / neutral.\n\n"
        "Trained on SemEval-2014 Task 4 (laptop and restaurant reviews)."
    )
    st.write(f"Parameters: extractor {size['extractor'] / 1e6:.0f} M · classifier {size['classifier'] / 1e6:.0f} M · "
             f"device: {predictor.device}")
    metrics = model_metrics()
    if metrics:
        rows = [{"test set": domain, "extraction F1": s["extraction"]["f1"],
                 "sentiment accuracy": s["sentiment"]["accuracy"], "end-to-end F1": s["end_to_end"]["f1"]}
                for domain, s in metrics["test"].items()]
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, use_container_width=True)
