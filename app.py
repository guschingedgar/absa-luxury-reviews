"""Streamlit demo: the model reads a review like an editor, with a highlighter and margin notes.

Run:
    MODEL_DIR=path/to/run_folder LUXURY_SUMMARY=path/to/luxury_aspect_summary.csv streamlit run app.py

Tabs:
1. Read a review       - aspects highlighted in the text, with a verdict for each one.
2. Under the hood      - the same sentence word by word (B / I / O tags), then the judge's probabilities.
3. Experiments         - results of the ablations and the domain-shift story.
4. Premium fashion     - what 10,434 premium fashion review sentences say, aspect by aspect.
5. Analyse a file      - upload a CSV of reviews (or try the sample) and get the same aspect summary.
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
from plotly.subplots import make_subplots
import streamlit as st

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "outputs/final_pipeline_roberta_both/seed_42"))
LUXURY_SUMMARY = Path(os.environ.get("LUXURY_SUMMARY", "outputs/luxury/luxury_aspect_summary.csv"))
RESULTS_FILE = Path(__file__).parent / "docs" / "results.json"
SAMPLE_REVIEWS = Path(os.environ.get("SAMPLE_REVIEWS", str(MODEL_DIR / "sample_reviews.csv")))

MAX_CHARACTERS = 2000  # longer texts are refused
MAX_FILE_ROWS = 2000  # keeps a file analysis under a few minutes on a CPU

# Design tokens: lilac paper, aubergine ink. Sentiment colours checked for colourblind safety.
INK, INK_SOFT, RULE, PAPER = "#23173A", "#6E6488", "#DCD8EA", "#F4F3FA"
COLORS = {"positive": "#257de0", "negative": "#ec4647", "neutral": "#9c9c9c"}
SYMBOLS = {"positive": "+", "negative": "−", "neutral": "~"}
SERIES = {"highlighter": "#6a4ce2", "judge": "#f47230"}  # the two stages, in the experiments chart

EXAMPLES = {
    "A watch": "The dial is stunning but the strap started peeling after a month.",
    "A handbag": "The leather is buttery soft, although the zipper feels cheap for the price.",
    "Sarcasm": "If you want supple leather and comfortable straps, this is not the bag for you.",
    "A laptop": "The screen is amazing but the battery dies in two hours.",
    "A restaurant": "Great pasta, terrible service.",
    "Hidden aspect": "It died after two hours of use.",
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300..700&family=Instrument+Sans:wght@400;500;600&family=Caveat:wght@500;700&display=swap');

/* Text only: Streamlit's icons use their own font and must keep it */
html, body, p, li, label, input, textarea, button p, [data-baseweb="tab"] p {{ font-family: 'Instrument Sans', sans-serif; }}
h1, h2, h3 {{ font-family: 'Fraunces', serif !important; color: {INK}; letter-spacing: -0.01em; }}
#MainMenu, footer, header [data-testid="stToolbar"] {{ visibility: hidden; }}
.block-container {{ max-width: 1100px; padding-top: 2.5rem; }}

.masthead h1 {{ font-size: 3.2rem; font-weight: 400; line-height: 1.05; margin: 0 0 .4rem; }}
.masthead {{ margin-bottom: 1.6rem; }}
.masthead p {{ color: {INK_SOFT}; font-size: 1.1rem; max-width: 60ch; margin: 0; }}
button[data-baseweb="tab"] p {{ font-size: 1.02rem; }}
h3 {{ font-weight: 500 !important; }}

.review {{ font-family: 'Fraunces', serif; font-weight: 340; font-size: 1.6rem; line-height: 2.25;
          color: {INK}; margin: .2rem 0 .6rem; }}
.review.small {{ font-size: 1.35rem; line-height: 2.1; }}
mark.asp {{ background: linear-gradient(to bottom, transparent 38%, var(--tint) 38%, var(--tint) 92%, transparent 92%);
           color: inherit; padding: 0 .1em; border-radius: .15em; }}
.note {{ font-family: 'Caveat', cursive; font-weight: 700; font-size: .72em; color: var(--solid);
        position: relative; top: -.85em; margin-left: .12em; white-space: nowrap; }}

.verdicts {{ display: grid; grid-template-columns: max-content max-content 1fr max-content;
            gap: .55rem 1.1rem; align-items: center; margin: .8rem 0 1rem; }}
.verdicts .aspect {{ font-family: 'Fraunces', serif; font-size: 1.15rem; }}
.verdicts .feeling {{ color: {INK_SOFT}; }}
.meter {{ height: 6px; background: {RULE}; border-radius: 3px; overflow: hidden; }}
.meter > span {{ display: block; height: 100%; border-radius: 3px; }}
.verdicts .pct {{ font-variant-numeric: tabular-nums; color: {INK_SOFT}; }}

.quiet {{ color: {INK_SOFT}; font-size: .92rem; }}
.chips {{ display: flex; flex-wrap: wrap; gap: .45rem; margin: .6rem 0 1.2rem; }}
.chip {{ display: flex; flex-direction: column; align-items: center; min-width: 2.2rem;
        padding: .35rem .6rem .25rem; border: 1px solid {RULE}; border-radius: 9px; background: white; }}
.chip .w {{ font-family: 'Fraunces', serif; font-size: 1.1rem; }}
.chip .t {{ font-size: .72rem; color: {INK_SOFT}; margin-top: .1rem; }}
.chip.on {{ border-color: var(--solid); background: var(--tint); }}
.chip.on .t {{ color: var(--solid); font-weight: 600; }}

.pair {{ font-family: 'Fraunces', serif; font-size: 1.05rem; background: white; border: 1px solid {RULE};
        border-radius: 9px; padding: .6rem .8rem; margin: .4rem 0 .5rem; }}
.pair .sep {{ color: {INK_SOFT}; font-family: 'Instrument Sans', sans-serif; font-size: .8rem; }}
.probs {{ display: grid; grid-template-columns: 6rem 1fr 3.2rem; gap: .3rem .8rem; align-items: center;
         max-width: 520px; margin-bottom: 1.4rem; }}

.lists {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2rem; margin: .5rem 0 1.8rem; }}
.lists h3 {{ font-size: 1.3rem; margin: 0 0 .4rem; }}
.lists ol {{ margin: 0; padding-left: 1.2rem; }}
.lists li {{ font-family: 'Fraunces', serif; font-size: 1.1rem; margin: .2rem 0; }}
.lists li span {{ font-family: 'Instrument Sans', sans-serif; color: {INK_SOFT}; font-size: .9rem; }}
.figures {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); border-top: 1px solid {RULE};
           border-bottom: 1px solid {RULE}; margin: 0 0 2rem; }}
.figures > div {{ padding: .9rem 1rem .8rem 0; }}
.figures > div + div {{ border-left: 1px solid {RULE}; padding-left: 1rem; }}
.figures .n {{ font-family: 'Fraunces', serif; font-size: 2.1rem; line-height: 1.1; color: {INK}; }}
.figures .l {{ color: {INK_SOFT}; font-size: .9rem; }}
.footer {{ border-top: 1px solid {RULE}; margin-top: 3rem; padding-top: .8rem; color: {INK_SOFT}; font-size: .85rem; }}
@media (max-width: 640px) {{ .figures .n {{ font-size: 1.5rem; }} .lists {{ grid-template-columns: 1fr; }} }}
.callout {{ border-left: 3px solid {INK}; padding: .2rem 0 .2rem 1rem; color: {INK}; margin: 1.2rem 0; max-width: 70ch; }}
</style>
"""


# ---------------------------------------------------------------- model and data


@st.cache_resource(show_spinner="Loading the model (first time only)...")
def load_predictor():
    """Load the trained model once and keep it in memory between interactions."""
    from src.inference import ABSAPredictor

    return ABSAPredictor.from_checkpoint(MODEL_DIR)


@st.cache_data
def load_results() -> dict | None:
    """Experiment results summarised in docs/results.json."""
    return json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.exists() else None


def analyse(predictor, text: str) -> list[dict]:
    """Run both stages on every sentence of a text (as in training) and return all the parts."""
    from src.luxury import split_sentences

    parts, offset = [], 0
    for sentence in split_sentences(text):
        start = text.find(sentence, offset)
        parts.append({"sentence": sentence, "start": start, **predictor.explain(sentence)})
        offset = start + len(sentence)
    return parts


def all_aspects(parts: list[dict]) -> list[dict]:
    """Aspects of every sentence, with character offsets in the full text."""
    return [{**a, "start": a["start"] + p["start"], "end": a["end"] + p["start"]} for p in parts for a in p["aspects"]]


# ---------------------------------------------------------------- HTML helpers


def tint(color: str) -> str:
    """The same colour, transparent, for highlighter strokes and chip backgrounds."""
    return color + "55"


def annotated(text: str, aspects: list[dict], small: bool = False) -> str:
    """The text with a highlighter stroke on each aspect and a margin note (+97%) after it."""
    parts, position = [], 0
    for a in sorted(aspects, key=lambda a: a["start"]):
        color = COLORS[a["sentiment"]]
        parts.append(html.escape(text[position : a["start"]]))
        parts.append(
            f'<mark class="asp" style="--tint:{tint(color)}" title="{a["sentiment"]}, {a["confidence"]:.0%} sure">'
            f'{html.escape(a["aspect"])}</mark>'
            f'<span class="note" style="--solid:{color}">{SYMBOLS[a["sentiment"]]}{a["confidence"]:.0%}</span>'
        )
        position = a["end"]
    parts.append(html.escape(text[position:]))
    return f'<div class="review{" small" if small else ""}">{"".join(parts)}</div>'


def verdicts(aspects: list[dict]) -> str:
    """One line per aspect: name, feeling, confidence bar, percentage."""
    rows = []
    for a in aspects:
        color = COLORS[a["sentiment"]]
        rows.append(
            f'<div class="aspect">{html.escape(a["aspect"])}</div>'
            f'<div class="feeling">{SYMBOLS[a["sentiment"]]} {a["sentiment"]}</div>'
            f'<div class="meter"><span style="width:{a["confidence"]:.0%}; background:{color}"></span></div>'
            f'<div class="pct">{a["confidence"]:.0%}</div>'
        )
    return f'<div class="verdicts">{"".join(rows)}</div>'


def word_chips(words: list[str], tags: list[str], aspects: list[dict]) -> str:
    """Each word with the B / I / O tag the highlighter gave it, coloured by its aspect's sentiment."""
    from src.evaluation import bio_to_spans

    color_of = {}
    for (start, end), aspect in zip(bio_to_spans(tags), aspects):
        for i in range(start, end):
            color_of[i] = COLORS[aspect["sentiment"]]
    chips = []
    for i, (word, tag) in enumerate(zip(words, tags)):
        on = tag != "O"
        style = f' style="--solid:{color_of.get(i, INK)}; --tint:{tint(color_of.get(i, INK))}"' if on else ""
        chips.append(f'<div class="chip{" on" if on else ""}"{style}><span class="w">{html.escape(word)}</span>'
                     f'<span class="t">{tag.replace("-ASP", "")}</span></div>')
    return f'<div class="chips">{"".join(chips)}</div>'


def probability_bars(probabilities: dict) -> str:
    """The judge's three probabilities as bars."""
    rows = []
    for sentiment in ["positive", "negative", "neutral"]:
        p = probabilities[sentiment]
        rows.append(f'<div>{SYMBOLS[sentiment]} {sentiment}</div>'
                    f'<div class="meter"><span style="width:{p:.0%}; background:{COLORS[sentiment]}"></span></div>'
                    f'<div class="pct">{p:.0%}</div>')
    return f'<div class="probs">{"".join(rows)}</div>'


# ---------------------------------------------------------------- charts


def style(figure: go.Figure, height: int) -> go.Figure:
    """Shared chart look: transparent background, ink text, light grid."""
    figure.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Instrument Sans, sans-serif", "color": INK, "size": 13},
        margin={"l": 10, "r": 20, "t": 40, "b": 10}, hoverlabel={"bgcolor": "white"},
    )
    figure.update_xaxes(gridcolor=RULE, zerolinecolor=INK_SOFT)
    figure.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return figure


def opinion_chart(summary: pd.DataFrame) -> go.Figure:
    """Two-sided bars: negative opinions to the left, positive to the right, most loved at the top.

    The share of positive opinions is written at the end of each bar.
    """
    data = summary.sort_values("share_positive")
    figure = go.Figure()
    figure.add_bar(y=data["aspect"], x=-data["negative"], orientation="h", name="negative",
                   marker={"color": COLORS["negative"], "cornerradius": 4, "line": {"color": PAPER, "width": 1}},
                   customdata=data[["negative", "neutral", "mentions"]],
                   hovertemplate="%{y}: %{customdata[0]} negative, %{customdata[1]} neutral, "
                                 "%{customdata[2]} mentions<extra></extra>")
    figure.add_bar(y=data["aspect"], x=data["positive"], orientation="h", name="positive",
                   marker={"color": COLORS["positive"], "cornerradius": 4, "line": {"color": PAPER, "width": 1}},
                   text=[f"{share:.0%}" for share in data["share_positive"]], textposition="outside",
                   textfont={"color": INK_SOFT}, cliponaxis=False,
                   customdata=data[["share_positive", "mentions"]],
                   hovertemplate="%{y}: %{x} positive (%{customdata[0]:.0%} of %{customdata[1]})<extra></extra>")
    left, right = data["negative"].max() * 1.15, data["positive"].max() * 1.15
    step = max(10, int(round(right / 3, -1)))
    negative_tick = max(10, int(round(left * 0.7, -1)))
    ticks = [-negative_tick] + list(range(0, int(right) + 1, step))
    figure.update_layout(barmode="relative", bargap=0.3, legend={"orientation": "h", "y": 1.04, "x": 0})
    figure.update_xaxes(range=[-left, right], tickvals=ticks, ticktext=[str(abs(t)) for t in ticks],
                        title="number of opinions: negative to the left, positive to the right")
    figure.update_yaxes(tickfont={"family": "Fraunces, serif", "size": 15, "color": INK})
    return style(figure, max(380, 30 * len(data) + 140))


TEST_SETS = {"Laptop reviews": "laptops", "Restaurant reviews": "restaurants", "Premium fashion": "fashion"}


def experiment_rows(results: dict, test_set: str) -> list[dict]:
    """One row per model evaluated on a test set, with its scores and number of training runs."""
    rows = []
    if test_set == "fashion":
        base = results["fashion_baseline"]
        rows.append({"model": "Baseline: BERT, laptops", "runs": 1, **{k: base[k] for k in METRIC_NAMES}})
    for e in results["experiments"]:
        if test_set in e:
            rows.append({"model": e["label"], "runs": e["seeds"], "final": e["name"].startswith("final"),
                         **{k: e[test_set][k] for k in METRIC_NAMES}})
    return rows


METRIC_NAMES = {"extraction": "Highlighter F1", "sentiment": "Judge accuracy", "end_to_end": "End-to-end F1"}

# Short chart labels (the full names are in the "Show the numbers" table)
SHORT_NAMES = {
    "Baseline: BERT, laptops": "Baseline",
    "Joint model: BERT, laptops": "Joint model",
    "RoBERTa, laptops": "RoBERTa",
    "BERT, restaurants": "Restaurants only",
    "BERT, laptops + restaurants": "Both domains",
    "Final: RoBERTa, laptops + restaurants": "Final model",
}


def experiments_chart(rows: list[dict]) -> go.Figure:
    """End-to-end F1 per model on one test set; the final model in ink, the run count in the label."""
    labels = [SHORT_NAMES.get(r["model"], r["model"]) for r in rows]
    runs = [f'{r["runs"]} run{"s" if r["runs"] > 1 else ""}' for r in rows]
    values = [r["end_to_end"] for r in rows]
    colors = [INK if r.get("final") else "#B9B2D3" for r in rows]
    figure = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker={"color": colors, "cornerradius": 4},
        text=[f"{v:.2f}" for v in values], textposition="outside", cliponaxis=False,
        customdata=runs, hovertemplate="%{y}: %{x:.3f} (%{customdata})<extra></extra>",
    ))
    figure.update_xaxes(range=[0, 1], title="end-to-end F1 (0 to 1)")
    figure.update_yaxes(autorange="reversed", tickfont={"size": 13, "color": INK})
    return style(figure, 70 + 48 * len(rows))


def numbers_table(rows: list[dict]) -> pd.DataFrame:
    """The exact figures behind a chart, for reading or copying."""
    table = pd.DataFrame(rows).drop(columns=["final"], errors="ignore").rename(columns=METRIC_NAMES)
    return table.round(2)


def domain_chart(results: dict) -> go.Figure:
    """Final model: the highlighter drops on new domains, the judge holds."""
    final = next(e for e in results["experiments"] if e["name"].startswith("final"))
    domains = ["laptops", "restaurants", "fashion"]
    names = ["Laptops<br>(trained on)", "Restaurants<br>(trained on)", "Premium fashion<br>(never seen)"]
    figure = go.Figure()
    # Labels above the highlighter's points and below the judge's, so close values don't overlap
    for key, label, color, place in [("extraction", "highlighter (finds aspects)", SERIES["highlighter"], "top center"),
                                     ("sentiment", "judge (rates them)", SERIES["judge"], "bottom center")]:
        values = [final[d][key] for d in domains]
        figure.add_scatter(x=names, y=values, mode="lines+markers+text", name=label,
                           line={"color": color, "width": 2}, marker={"size": 10, "color": color,
                           "line": {"color": PAPER, "width": 2}}, text=[f"{v:.2f}" for v in values],
                           textposition=place, hovertemplate=label + ": %{y:.3f}<extra></extra>")
    figure.update_yaxes(range=[0.5, 1.0], gridcolor=RULE, title="score")
    figure.update_layout(legend={"orientation": "h", "y": 1.12, "x": 0})
    return style(figure, 360)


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
    columns = ["aspect", "mentions", "positive", "negative", "neutral", "share_positive"]
    return pd.DataFrame(rows, columns=columns).sort_values("mentions", ascending=False)


def ranked_lists(summary: pd.DataFrame) -> str:
    """Most praised and most criticised aspects, side by side."""
    def items(frame: pd.DataFrame) -> str:
        """One list item per aspect."""
        return "".join(f'<li>{html.escape(r.aspect)} <span>{r.share_positive:.0%} positive, '
                       f'{r.mentions} mention{"s" if r.mentions != 1 else ""}</span></li>' for r in frame.itertuples())
    praised = summary.sort_values("share_positive", ascending=False).head(5)
    criticised = summary.drop(praised.index).sort_values("share_positive").head(5)
    return (f'<div class="lists"><div><h3>Most praised</h3><ol>{items(praised)}</ol></div>'
            f'<div><h3>Most criticised</h3><ol>{items(criticised)}</ol></div></div>')


# ---------------------------------------------------------------- page


st.set_page_config(page_title="What did they really think?", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="masthead"><h1>What did they really think?</h1>'
            '<p>This model reads a customer review, marks the things it talks about, '
            'and judges how the customer feels about each one.</p></div>', unsafe_allow_html=True)

if not (MODEL_DIR / "extractor.pt").exists():
    st.error(f"No trained model in `{MODEL_DIR}`. Set MODEL_DIR to a run folder created with "
             "`python -m src.training --save-model`.")
    st.stop()

predictor = load_predictor()
results = load_results()

# Key results at a glance: the final model's end-to-end F1 on each test set
if results:
    final = next(e for e in results["experiments"] if e["name"].startswith("final"))
    figures = [("laptops", "Laptop reviews"), ("restaurants", "Restaurant reviews"),
               ("fashion", "Premium fashion, never seen in training")]
    cells = "".join(f'<div><div class="n">{final[key]["end_to_end"]:.2f}</div><div class="l">{label}</div></div>'
                    for key, label in figures)
    st.markdown(f'<div class="figures">{cells}</div>'
                f'<p class="quiet" style="margin-top:-1.5rem">End-to-end F1 of the final model: an aspect counts '
                f'only if both its words and its feeling are right (1 = perfect).</p>', unsafe_allow_html=True)

if "parts" not in st.session_state:
    st.session_state.review = EXAMPLES["A watch"]
    st.session_state.analysed_text = EXAMPLES["A watch"]
    st.session_state.parts = analyse(predictor, st.session_state.review)
    st.session_state.elapsed_ms = None


def use_example():
    """When an example is picked, put it in the text box."""
    if st.session_state.example:
        st.session_state.review = EXAMPLES[st.session_state.example]


review_tab, hood_tab, experiments_tab, fashion_tab, file_tab = st.tabs(
    ["Read a review", "Under the hood", "Experiments", "Premium fashion", "Analyse a file"]
)

# --- 1. One review: examples on top, input on the left, the model's reading on the right
with review_tab:
    st.pills("Try an example", list(EXAMPLES), key="example", on_change=use_example)
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.text_area("Or write your own review, in English", key="review", height=130)
        if st.button("Read it", type="primary"):
            text = st.session_state.review
            if not text.strip():
                st.warning("Write a review first, or pick an example.")
            elif len(text) > MAX_CHARACTERS:
                st.warning(f"This review has {len(text)} characters. Keep it under {MAX_CHARACTERS}.")
            else:
                started = time.perf_counter()
                st.session_state.parts = analyse(predictor, text)
                st.session_state.elapsed_ms = (time.perf_counter() - started) * 1000
                st.session_state.analysed_text = text
    with right:
        aspects = all_aspects(st.session_state.parts)
        st.markdown(annotated(st.session_state.analysed_text, aspects), unsafe_allow_html=True)
        if aspects:
            st.markdown(verdicts(aspects), unsafe_allow_html=True)
        else:
            st.markdown('<p class="callout">No aspect found. The model only marks things that are written '
                        'in the text ("the battery"), not hidden ones ("it died quickly").</p>',
                        unsafe_allow_html=True)
        size = predictor.model_size()
        speed = f"Read in {st.session_state.elapsed_ms:.0f} ms" if st.session_state.elapsed_ms else "Read"
        st.markdown(f'<p class="quiet">{speed} by two RoBERTa models with '
                    f'{(size["extractor"] + size["classifier"]) / 1e6:.0f} million parameters in total, '
                    f'running on {str(predictor.device).upper()}.</p>', unsafe_allow_html=True)

# --- 2. Under the hood
with hood_tab:
    st.markdown("### Stage 1: the highlighter")
    st.markdown('<p class="quiet">It tags every word: <b>B</b> begins an aspect, <b>I</b> continues it, '
                '<b>O</b> is outside. Shown for the last review you read.</p>', unsafe_allow_html=True)
    for part in st.session_state.parts:
        st.markdown(word_chips(part["words"], part["tags"], part["aspects"]), unsafe_allow_html=True)

    st.markdown("### Stage 2: the judge")
    st.markdown('<p class="quiet">It reads the sentence again, paired with one aspect at a time, '
                'and gives a probability to each feeling.</p>', unsafe_allow_html=True)
    found_any = False
    for part in st.session_state.parts:
        for a in part["aspects"]:
            found_any = True
            st.markdown(f'<div class="pair">{html.escape(part["sentence"])} <span class="sep">[SEP]</span> '
                        f'<b>{html.escape(a["aspect"])}</b></div>', unsafe_allow_html=True)
            st.markdown(probability_bars(a["probabilities"]), unsafe_allow_html=True)
    if not found_any:
        st.markdown('<p class="quiet">The highlighter found nothing, so the judge has nothing to rate.</p>',
                    unsafe_allow_html=True)

# --- 3. Experiments: one test set at a time, with the exact numbers underneath
with experiments_tab:
    if not results:
        st.info("Results file not found (docs/results.json).")
    else:
        st.markdown("### Which model reads best?")
        choice = st.segmented_control("Test set", list(TEST_SETS), default="Laptop reviews",
                                      key="test_set") or "Laptop reviews"
        test_set = TEST_SETS[choice]
        rows = experiment_rows(results, test_set)
        if test_set == "fashion":
            note = ("118 hand-labelled sentences (59 aspects), 1 run per model: "
                    "gaps of a few points could be luck.")
        else:
            note = ("Means over 5 training runs (seeds); the final model was trained once. "
                    "Full model names in the table below.")
        st.markdown(f'<p class="quiet">End-to-end F1, the final model in dark. {note}</p>', unsafe_allow_html=True)
        st.plotly_chart(experiments_chart(rows), use_container_width=True, config={"displayModeBar": False})
        with st.expander("Show the numbers"):
            st.dataframe(numbers_table(rows), hide_index=True, use_container_width=True)

        lines = "".join(f'<li>{s["comparison"]}: {s["difference"] * 100:+.1f} points '
                        f'(p = {s["p_value"]:.2g}{", a real difference" if s["p_value"] < 0.05 else ", could be luck"})</li>'
                        for s in results["significance"])
        st.markdown(f'<div class="callout"><b>Paired t-tests over 5 seeds, laptop test set</b><ul>{lines}</ul></div>',
                    unsafe_allow_html=True)

        st.markdown("### On new ground, the highlighter stumbles and the judge holds")
        st.markdown('<p class="quiet">Final model, 1 run. Words for feelings travel well between domains; '
                    'names of product parts do not.</p>', unsafe_allow_html=True)
        st.plotly_chart(domain_chart(results), use_container_width=True, config={"displayModeBar": False})
        with st.expander("Show the numbers"):
            final = next(e for e in results["experiments"] if e["name"].startswith("final"))
            st.dataframe(pd.DataFrame([{"test set": name, **{METRIC_NAMES[k]: final[key][k] for k in METRIC_NAMES}}
                                       for name, key in TEST_SETS.items()]).round(2),
                         hide_index=True, use_container_width=True)

# --- 4. Premium fashion
with fashion_tab:
    st.markdown("### What premium fashion customers talk about")
    st.markdown('<p class="quiet">10,434 sentences from 3,000 Amazon reviews of products priced $150 or more, '
                'mostly watches, jewellery and handbags (Amazon Reviews 2023).</p>', unsafe_allow_html=True)
    if not LUXURY_SUMMARY.exists():
        st.info(f"Summary not found (`{LUXURY_SUMMARY}`). Run `python -m src.luxury analyze` and set LUXURY_SUMMARY.")
    else:
        summary = pd.read_csv(LUXURY_SUMMARY)
        min_mentions = st.slider("Show aspects mentioned at least", 20, 150, 60, step=10)
        shown = summary[summary["mentions"] >= min_mentions]
        st.markdown('<p class="quiet">Bar length is the number of opinions; the percentage, which also sets the '
                    'order, is the share that are positive.</p>', unsafe_allow_html=True)
        st.plotly_chart(opinion_chart(shown), use_container_width=True, config={"displayModeBar": False})
        st.markdown(ranked_lists(shown), unsafe_allow_html=True)
        st.markdown('<p class="callout">Look and quality win, the practical parts lose: straps, bands and '
                    'batteries. Some product names (dress, bag, watch) appear as aspects: a known error, learned '
                    'from restaurant reviews where dishes count as aspects.</p>', unsafe_allow_html=True)
        with st.expander("Show the numbers"):
            st.dataframe(shown, hide_index=True, use_container_width=True)

# --- 5. A file of reviews
with file_tab:
    st.markdown("### Analyse a whole file at once")
    st.markdown(f'<p class="quiet">Upload a CSV with one review per row (a column named <i>text</i>, '
                f'or the first column). Up to {MAX_FILE_ROWS} reviews.</p>', unsafe_allow_html=True)
    uploaded = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
    use_sample = SAMPLE_REVIEWS.exists() and st.button("Try it with 200 sample premium fashion reviews")
    source = uploaded if uploaded is not None else (SAMPLE_REVIEWS if use_sample else None)
    if source is not None:
        try:
            frame = pd.read_csv(source)
        except Exception as error:  # a broken file shows a message instead of crashing the app
            st.error(f"This file could not be read as CSV ({error}). Check that it is a comma-separated file.")
            frame = None
        if frame is not None and frame.empty:
            st.error("This file has no rows.")
        elif frame is not None:
            from src.luxury import clean_text, split_sentences

            column = "text" if "text" in frame.columns else frame.columns[0]
            reviews = frame[column].dropna().astype(str).head(MAX_FILE_ROWS).tolist()
            sentences = [s for review in reviews for s in split_sentences(clean_text(review))]
            with st.spinner(f"Reading {len(sentences)} sentences from {len(reviews)} reviews..."):
                started = time.perf_counter()
                predictions = predictor.predict_many(sentences)
                elapsed = time.perf_counter() - started
            pile = summarise(predictions)
            st.markdown(f'<p class="quiet">{len(sentences)} sentences read in {elapsed:.1f} s; '
                        f'{len(pile)} different aspects found.</p>', unsafe_allow_html=True)
            if not pile.empty:
                st.plotly_chart(opinion_chart(pile.head(15)), use_container_width=True,
                                config={"displayModeBar": False})
                frequent = pile[pile["mentions"] >= 2]
                st.markdown(ranked_lists(frequent if not frequent.empty else pile), unsafe_allow_html=True)
                st.download_button("Download the aspect summary (CSV)", pile.to_csv(index=False),
                                   file_name="aspect_summary.csv", mime="text/csv")

st.markdown('<div class="footer">NLP final project by Edgar Gusching, CentraleSupélec × ESSEC. '
            'Trained on SemEval-2014 Task 4 (laptop and restaurant reviews), tested on Amazon Reviews 2023 '
            '(premium fashion).</div>', unsafe_allow_html=True)
