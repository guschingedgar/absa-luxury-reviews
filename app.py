"""Streamlit demo: paste a review, see each aspect and its sentiment.

Run:  streamlit run app.py

Checklist from the brief (tick these off in week 3):
[ ] text box AND file upload (CSV of reviews -> aggregated dashboard)
[ ] real-time prediction
[ ] highlighted aspects (green / red / grey) + confidence scores
[ ] example inputs (laptop, restaurant, luxury, tricky negation, implicit aspect)
[ ] error handling for empty / too long / non-English input
[ ] inference time + model size displayed
"""

from __future__ import annotations

import streamlit as st

EXAMPLES = {
    "Laptop": "The screen is amazing but the battery dies in two hours.",
    "Restaurant": "Great pasta, terrible service.",
    "Luxury": "The leather is gorgeous but the stitching came apart after a month.",
    "Negation": "The price is not bad at all.",
    "Implicit aspect": "It died after two hours of use.",
}

st.set_page_config(page_title="Aspect-Based Sentiment Analysis", layout="wide")
st.title("Aspect-Based Sentiment Analysis")
st.caption("Find what customers talk about and how they feel about each thing.")

choice = st.selectbox("Try an example", ["(none)", *EXAMPLES])
text = st.text_area("Review", value=EXAMPLES.get(choice, ""), height=120)

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter a review first.")
    else:
        st.info("Model not trained yet - plug in src.inference.ABSAPredictor here (week 3).")
