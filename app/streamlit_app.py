"""Poster demo: pick a budget, a studio, and a star-power percentile.

Run from the repository root after `make all`:

    streamlit run app/streamlit_app.py

The app loads models/poster_model.joblib. It does not refit the model.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import streamlit as st

from src.config import GENRES, MODELS_DIR
from src.scenarios import STUDIO_COMPANIES, career_at_percentile, make_film, score_film

ARTIFACT = MODELS_DIR / "poster_model.joblib"

st.set_page_config(page_title="Branding vs content", page_icon="🎬", layout="wide")
st.title("Branding vs content")
st.caption(
    "Pre-release prediction of real box office and of a hit (revenue at least twice budget). "
    "Star power is a percentile of the training films in the TMDB 5000 modeling table, "
    "not a live celebrity index. Votes and popularity are not inputs."
)

if not ARTIFACT.exists():
    st.error("No fitted model found. From the repository root, run `make all` first.")
    st.stop()

@st.cache_resource
def load_artifact():
    return joblib.load(ARTIFACT)

artifact = load_artifact()
builder = artifact["builder"]
reg_columns = artifact["reg_columns"]
clf_columns = artifact["clf_columns"]

INDIE = {
    "genres": ["Horror"],
    "studio": "Independent",
    "franchise": False,
    "budget": 2_000_000,
    "star": 0,
    "director": 0,
    "runtime": 94,
    "month": 10,
    "overview": (
        "After a funeral, two estranged siblings return to their isolated family home "
        "and realize something violent is waiting in the dark."
    ),
}
TENTPOLE = {
    "genres": ["Action", "Adventure", "Science Fiction"],
    "studio": "Disney",
    "franchise": True,
    "budget": 180_000_000,
    "star": 95,
    "director": 90,
    "runtime": 136,
    "month": 6,
    "overview": (
        "A team of heroes reunites to stop an ancient warlord from destroying the city, "
        "racing from a space battle to a final showdown."
    ),
}

with st.sidebar:
    st.header("Film")
    preset = st.radio("Preset", ["Custom", "No-name indie horror", "Star-studded studio film"])
    if preset == "Custom":
        genres = st.multiselect("Genres", GENRES, default=["Horror"])
        studio = st.selectbox("Studio", list(STUDIO_COMPANIES))
        franchise = st.checkbox("Franchise or sequel")
        budget = st.slider("Production budget, 2016 $", 500_000, 250_000_000, 15_000_000, 500_000)
        star = st.slider("Cast track record percentile", 0, 100, 40)
        director = st.slider("Director track record percentile", 0, 100, 40)
        runtime = st.slider("Runtime (minutes)", 70, 180, 110)
        month = st.select_slider("Release month", options=list(range(1, 13)), value=7)
        overview = st.text_area("Plot overview", value="A small crew faces a problem they do not yet understand.", height=120)
    else:
        chosen = INDIE if preset == "No-name indie horror" else TENTPOLE
        genres = chosen["genres"]
        studio = chosen["studio"]
        franchise = chosen["franchise"]
        budget = chosen["budget"]
        star = chosen["star"]
        director = chosen["director"]
        runtime = chosen["runtime"]
        month = chosen["month"]
        overview = chosen["overview"]
        st.markdown(
            f"**{preset}**  \n"
            f"{', '.join(genres)} · {studio} · "
            f"${budget / 1_000_000:.1f}M · month {month} · "
            f"cast p{star} · director p{director}"
        )

if not genres:
    st.warning("Choose at least one genre.")
    st.stop()

frame = make_film(
    budget=float(budget),
    genres=genres,
    overview=overview,
    keywords=genres,
    studio=studio,
    franchise=franchise,
    runtime=float(runtime),
    month=int(month),
    language="en",
    cast=career_at_percentile(builder, "cast", star),
    director=career_at_percentile(builder, "director", director),
    year=int(artifact.get("target_year", 2016)),
)
scored = score_film(builder, artifact["regressor"], artifact["classifier"], reg_columns, clf_columns, frame)

left, right = st.columns(2)
left.metric("Predicted revenue (2016 $)", f"${scored['revenue'] / 1_000_000:.1f}M")
right.metric("P(revenue ≥ 2× budget)", f"{scored['hit_probability']:.0%}")
st.caption(
    f"Log real revenue {scored['log_revenue']:.2f}. "
    "The brand-off contrast in the paper sets cast, director, studio, and franchise features to a debut "
    "while keeping budget. Move the star and studio controls to see that contrast on this film. "
    "This is a model attribution, not a causal forecast."
)
