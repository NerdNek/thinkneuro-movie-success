"""Hypothetical films and the slider mapping used by the poster demo.

Star power and director track record are percentiles of the training-set
career features, not an external fame index. Percentile 0 forces the debut
coding (all career features 0), which is the same baseline as the brand-off
counterfactual.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CAST_FEATURES, DIRECTOR_FEATURES
from src.modeling import predict_model

STUDIO_COMPANIES = {
    "Independent": ["Independent Pictures"],
    "Disney": ["Walt Disney Pictures"],
    "Pixar": ["Pixar Animation Studios"],
    "Marvel": ["Marvel Studios"],
    "Warner": ["Warner Bros."],
    "Universal": ["Universal Pictures"],
    "Paramount": ["Paramount Pictures"],
    "Columbia / Sony": ["Columbia Pictures"],
    "Fox": ["Twentieth Century Fox Film Corporation"],
    "MGM": ["Metro-Goldwyn-Mayer (MGM)"],
    "Lionsgate": ["Lionsgate"],
    "DreamWorks": ["DreamWorks SKG"],
    "New Line": ["New Line Cinema"],
}


def career_at_percentile(builder, family: str, percentile: int) -> dict[str, float]:
    percentile = int(np.clip(percentile, 0, 100))
    columns = CAST_FEATURES if family == "cast" else DIRECTOR_FEATURES
    if percentile == 0:
        return {column: 0.0 for column in columns}
    values = {column: float(builder.knots_[column][percentile]) for column in columns}
    if family == "cast":
        values["cast_prior_film_count_max"] = max(
            values["cast_prior_film_count_max"], values["cast_prior_film_count"]
        )
        values["cast_prior_max_log_revenue"] = max(
            values["cast_prior_max_log_revenue"], values["cast_prior_mean_log_revenue"]
        )
        if values["cast_prior_film_count"] > 0:
            values["cast_experienced_share"] = 1.0
    return values


def make_film(
    *,
    budget: float,
    genres: list[str],
    overview: str,
    keywords: list[str],
    studio: str,
    franchise: bool,
    runtime: float,
    month: int,
    language: str,
    cast: dict[str, float],
    director: dict[str, float],
    year: int = 2016,
) -> pd.DataFrame:
    row = {
        "budget_real": float(budget),
        "genres": list(genres),
        "overview": overview,
        "keywords": list(keywords),
        "companies": list(STUDIO_COMPANIES.get(studio, ["Independent Pictures"])),
        "runtime": float(runtime),
        "release_date": pd.Timestamp(year=year, month=int(month), day=15),
        "original_language": language,
        "is_sequel_keyword": float(franchise),
        "has_title_link": float(franchise),
        "is_franchise": float(franchise),
    }
    row.update(cast)
    row.update(director)
    return pd.DataFrame([row])


def poster_films(builder) -> list[dict]:
    """The two films compared on the poster: a no-name indie and a branded tentpole."""
    indie = make_film(
        budget=2_000_000,
        genres=["Horror"],
        overview=(
            "After a funeral, two estranged siblings return to their isolated family "
            "home and realize something violent is waiting in the dark."
        ),
        keywords=["horror", "haunted house", "siblings", "isolation"],
        studio="Independent",
        franchise=False,
        runtime=94,
        month=10,
        language="en",
        cast=career_at_percentile(builder, "cast", 0),
        director=career_at_percentile(builder, "director", 0),
    )
    tentpole = make_film(
        budget=180_000_000,
        genres=["Action", "Adventure", "Science Fiction"],
        overview=(
            "A team of heroes reunites to stop an ancient warlord from destroying "
            "the city, racing from a space battle to a final showdown."
        ),
        keywords=["superhero", "team", "space", "battle", "city"],
        studio="Disney",
        franchise=True,
        runtime=136,
        month=6,
        language="en",
        cast=career_at_percentile(builder, "cast", 95),
        director=career_at_percentile(builder, "director", 90),
    )
    return [
        {
            "name": "No-name indie horror",
            "frame": indie,
            "budget": 2_000_000,
            "studio": "Independent",
            "franchise": False,
            "star_percentile": 0,
            "blurb": "October horror, $2M, debut cast and director, no major studio, no franchise.",
        },
        {
            "name": "Star-studded studio film",
            "frame": tentpole,
            "budget": 180_000_000,
            "studio": "Disney",
            "franchise": True,
            "star_percentile": 95,
            "blurb": "June action-adventure, $180M, Disney, franchise entry, cast at the training 95th percentile.",
        },
    ]


def score_film(builder, regressor, classifier, reg_columns, clf_columns, frame: pd.DataFrame) -> dict:
    matrix = builder.transform(frame, include_post_release=False)
    log_revenue = float(predict_model(regressor, matrix.reindex(columns=reg_columns, fill_value=0.0), "reg")[0])
    probability = float(
        predict_model(classifier, matrix.reindex(columns=clf_columns, fill_value=0.0), "clf")[0]
    )
    return {
        "log_revenue": log_revenue,
        "revenue": float(np.exp(log_revenue)),
        "hit_probability": probability,
    }
