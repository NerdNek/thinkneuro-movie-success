"""Leakage rules: priors, franchise links, the time split, and the feature matrix."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LEAKAGE_COLUMNS, POST_RELEASE_FEATURES
from src.cpi import inflation_factor
from src.features import (
    FeatureBuilder,
    columns_for,
    compute_career_features,
    compute_franchise_features,
    group_of,
    time_split,
)


def _career_frame() -> pd.DataFrame:
    rows = [
        dict(id=1, release_date="2000-01-01", cast_ids=[10], director_id=7, revenue=100.0, budget=40.0, revenue_real=100.0),
        dict(id=2, release_date="2000-01-01", cast_ids=[10], director_id=7, revenue=10.0, budget=40.0, revenue_real=10.0),
        dict(id=3, release_date="2001-06-01", cast_ids=[10, 11], director_id=7, revenue=40.0, budget=30.0, revenue_real=40.0),
        dict(id=4, release_date="2002-01-01", cast_ids=[11], director_id=8, revenue=90.0, budget=20.0, revenue_real=90.0),
    ]
    return pd.DataFrame(rows)


def test_career_features_match_hand_calculation():
    featured = compute_career_features(_career_frame()).sort_values("id").set_index("id")
    # Same-day films do not see each other.
    assert featured.loc[1, "cast_prior_film_count"] == 0
    assert featured.loc[2, "cast_prior_film_count"] == 0
    assert featured.loc[1, "director_prior_film_count"] == 0
    assert featured.loc[2, "director_prior_hit_rate"] == 0

    actor_10_mean = (np.log(100) + np.log(10)) / 2
    assert featured.loc[3, "cast_prior_film_count"] == 1.0
    assert featured.loc[3, "cast_prior_film_count_max"] == 2.0
    assert featured.loc[3, "cast_experienced_share"] == 0.5
    assert np.isclose(featured.loc[3, "cast_prior_mean_log_revenue"], actor_10_mean / 2)
    assert np.isclose(featured.loc[3, "cast_prior_max_log_revenue"], actor_10_mean)
    assert featured.loc[3, "director_prior_film_count"] == 2
    assert np.isclose(featured.loc[3, "director_prior_hit_rate"], 0.5)

    assert featured.loc[4, "cast_prior_film_count"] == 1
    assert np.isclose(featured.loc[4, "cast_prior_mean_log_revenue"], np.log(40))
    assert featured.loc[4, "director_prior_film_count"] == 0


def test_career_features_ignore_input_order_and_future_films():
    shuffled = _career_frame().sample(frac=1, random_state=0)
    base = compute_career_features(_career_frame()).sort_values("id")
    other = compute_career_features(shuffled).sort_values("id")
    columns = [
        "cast_prior_film_count",
        "cast_prior_film_count_max",
        "cast_prior_mean_log_revenue",
        "cast_prior_max_log_revenue",
        "cast_experienced_share",
        "director_prior_film_count",
        "director_prior_mean_log_revenue",
        "director_prior_hit_rate",
    ]
    for column in columns:
        assert np.allclose(base[column], other[column])

    # A later film's revenue must not change an earlier film's priors.
    swapped = _career_frame()
    swapped.loc[swapped["id"] == 4, "revenue_real"] = 10_000.0
    swapped.loc[swapped["id"] == 4, "revenue"] = 10_000.0
    changed = compute_career_features(swapped).sort_values("id")
    assert np.allclose(
        base.loc[base["id"] == 3, "cast_prior_mean_log_revenue"],
        changed.loc[changed["id"] == 3, "cast_prior_mean_log_revenue"],
    )


def test_franchise_uses_only_earlier_films():
    rows = [
        dict(id=1, title="Shrek", release_date="2001-05-16", keywords=[], collection_id=None),
        dict(id=2, title="Shrek 2", release_date="2004-05-19", keywords=[], collection_id=None),
        dict(id=3, title="Big Hero 6", release_date="2014-10-24", keywords=[], collection_id=None),
        dict(id=4, title="Big", release_date="1988-06-03", keywords=[], collection_id=None),
        dict(id=5, title="Batman", release_date="1989-06-23", keywords=[], collection_id=None),
        dict(id=6, title="Batman Returns", release_date="1992-06-19", keywords=[], collection_id=None),
        dict(id=7, title="Alexander", release_date="2004-11-21", keywords=[], collection_id=None),
        dict(id=13, title="Horrible Bosses", release_date="2011-07-08", keywords=[], collection_id=None),
        dict(
            id=8,
            title="Alexander and the Terrible, Horrible, No Good, Very Bad Day",
            release_date="2014-10-08",
            keywords=[],
            collection_id=None,
        ),
        dict(id=14, title="Jurassic Park", release_date="1993-06-11", keywords=[], collection_id=None),
        dict(id=15, title="The Lost World: Jurassic Park", release_date="1997-05-23", keywords=[], collection_id=None),
        dict(id=9, title="Unique Title", release_date="2010-01-01", keywords=["sequel"], collection_id=None),
        dict(id=10, title="Collection One", release_date="2000-01-01", keywords=[], collection_id=5),
        dict(id=11, title="Collection Two", release_date="2000-01-01", keywords=[], collection_id=5),
        dict(id=12, title="Collection Three", release_date="2003-01-01", keywords=[], collection_id=5),
    ]
    featured = compute_franchise_features(pd.DataFrame(rows)).set_index("id")
    assert featured.loc[1, "is_franchise"] == 0
    assert featured.loc[2, "has_title_link"] == 1
    assert featured.loc[3, "is_franchise"] == 0
    assert featured.loc[6, "has_title_link"] == 1
    assert featured.loc[5, "is_franchise"] == 0
    assert featured.loc[8, "is_franchise"] == 0
    assert featured.loc[15, "has_title_link"] == 1
    assert featured.loc[9, "is_sequel_keyword"] == 1
    assert featured.loc[9, "is_franchise"] == 1
    # Same-day collection mates do not see each other. A later mate does.
    assert featured.loc[10, "has_title_link"] == 0
    assert featured.loc[11, "has_title_link"] == 0
    assert featured.loc[12, "has_title_link"] == 1

    reversed_dates = pd.DataFrame(
        [
            dict(id=1, title="Shrek 2", release_date="2001-01-01", keywords=[], collection_id=None),
            dict(id=2, title="Shrek", release_date="2004-01-01", keywords=[], collection_id=None),
        ]
    )
    flipped = compute_franchise_features(reversed_dates).set_index("id")
    assert flipped.loc[1, "has_title_link"] == 0
    assert flipped.loc[2, "has_title_link"] == 0


def test_time_split_is_strict_and_hit_ratio_is_invariant_to_inflation():
    frame = pd.DataFrame(
        {
            "id": np.arange(1, 11),
            "release_date": pd.date_range("2000-01-01", periods=10, freq="365D"),
            "release_year": list(range(2000, 2010)),
        }
    )
    train, test, cutoff = time_split(frame, test_fraction=0.3)
    assert train["release_date"].max() < test["release_date"].min()
    assert test["release_date"].min() == cutoff
    assert len(train) + len(test) == len(frame)

    # A common inflation factor cancels in the hit ratio.
    budget, revenue = 10.0, 25.0
    assert revenue >= 2 * budget
    factor = inflation_factor(2000)
    assert factor > inflation_factor(2010) > inflation_factor(2016) == 1
    assert (revenue * factor) >= 2 * (budget * factor)


def _modeling_frame(n_rows: int = 40) -> pd.DataFrame:
    dates = pd.date_range("1990-01-01", periods=n_rows, freq="90D")
    rows = []
    for index, date in enumerate(dates):
        rows.append(
            {
                "id": index + 1,
                "title": "Shrek" if index == 0 else f"Story {index}",
                "release_date": date,
                "release_year": int(date.year),
                "budget": 1_000_000.0 + index * 1000,
                "revenue": 3_000_000.0 + index * 5000,
                "budget_real": 1_000_000.0 + index * 1000,
                "revenue_real": 3_000_000.0 + index * 5000,
                "runtime": 100.0 if index % 7 else np.nan,
                "original_language": "en" if index % 5 else "fr",
                "overview": f"A hero saves the city from a storm. Case {index}.",
                "genres": ["Horror"] if index % 2 == 0 else ["Action", "Comedy"],
                "keywords": ["haunted house", "storm"],
                "companies": ["Walt Disney Pictures"] if index % 3 == 0 else ["Independent Pictures"],
                "cast_ids": [100 + (index % 4)],
                "director_id": 7 if index % 2 == 0 else 8,
                "collection_id": None,
                "vote_average": 6.5,
                "vote_count": 100 + index,
                "popularity": 10.0 + index,
                "is_hit": int((3_000_000.0 + index * 5000) >= 2 * (1_000_000.0 + index * 1000)),
            }
        )
    rows[35]["overview"] = "A hero saves the city. zzzxqunique appears only here."
    frame = pd.DataFrame(rows)
    frame = compute_career_features(frame)
    frame = compute_franchise_features(frame)
    return frame


def test_feature_matrix_excludes_post_release_signals_unless_requested():
    frame = _modeling_frame()
    train = frame.iloc[:30]
    test = frame.iloc[30:]
    builder = FeatureBuilder(min_df=1, n_keywords=2, n_plot=2).fit(train)
    hidden = builder.transform(test, include_post_release=False)
    leaked_names = set(LEAKAGE_COLUMNS) | set(POST_RELEASE_FEATURES) | {
        "revenue",
        "revenue_real",
        "budget",
        "popularity",
        "vote_average",
        "vote_count",
    }
    assert leaked_names.isdisjoint(hidden.columns)
    for column in hidden.columns:
        family, _subgroup = group_of(column)
        assert family in {"extrinsic", "intrinsic"}
    combined = columns_for("combined", list(hidden.columns))
    assert "log_budget" in combined
    assert not any(column.startswith("log_vote") or column == "vote_average" for column in combined)

    revealed = builder.transform(test, include_post_release=True)
    assert set(POST_RELEASE_FEATURES).issubset(revealed.columns)
    post_set = columns_for("combined_postrelease", list(revealed.columns))
    assert "vote_average" in post_set
    assert "vote_average" not in columns_for("combined", list(revealed.columns))

    vocabulary = set(builder.plot_vectorizer_.vocabulary_)
    assert "zzzxqunique" not in vocabulary
    refit_check = builder.transform(test, include_post_release=False)
    assert list(refit_check.columns) == list(hidden.columns)
    assert "zzzxqunique" not in builder.plot_vectorizer_.vocabulary_
