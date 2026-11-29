"""Paths, seeds, and the fixed definitions shared by the pipeline and tests."""

from __future__ import annotations

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
CACHE_DIR = REPORTS_DIR / ".cache"
CPI_PATH = Path(__file__).resolve().parent / "data" / "cpi_u_annual.json"

MOVIES_FILENAME = "tmdb_5000_movies.csv"
CREDITS_FILENAME = "tmdb_5000_credits.csv"

# Real dollars are expressed in this year's CPI-U (see src/data/cpi_u_annual.json).
CPI_TARGET_YEAR = 2016

# Placeholder TMDB budgets of a few dollars are not real production budgets.
# $1,000 nominal keeps micro-budget films (El Mariachi, Primer-scale) and
# drops the $1 / $10 entries that explode return-on-investment.
MIN_NOMINAL_BUDGET = 1000.0
MIN_NOMINAL_REVENUE = 1000.0

HIT_MULTIPLE = 2.0
TEST_FRACTION = 0.20
N_BOOTSTRAP = 1000
CV_SPLITS = 5
TOP_CAST = 3

SVD_KEYWORDS = 12
SVD_PLOT = 16
TFIDF_MIN_DF = 5
TFIDF_MAX_FEATURES_KEYWORDS = 2500
TFIDF_MAX_FEATURES_PLOT = 4000

# Genres observed in the TMDB 5000 extract. Fixed in advance so the columns
# are not chosen from the test set.
GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "Foreign",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "Thriller",
    "War",
    "Western",
]

# Language dummies. Chinese is stored as both "zh" and "cn" in this extract.
LANG_CODES = ["fr", "es", "ja", "zh", "hi", "de", "ko"]

# A priori studio families. Aliases are matched against the lowercased company
# string. Short aliases are matched on token boundaries (see features.studio_features).
MAJOR_STUDIOS: list[tuple[str, tuple[str, ...]]] = [
    ("disney", ("walt disney", "touchstone")),
    ("pixar", ("pixar",)),
    ("marvel", ("marvel studios", "marvel enterprises", "marvel entertainment")),
    ("warner", ("warner bros", "warner independent")),
    ("universal", ("universal",)),
    ("paramount", ("paramount",)),
    ("columbia_sony", ("columbia pictures", "tristar", "sony pictures")),
    ("fox", ("twentieth century fox", "20th century fox", "fox searchlight", "fox 2000")),
    ("mgm", ("metro-goldwyn-mayer", "mgm")),
    ("united_artists", ("united artists",)),
    ("lionsgate", ("lionsgate", "lions gate")),
    ("dreamworks", ("dreamworks",)),
    ("newline", ("new line",)),
]

CAST_FEATURES = [
    "cast_prior_film_count",
    "cast_prior_film_count_max",
    "cast_prior_mean_log_revenue",
    "cast_prior_max_log_revenue",
    "cast_experienced_share",
]
DIRECTOR_FEATURES = [
    "director_prior_film_count",
    "director_prior_mean_log_revenue",
    "director_prior_hit_rate",
]
FRANCHISE_FEATURES = [
    "is_sequel_keyword",
    "has_title_link",
    "is_franchise",
]

# Post-release signals. They are allowed only in the clearly labeled comparison run.
LEAKAGE_COLUMNS = ("vote_average", "vote_count", "popularity")
POST_RELEASE_FEATURES = ("vote_average", "log_vote_count", "log_popularity")

FEATURE_SET_ORDER = [
    "budget_only",
    "extrinsic",
    "intrinsic",
    "combined",
    "combined_postrelease",
]
FEATURE_SET_LABELS = {
    "budget_only": "Budget only",
    "extrinsic": "Extrinsic",
    "intrinsic": "Intrinsic",
    "combined": "Combined",
    "combined_postrelease": "Combined + post-release",
}
