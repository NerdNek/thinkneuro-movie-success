"""Leakage-safe features.

Extrinsic features that depend on other films (cast, director, franchise) are
computed from films with a strictly earlier release date. Films released on the
same day do not see each other, and a film never contributes to its own
features. Text vectorizers and the runtime median are fit on the training
rows only.

Post-release columns (vote_average, vote_count, popularity) are excluded unless
`include_post_release=True`, which is reserved for the labeled comparison run.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    CAST_FEATURES,
    DIRECTOR_FEATURES,
    FRANCHISE_FEATURES,
    GENRES,
    LANG_CODES,
    MAJOR_STUDIOS,
    POST_RELEASE_FEATURES,
    SEED,
    SVD_KEYWORDS,
    SVD_PLOT,
    TFIDF_MAX_FEATURES_KEYWORDS,
    TFIDF_MAX_FEATURES_PLOT,
    TFIDF_MIN_DF,
)

STOP_TOKENS = {
    "the", "a", "an", "of", "and", "or", "to", "for", "in", "on", "at", "with",
    "from", "into", "over", "under", "out", "up", "down", "all", "its", "his",
    "her", "their", "your", "my", "we", "you", "me", "part", "chapter", "episode",
    "vol", "volume",
}
COMMON_TOKENS = {
    "day", "days", "man", "men", "love", "life", "night", "world", "story",
    "time", "last", "dead", "death", "war", "american", "big", "little",
    "house", "city", "good", "dark", "black", "white", "red", "king", "girl",
    "boy", "return", "returns", "revenge", "final", "new", "blood", "movie",
    "film", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "vs", "versus", "hero", "heroes",
}
NUMBER_WORDS = {"two", "three", "four", "five", "six", "seven", "eight", "nine"}
FILLER_SECOND = {"and", "the", "of", "a", "an", "in", "on", "at", "for", "to", "with"}
_SUPERSCRIPTS = str.maketrans({"²": "2", "³": "3", "⁴": "4"})
_MARKER = re.compile(
    r"\b(?:part|chapter|episode|vol|volume)\s+(?:\d{1,2}|[ivx]{1,5})\b"
    r"|\b(?:ii|iii|iv|vi|vii|viii|ix)\b"
    r"|(?<!^)\b[2-9]\b",
    re.IGNORECASE,
)
_KEYWORD_FRANCHISE = ("sequel", "prequel", "reboot")

STUDIO_COLUMNS = [f"studio_{key}" for key, _aliases in MAJOR_STUDIOS] + [
    "n_major_studios",
    "is_major_studio",
]
TIMING_COLUMNS = ["month_sin", "month_cos", "is_summer", "is_holiday"]
LANGUAGE_COLUMNS = ["is_english"] + [f"lang_{code}" for code in LANG_CODES] + ["lang_other"]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


GENRE_COLUMNS = [f"genre_{slug(name)}" for name in GENRES]


def group_of(column: str) -> tuple[str, str]:
    """Return (family, subgroup) for a model column.

    Family is extrinsic, intrinsic, or post_release. Budget is extrinsic but
    has its own subgroup so branding can be separated from spend.
    """
    if column in POST_RELEASE_FEATURES:
        return "post_release", "Reception"
    if column == "log_budget":
        return "extrinsic", "Budget"
    if column in CAST_FEATURES:
        return "extrinsic", "Cast"
    if column in DIRECTOR_FEATURES:
        return "extrinsic", "Director"
    if column in STUDIO_COLUMNS:
        return "extrinsic", "Studio"
    if column in FRANCHISE_FEATURES:
        return "extrinsic", "Franchise"
    if column in GENRE_COLUMNS or column == "genre_count":
        return "intrinsic", "Genre"
    if column == "runtime":
        return "intrinsic", "Runtime"
    if column in TIMING_COLUMNS:
        return "intrinsic", "Timing"
    if column in LANGUAGE_COLUMNS:
        return "intrinsic", "Language"
    if column == "overview_n_words" or column.startswith("plot_svd_"):
        return "intrinsic", "Plot"
    if column.startswith("kw_svd_"):
        return "intrinsic", "Keywords"
    raise KeyError(f"Column {column!r} is not in a feature group")


def branding_columns(columns: list[str]) -> list[str]:
    """Extrinsic columns other than budget: cast, director, studio, franchise."""
    selected = []
    for column in columns:
        family, subgroup = group_of(column)
        if family == "extrinsic" and subgroup != "Budget":
            selected.append(column)
    return selected


def columns_for(feature_set: str, columns: list[str]) -> list[str]:
    extrinsic = [column for column in columns if group_of(column)[0] == "extrinsic"]
    intrinsic = [column for column in columns if group_of(column)[0] == "intrinsic"]
    post = [column for column in columns if group_of(column)[0] == "post_release"]
    if feature_set == "budget_only":
        return ["log_budget"]
    if feature_set == "extrinsic":
        return extrinsic
    if feature_set == "intrinsic":
        return intrinsic
    if feature_set == "combined":
        return extrinsic + intrinsic
    if feature_set == "combined_postrelease":
        return extrinsic + intrinsic + post
    raise KeyError(feature_set)


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _person_key(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    if value == "":
        return None
    return value


def compute_career_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add top-cast and director track records using strictly earlier films.

    Top-cast history counts a person only in films where they are among the
    three leading billed actors. Prior mean revenue is the mean of log real
    revenue over those earlier leading roles. An actor or director with no
    earlier film is coded as 0, which is the debut baseline used by the
    brand-off counterfactual.
    """
    work = frame.copy()
    work["release_date"] = pd.to_datetime(work["release_date"])
    work = work.sort_values(["release_date", "id"])
    for column in CAST_FEATURES + DIRECTOR_FEATURES:
        work[column] = 0.0

    actor_n: dict = defaultdict(int)
    actor_log_sum: dict = defaultdict(float)
    director_n: dict = defaultdict(int)
    director_log_sum: dict = defaultdict(float)
    director_hits: dict = defaultdict(int)

    assigned: dict = {column: {} for column in CAST_FEATURES + DIRECTOR_FEATURES}

    for _date, block in work.groupby("release_date", sort=True):
        updates: list[tuple] = []
        for row in block.itertuples():
            cast_ids = []
            for person in _as_list(row.cast_ids):
                key = _person_key(person)
                if key is not None and key not in cast_ids:
                    cast_ids.append(key)
            counts = [actor_n[person] for person in cast_ids]
            means = [
                (actor_log_sum[person] / actor_n[person]) if actor_n[person] else 0.0
                for person in cast_ids
            ]
            if counts:
                experienced = [value > 0 for value in counts]
                assigned["cast_prior_film_count"][row.Index] = float(np.mean(counts))
                assigned["cast_prior_film_count_max"][row.Index] = float(np.max(counts))
                assigned["cast_prior_mean_log_revenue"][row.Index] = float(np.mean(means))
                assigned["cast_prior_max_log_revenue"][row.Index] = float(np.max(means))
                assigned["cast_experienced_share"][row.Index] = float(np.mean(experienced))
            director = _person_key(row.director_id)
            if director is not None and director_n[director] > 0:
                assigned["director_prior_film_count"][row.Index] = float(director_n[director])
                assigned["director_prior_mean_log_revenue"][row.Index] = float(
                    director_log_sum[director] / director_n[director]
                )
                assigned["director_prior_hit_rate"][row.Index] = float(
                    director_hits[director] / director_n[director]
                )
            updates.append(
                (
                    cast_ids,
                    director,
                    float(np.log(row.revenue_real)),
                    int(row.revenue >= 2.0 * row.budget),
                )
            )
        for cast_ids, director, log_revenue, hit in updates:
            for person in cast_ids:
                actor_n[person] += 1
                actor_log_sum[person] += log_revenue
            if director is not None:
                director_n[director] += 1
                director_log_sum[director] += log_revenue
                director_hits[director] += hit

    for column, mapping in assigned.items():
        if not mapping:
            continue
        labels = list(mapping)
        work.loc[labels, column] = [mapping[label] for label in labels]
    return work.sort_index()


def _normalize_title(title: str) -> str:
    text = (title or "").lower().translate(_SUPERSCRIPTS)
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _strip_sequel_markers(normalized: str) -> str:
    text = _MARKER.sub(" ", normalized)
    text = re.sub(r"\b\d+\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _has_marker(normalized: str) -> bool:
    if _MARKER.search(normalized):
        return True
    return any(token in NUMBER_WORDS for token in normalized.split())


def _significant(normalized: str) -> list[str]:
    return [token for token in normalized.split() if token not in STOP_TOKENS]


def _distinctive(tokens: list[str], minimum: int) -> set[str]:
    return {
        token
        for token in tokens
        if token not in COMMON_TOKENS and token not in NUMBER_WORDS and len(token) >= minimum
    }


def _keyword_franchise(keywords: list[str]) -> bool:
    for keyword in keywords:
        text = keyword.lower()
        if any(token in text for token in _KEYWORD_FRANCHISE):
            return True
    return False


def compute_franchise_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag sequels and franchise entries without using later films.

    A film is a title-linked installment when an earlier film in this table
    supplies one of the following:

    * the marker-stripped title equals the earlier film's title (Shrek 2);
    * the earlier title has at least two tokens and is a boundary prefix
      (Toy Story, Harry Potter and the ...);
    * the earlier title is a single token of at least six characters and the
      new title is a short continuation or does not continue with "and/of/the"
      (Batman Returns, Batman v Superman; not Alexander and the Terrible...);
    * the title carries a sequel marker and shares a distinctive token with an
      earlier title (Terminator 2, Furious 7);
    * every distinctive token in an earlier title also appears in this title,
      so the later name still carries the earlier name (Shin Godzilla,
      Penguins of Madagascar, The Lost World: Jurassic Park). A single shared
      word is not enough when the earlier title has any other distinctive token.

    The same-day rule matches the career features: nothing released today is
    visible. Collection ids are honored the same way when the source file has
    them. This TMDB 5000 extract does not, so the collection path is inactive
    on the real data and covered by tests.
    """
    work = frame.copy()
    work["release_date"] = pd.to_datetime(work["release_date"])
    work = work.sort_values(["release_date", "id"])
    work["is_sequel_keyword"] = 0.0
    work["has_title_link"] = 0.0
    work["is_franchise"] = 0.0

    seen_exact: set[str] = set()
    multi_by_first: dict[str, list[str]] = defaultdict(list)
    single_priors: set[str] = set()
    seen_distinctive: set[str] = set()
    seen_token_sets: list[frozenset[str]] = []
    seen_collections: set = set()
    keyword_map: dict = {}
    link_map: dict = {}

    for _date, block in work.groupby("release_date", sort=True):
        pending = []
        for row in block.itertuples():
            normalized = _normalize_title(row.title)
            stripped = _strip_sequel_markers(normalized)
            marker = _has_marker(normalized)
            keywords = _as_list(row.keywords)
            keyword_flag = _keyword_franchise(keywords)
            tokens = _significant(stripped if stripped else normalized)
            first = normalized.split()[0] if normalized else ""
            linked = False
            if stripped and stripped in seen_exact:
                linked = True
            for prior in multi_by_first.get(first, []):
                if normalized.startswith(prior + " "):
                    linked = True
                    break
            if not linked and first in single_priors and normalized.startswith(first + " "):
                rest = normalized[len(first) + 1 :].split()
                if rest and (len(rest) <= 2 or rest[0] not in FILLER_SECOND):
                    linked = True
            if not linked and marker and _distinctive(tokens, 5) & seen_distinctive:
                linked = True
            if not linked:
                later_tokens = _distinctive(_significant(normalized), 4)
                for prior_tokens in seen_token_sets:
                    # One shared word is not a franchise link. The earlier title
                    # must contribute at least two distinctive tokens, all of
                    # which still appear in the later title.
                    if len(prior_tokens) < 2 or not prior_tokens < later_tokens:
                        continue
                    linked = True
                    break
            collection = _person_key(row.collection_id)
            if collection is not None and collection in seen_collections:
                linked = True
            keyword_map[row.Index] = float(keyword_flag)
            link_map[row.Index] = float(linked)
            pending.append((normalized, tokens, collection))
        for normalized, tokens, collection in pending:
            if not normalized:
                continue
            seen_exact.add(normalized)
            parts = normalized.split()
            if len(parts) >= 2:
                multi_by_first[parts[0]].append(normalized)
            elif len(parts) == 1 and len(parts[0]) >= 6:
                single_priors.add(parts[0])
            seen_distinctive.update(_distinctive(_significant(normalized), 4))
            seen_token_sets.append(frozenset(_distinctive(_significant(normalized), 4)))
            if collection is not None:
                seen_collections.add(collection)

    if keyword_map:
        labels = list(keyword_map)
        work.loc[labels, "is_sequel_keyword"] = [keyword_map[label] for label in labels]
        work.loc[labels, "has_title_link"] = [link_map[label] for label in labels]
    work["is_franchise"] = (
        (work["is_sequel_keyword"] > 0) | (work["has_title_link"] > 0)
    ).astype(float)
    return work.sort_index()


def studio_features(companies: list[str]) -> dict[str, float]:
    blob = " | ".join(company.lower() for company in companies)
    flags: dict[str, float] = {}
    n_major = 0
    for key, aliases in MAJOR_STUDIOS:
        hit = False
        for alias in aliases:
            if len(alias) <= 4:
                if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", blob):
                    hit = True
                    break
            elif alias in blob:
                hit = True
                break
        flags[f"studio_{key}"] = float(hit)
        n_major += int(hit)
    flags["n_major_studios"] = float(n_major)
    flags["is_major_studio"] = float(n_major > 0)
    return flags


def _keyword_document(keywords: list[str]) -> str:
    tokens = []
    for keyword in keywords:
        token = re.sub(r"[^a-z0-9]+", "_", keyword.lower()).strip("_")
        if not token or any(bad in token for bad in _KEYWORD_FRANCHISE):
            continue
        tokens.append(token)
    return " ".join(tokens)


def _language_bucket(code: str) -> str:
    if code == "cn":
        return "zh"
    return code or "unk"


class FeatureBuilder:
    """Train-only text projection plus structured pre-release features.

    Career and franchise columns must already be on the frame. They are read,
    not recomputed, so a hypothetical film can set them directly.
    """

    def __init__(
        self,
        min_df: int = TFIDF_MIN_DF,
        n_keywords: int = SVD_KEYWORDS,
        n_plot: int = SVD_PLOT,
        max_features_keywords: int = TFIDF_MAX_FEATURES_KEYWORDS,
        max_features_plot: int = TFIDF_MAX_FEATURES_PLOT,
    ) -> None:
        self.min_df = min_df
        self.n_keywords = n_keywords
        self.n_plot = n_plot
        self.max_features_keywords = max_features_keywords
        self.max_features_plot = max_features_plot
        self.runtime_median_ = 100.0
        self.keyword_vectorizer_: TfidfVectorizer | None = None
        self.keyword_svd_: TruncatedSVD | None = None
        self.plot_vectorizer_: TfidfVectorizer | None = None
        self.plot_svd_: TruncatedSVD | None = None
        self.knots_: dict[str, np.ndarray] = {}
        self.n_keyword_components_ = 0
        self.n_plot_components_ = 0

    def fit(self, frame: pd.DataFrame) -> "FeatureBuilder":
        runtime = frame["runtime"].dropna()
        if len(runtime):
            self.runtime_median_ = float(runtime.median())
        self._fit_text(frame)
        for column in CAST_FEATURES + DIRECTOR_FEATURES:
            values = frame[column].to_numpy(dtype=float)
            self.knots_[column] = np.quantile(values, np.linspace(0.0, 1.0, 101))
        return self

    def _fit_text(self, frame: pd.DataFrame) -> None:
        keyword_text = frame["keywords"].map(lambda value: _keyword_document(_as_list(value)))
        plot_text = frame["overview"].fillna("").astype(str)
        self.keyword_vectorizer_, self.keyword_svd_, self.n_keyword_components_ = self._fit_one(
            keyword_text, self.max_features_keywords, self.n_keywords, ngram_range=(1, 1)
        )
        self.plot_vectorizer_, self.plot_svd_, self.n_plot_components_ = self._fit_one(
            plot_text, self.max_features_plot, self.n_plot, ngram_range=(1, 2)
        )

    def _fit_one(self, texts: pd.Series, max_features: int, n_components: int, ngram_range):
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=self.min_df,
            stop_words="english",
            ngram_range=ngram_range,
            dtype=np.float64,
        )
        try:
            matrix = vectorizer.fit_transform(texts)
        except ValueError:
            return None, None, 0
        n_comp = min(n_components, matrix.shape[0] - 1, matrix.shape[1] - 1)
        if n_comp < 1:
            return vectorizer, None, 0
        svd = TruncatedSVD(n_components=n_comp, random_state=SEED)
        try:
            svd.fit(matrix)
        except ValueError:
            return vectorizer, None, 0
        return vectorizer, svd, n_comp

    def transform(self, frame: pd.DataFrame, include_post_release: bool = False) -> pd.DataFrame:
        n = len(frame)
        data: dict[str, np.ndarray] = {}
        data["log_budget"] = np.log(frame["budget_real"].to_numpy(dtype=float))
        for column in CAST_FEATURES + DIRECTOR_FEATURES + FRANCHISE_FEATURES:
            data[column] = frame[column].to_numpy(dtype=float)

        studio_rows = [studio_features(_as_list(companies)) for companies in frame["companies"]]
        for column in STUDIO_COLUMNS:
            data[column] = np.array([row[column] for row in studio_rows], dtype=float)

        genre_sets = [set(_as_list(genres)) for genres in frame["genres"]]
        for name, column in zip(GENRES, GENRE_COLUMNS, strict=True):
            data[column] = np.array([float(name in genres) for genres in genre_sets], dtype=float)
        data["genre_count"] = np.array([float(len(genres)) for genres in genre_sets], dtype=float)

        runtime = frame["runtime"].to_numpy(dtype=float)
        data["runtime"] = np.where(np.isfinite(runtime) & (runtime > 0), runtime, self.runtime_median_)

        months = frame["release_date"].dt.month.to_numpy(dtype=float)
        angle = 2.0 * math.pi * months / 12.0
        data["month_sin"] = np.sin(angle)
        data["month_cos"] = np.cos(angle)
        data["is_summer"] = np.isin(months, [5, 6, 7]).astype(float)
        data["is_holiday"] = np.isin(months, [11, 12]).astype(float)

        languages = frame["original_language"].map(_language_bucket)
        data["is_english"] = (languages == "en").to_numpy(dtype=float)
        for code in LANG_CODES:
            data[f"lang_{code}"] = (languages == code).to_numpy(dtype=float)
        known = set(LANG_CODES) | {"en"}
        data["lang_other"] = np.array([float(code not in known) for code in languages], dtype=float)

        overviews = frame["overview"].fillna("").astype(str)
        data["overview_n_words"] = overviews.map(lambda text: float(len(text.split()))).to_numpy()
        self._add_svd(
            data,
            "kw_svd_",
            self.keyword_vectorizer_,
            self.keyword_svd_,
            self.n_keyword_components_,
            frame["keywords"].map(lambda value: _keyword_document(_as_list(value))),
            n,
        )
        self._add_svd(
            data,
            "plot_svd_",
            self.plot_vectorizer_,
            self.plot_svd_,
            self.n_plot_components_,
            overviews,
            n,
        )

        if include_post_release:
            data["vote_average"] = frame["vote_average"].fillna(0.0).to_numpy(dtype=float)
            data["log_vote_count"] = np.log1p(frame["vote_count"].fillna(0.0).to_numpy(dtype=float))
            data["log_popularity"] = np.log1p(frame["popularity"].fillna(0.0).to_numpy(dtype=float))

        ordered = list(data)
        matrix = pd.DataFrame({column: data[column] for column in ordered}, index=frame.index)
        if len(matrix) != n:
            raise RuntimeError("Feature matrix row count does not match the input")
        return matrix

    @staticmethod
    def _add_svd(data, prefix, vectorizer, svd, n_components, texts, n_rows: int) -> None:
        projected = np.zeros((n_rows, n_components), dtype=float)
        if vectorizer is not None and svd is not None and n_components:
            try:
                projected = svd.transform(vectorizer.transform(texts))
            except ValueError:
                projected = np.zeros((n_rows, n_components), dtype=float)
        for index in range(n_components):
            data[f"{prefix}{index:02d}"] = projected[:, index]


def time_split(frame: pd.DataFrame, test_fraction: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Train on older films and test on newer films, split on a release date.

    The cutoff is the release date at the requested quantile. Every train film
    is strictly earlier than the cutoff, and every test film is on or after it.
    """
    ordered = frame.sort_values(["release_date", "id"]).reset_index(drop=True)
    if not 0.05 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.05 and 0.5")
    cut_index = int(round(len(ordered) * (1.0 - test_fraction)))
    cut_index = min(max(cut_index, 1), len(ordered) - 1)
    cutoff = pd.Timestamp(ordered.iloc[cut_index]["release_date"])
    # If several films share the cutoff date, keep that whole day in the test set
    # so the train set remains strictly earlier.
    while cut_index > 0 and ordered.iloc[cut_index - 1]["release_date"] == cutoff:
        cut_index -= 1
    if cut_index == 0:
        raise RuntimeError("Time split produced an empty training set")
    cutoff = pd.Timestamp(ordered.iloc[cut_index]["release_date"])
    train = ordered.iloc[:cut_index].copy()
    test = ordered.iloc[cut_index:].copy()
    if train["release_date"].max() >= test["release_date"].min():
        raise RuntimeError("Time split leaked a train film into the test period")
    return train, test, cutoff
