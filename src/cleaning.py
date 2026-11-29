"""Parse the TMDB 5000 extract and build the modeling table.

Films need a release date and a reported budget and revenue. Zero and
sub-$1,000 figures are treated as missing: TMDB uses 0 for unknown money and
a handful of $1–$250 placeholders that would dominate a revenue/budget label.
Dollars are then restated in 2016 CPI-U terms. Vote averages, vote counts, and
popularity are retained on the table for the labeled post-release comparison
only; the feature builder does not read them unless that comparison is requested.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CPI_TARGET_YEAR,
    GENRES,
    HIT_MULTIPLE,
    MIN_NOMINAL_BUDGET,
    MIN_NOMINAL_REVENUE,
    TOP_CAST,
)
from src.cpi import to_target_dollars


def parse_json_list(value: Any) -> list[dict]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def names_from_json(value: Any, key: str = "name") -> list[str]:
    names = []
    for item in parse_json_list(value):
        name = item.get(key)
        if name:
            names.append(str(name))
    return names


def cast_ids_from_json(value: Any, limit: int = TOP_CAST) -> list[int | str]:
    people = parse_json_list(value)
    people.sort(key=lambda item: item.get("order", 10**6))
    ids: list[int | str] = []
    seen: set[int | str] = set()
    for item in people:
        person_id = item.get("id")
        if person_id is None:
            name = item.get("name")
            if not name:
                continue
            person_id = f"name:{name}"
        if person_id in seen:
            continue
        seen.add(person_id)
        ids.append(person_id)
        if len(ids) >= limit:
            break
    return ids


def director_id_from_json(value: Any) -> int | str | None:
    for item in parse_json_list(value):
        if item.get("job") == "Director" and (item.get("id") is not None or item.get("name")):
            return item["id"] if item.get("id") is not None else f"name:{item['name']}"
    return None


def collection_id_from_json(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, dict):
        payload = value
    elif isinstance(value, str) and value.strip() and value.strip() != "None":
        try:
            payload = json.loads(value)
        except json.JSONDecodeError:
            return None
    else:
        return None
    if isinstance(payload, dict) and payload.get("id") is not None:
        return int(payload["id"])
    return None


def _record_funnel(funnel: list[dict], step: str, frame: pd.DataFrame, note: str = "") -> None:
    funnel.append({"step": step, "n": int(len(frame)), "note": note})


def load_movies_and_credits(movies_path, credits_path) -> tuple[pd.DataFrame, list[dict]]:
    """Return the cleaned modeling table and a row-count funnel."""
    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)
    funnel: list[dict] = []
    _record_funnel(funnel, "movies file", movies, "Raw tmdb_5000_movies.csv rows.")
    _record_funnel(funnel, "credits file", credits, "Raw tmdb_5000_credits.csv rows.")

    credits = credits.rename(columns={"movie_id": "id"})
    keep_credit_cols = ["id", "cast", "crew"]
    merged = movies.merge(credits[keep_credit_cols], on="id", how="left", validate="one_to_one")
    _record_funnel(funnel, "merged on movie id", merged)

    frame = pd.DataFrame(
        {
            "id": merged["id"].astype(int),
            "title": merged["title"].fillna(merged.get("original_title", "")).astype(str),
            "release_date": pd.to_datetime(merged["release_date"], errors="coerce"),
            "budget": pd.to_numeric(merged["budget"], errors="coerce"),
            "revenue": pd.to_numeric(merged["revenue"], errors="coerce"),
            "runtime": pd.to_numeric(merged["runtime"], errors="coerce"),
            "original_language": merged["original_language"].fillna("unk").astype(str),
            "overview": merged["overview"].fillna("").astype(str),
            "genres": merged["genres"].map(names_from_json),
            "keywords": merged["keywords"].map(names_from_json),
            "companies": merged["production_companies"].map(names_from_json),
            "cast_ids": merged["cast"].map(cast_ids_from_json),
            "director_id": merged["crew"].map(director_id_from_json),
            "vote_average": pd.to_numeric(merged["vote_average"], errors="coerce"),
            "vote_count": pd.to_numeric(merged["vote_count"], errors="coerce"),
            "popularity": pd.to_numeric(merged["popularity"], errors="coerce"),
            "status": merged["status"].fillna("").astype(str) if "status" in merged.columns else "",
        }
    )
    if "belongs_to_collection" in merged.columns:
        frame["collection_id"] = merged["belongs_to_collection"].map(collection_id_from_json)
    else:
        # This Kaggle extract has no collection field. The column is kept so the
        # franchise rule can use it when a mirror includes the field.
        frame["collection_id"] = None
        funnel.append(
            {
                "step": "collection field",
                "n": 0,
                "note": "belongs_to_collection is not in the TMDB 5000 movies file. Franchise uses keywords and prior titles.",
            }
        )

    frame = frame.dropna(subset=["release_date"]).copy()
    _record_funnel(funnel, "dated releases", frame, "Dropped rows with no parseable release date.")

    if "status" in frame.columns:
        released = frame["status"].isin(["Released", ""])
        frame = frame.loc[released].copy()
        _record_funnel(funnel, "released status", frame, "Dropped rumored and post-production rows.")

    money = (frame["budget"] >= MIN_NOMINAL_BUDGET) & (frame["revenue"] >= MIN_NOMINAL_REVENUE)
    frame = frame.loc[money].copy()
    _record_funnel(
        funnel,
        "reported budget and revenue",
        frame,
        f"Kept nominal budget >= {MIN_NOMINAL_BUDGET:.0f} and revenue >= {MIN_NOMINAL_REVENUE:.0f}.",
    )

    frame["runtime"] = frame["runtime"].where(frame["runtime"] > 0)
    frame["release_year"] = frame["release_date"].dt.year.astype(int)
    frame["budget_real"] = [
        to_target_dollars(amount, int(year))
        for amount, year in zip(frame["budget"], frame["release_year"], strict=True)
    ]
    frame["revenue_real"] = [
        to_target_dollars(amount, int(year))
        for amount, year in zip(frame["revenue"], frame["release_year"], strict=True)
    ]
    frame["is_hit"] = (frame["revenue"] >= HIT_MULTIPLE * frame["budget"]).astype(int)
    # Keep only genres in the fixed list so a stray label cannot invent a column.
    allowed = set(GENRES)
    frame["genres"] = frame["genres"].map(lambda names: [name for name in names if name in allowed])
    frame = frame.sort_values(["release_date", "id"]).reset_index(drop=True)
    frame.attrs["cpi_target_year"] = CPI_TARGET_YEAR
    frame.attrs["funnel"] = funnel
    return frame, funnel
