"""Fetch the TMDB 5000 CSVs.

Order of attempts:
1. Files already present in data/raw/.
2. The official Kaggle dataset, if a Kaggle API token is configured.
3. Pinned third-party mirrors of the same Kaggle files, so a machine without
   Kaggle credentials can still reproduce the pipeline.

The canonical citation is the Kaggle dataset
https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
(tmdb_5000_movies.csv and tmdb_5000_credits.csv). The CSVs are gitignored.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from src.config import CREDITS_FILENAME, DATA_RAW, MOVIES_FILENAME

# Mirrors are byte-level copies of the Kaggle extract used when the API is absent.
MOVIE_MIRRORS = [
    "https://raw.githubusercontent.com/rengalv/Movies-Data-Analysis-Grab-a-Popcorn/master/tmdb_5000_movies.csv",
    "https://github.com/vamshi121/TMDB-5000-Movie-Dataset/raw/refs/heads/main/tmdb_5000_movies.csv",
]
CREDIT_MIRRORS = [
    "https://raw.githubusercontent.com/harshitcodes/tmdb_movie_data_analysis/master/tmdb-5000-movie-dataset/tmdb_5000_credits.csv",
]

MOVIE_COLUMNS = {
    "id",
    "title",
    "budget",
    "revenue",
    "release_date",
    "genres",
    "keywords",
    "overview",
    "production_companies",
    "original_language",
    "runtime",
    "popularity",
    "vote_average",
    "vote_count",
}
CREDIT_COLUMNS = {"movie_id", "cast", "crew"}


def _validate(path: Path, kind: str) -> bool:
    if not path.exists() or path.stat().st_size < 1_000_000:
        return False
    try:
        frame = pd.read_csv(path, nrows=5)
    except Exception:
        return False
    required = MOVIE_COLUMNS if kind == "movies" else CREDIT_COLUMNS
    if not required.issubset(set(frame.columns)):
        return False
    full = pd.read_csv(path, usecols=["id"] if kind == "movies" else ["movie_id"])
    return len(full) >= 4800


def _download(urls: list[str], dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    for url in urls:
        try:
            print(f"  downloading {url}")
            urlretrieve(url, tmp)
            tmp.replace(dest)
            return True
        except Exception as exc:
            print(f"  mirror failed: {exc}")
            if tmp.exists():
                tmp.unlink()
    return False


def _try_kaggle(dest_dir: Path) -> bool:
    has_token = (Path.home() / ".kaggle" / "kaggle.json").exists() or (
        os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    )
    if not has_token:
        return False
    kaggle = shutil.which("kaggle")
    cmd = (
        [kaggle]
        if kaggle
        else [sys.executable, "-m", "kaggle"]
    )
    cmd += [
        "datasets",
        "download",
        "-d",
        "tmdb/tmdb-movie-metadata",
        "-p",
        str(dest_dir),
        "--unzip",
    ]
    print("Trying the Kaggle API (tmdb/tmdb-movie-metadata)...")
    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"  Kaggle API unavailable: {exc}")
        return False
    zip_path = dest_dir / "tmdb-movie-metadata.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(dest_dir)
        zip_path.unlink()
    return True


def ensure_raw_data(raw_dir: Path | None = None) -> tuple[Path, Path]:
    """Return paths to the two CSVs, downloading them if necessary."""
    raw_dir = Path(raw_dir) if raw_dir is not None else DATA_RAW
    raw_dir.mkdir(parents=True, exist_ok=True)
    movies = raw_dir / MOVIES_FILENAME
    credits = raw_dir / CREDITS_FILENAME

    if _validate(movies, "movies") and _validate(credits, "credits"):
        print(f"Using existing files in {raw_dir}")
        return movies, credits

    _try_kaggle(raw_dir)
    if not _validate(movies, "movies"):
        print("Movies CSV not available via Kaggle. Trying pinned mirrors...")
        _download(MOVIE_MIRRORS, movies)
    if not _validate(credits, "credits"):
        print("Credits CSV not available via Kaggle. Trying pinned mirrors...")
        _download(CREDIT_MIRRORS, credits)

    if _validate(movies, "movies") and _validate(credits, "credits"):
        print(f"Data ready in {raw_dir}")
        return movies, credits

    raise SystemExit(
        "Could not find the TMDB 5000 files.\n"
        "Option A — Kaggle API (canonical):\n"
        "  1. Create an API token at https://www.kaggle.com/settings\n"
        "  2. Save it to ~/.kaggle/kaggle.json (chmod 600)\n"
        "  3. pip install kaggle\n"
        "  4. Re-run `make all` or `python -m src.download`\n"
        "Option B — manual download:\n"
        "  Download tmdb_5000_movies.csv and tmdb_5000_credits.csv from\n"
        "  https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata\n"
        f"  and place both files in {raw_dir}/.\n"
        "The CSVs are gitignored and are not committed."
    )


def main() -> None:
    ensure_raw_data()


if __name__ == "__main__":
    main()
