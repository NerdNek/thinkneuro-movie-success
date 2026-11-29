"""Inflation adjustment to a common CPI-U year.

1947–2016 values are annual means of FRED series CPIAUCSL (monthly, seasonally
adjusted, 1982–84 = 100). 1913–1946 values are the historical U.S. BLS CPI-U
annual averages, used only for the small number of films released before the
FRED monthly series begins. The series is vendored so the pipeline does not
need a network connection at runtime.
"""

from __future__ import annotations

import json

from src.config import CPI_PATH, CPI_TARGET_YEAR

_CACHE: dict | None = None


def load_cpi() -> dict:
    global _CACHE
    if _CACHE is None:
        payload = json.loads(CPI_PATH.read_text())
        values = {int(year): float(level) for year, level in payload["values"].items()}
        _CACHE = {
            "target_year": int(payload.get("target_year", CPI_TARGET_YEAR)),
            "values": values,
            "notes": payload.get("notes", ""),
        }
    return _CACHE


def cpi_level(year: int) -> float:
    """CPI-U level for `year`, using the nearest available year if needed."""
    values = load_cpi()["values"]
    if year in values:
        return values[year]
    years = sorted(values)
    nearest = min(years, key=lambda item: abs(item - year))
    return values[nearest]


def inflation_factor(year: int, target_year: int | None = None) -> float:
    """Multiply a nominal dollar of `year` to express it in `target_year` dollars."""
    target = CPI_TARGET_YEAR if target_year is None else target_year
    level = cpi_level(year)
    if level <= 0:
        raise ValueError(f"Non-positive CPI for {year}")
    return cpi_level(target) / level


def to_target_dollars(amount: float, year: int, target_year: int | None = None) -> float:
    return float(amount) * inflation_factor(year, target_year)
