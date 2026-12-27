"""Load past stories and daily prices, and work out when each became known."""

from __future__ import annotations

from datetime import time
from zoneinfo import ZoneInfo

import pandas as pd

# Alerts are checked once a day, when the New York market closes. By then every
# exchange has closed for that date, and none has opened for the next one.
CHECK_TIME = time(16, 0)
CHECK_ZONE = ZoneInfo("America/New_York")

STORY_COLUMNS = ["published", "ticker", "title", "event", "sentiment"]
PRICE_COLUMNS = ["date", "ticker", "open", "close"]


class DataError(ValueError):
    """The input file can't be used; the message says why."""


def check_moment(day) -> pd.Timestamp:
    """The moment on this date when alerts are checked."""
    day = pd.Timestamp(day)
    return pd.Timestamp.combine(day.date(), CHECK_TIME).tz_localize(CHECK_ZONE)


def _story_times(published: str, row: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """When the story came out, and the first moment we can be sure it was known."""
    text = published.strip()
    try:
        stamp = pd.Timestamp(text)
    except ValueError:
        stamp = pd.NaT
    if pd.isna(stamp):
        raise DataError(f"Stories row {row}: can't read the date {published!r}.")
    if len(text) <= 10:
        # Only a date: the story may have come out late that evening, so treat
        # it as known from midnight at the end of that day.
        midnight = (stamp + pd.Timedelta(days=1)).tz_localize(CHECK_ZONE)
        return stamp.tz_localize("UTC") + pd.Timedelta(hours=12), midnight.tz_convert("UTC")
    if stamp.tzinfo is None:
        raise DataError(
            f"Stories row {row}: {published!r} has a time but no time zone. "
            "Write it like 2024-03-05T14:30:00Z, or give only the date."
        )
    return stamp.tz_convert("UTC"), stamp.tz_convert("UTC")


def _require(frame: pd.DataFrame, columns: list[str], what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise DataError(f"The {what} file has no column named: {', '.join(missing)}.")


def prepare_stories(frame: pd.DataFrame) -> pd.DataFrame:
    _require(frame, STORY_COLUMNS, "stories")
    out = frame.fillna("").astype(str)
    out["ticker"] = out["ticker"].str.strip().str.upper()
    times = [_story_times(p, i) for i, p in enumerate(out["published"], start=2)]
    out["published_at"] = pd.to_datetime([t[0] for t in times], utc=True)
    out["known_at"] = pd.to_datetime([t[1] for t in times], utc=True)
    return out.sort_values("known_at", kind="stable").reset_index(drop=True)


def prepare_prices(frame: pd.DataFrame) -> pd.DataFrame:
    _require(frame, PRICE_COLUMNS, "prices")
    out = frame.copy()
    out["ticker"] = out["ticker"].astype(str).str.strip().str.upper()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    for column in ("open", "close"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.dropna(subset=["date", "open", "close"])
    if out.empty:
        raise DataError("The prices file has no usable rows.")
    if (out[["open", "close"]] <= 0).any(axis=None):
        raise DataError("The prices file has a price of zero or below.")
    if out.duplicated(["ticker", "date"]).any():
        raise DataError("The prices file has the same ticker and date twice.")
    return out.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def load_stories(path) -> pd.DataFrame:
    return prepare_stories(pd.read_csv(path, dtype=str, keep_default_na=False))


def load_prices(path) -> pd.DataFrame:
    return prepare_prices(pd.read_csv(path, dtype={"ticker": str}, keep_default_na=False))


def download_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Daily prices from Yahoo Finance, adjusted for splits and dividends."""
    import yfinance as yf

    frames = []
    for ticker in tickers:
        raw = yf.download(
            ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False
        )
        if raw is None or raw.empty:
            raise DataError(f"Yahoo Finance returned no prices for {ticker}.")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.rename(columns=str.lower)
        columns = [c for c in ("open", "high", "low", "close", "volume") if c in raw.columns]
        frame = raw[columns].reset_index(names="date")
        frame["ticker"] = ticker
        frames.append(frame)
    return prepare_prices(pd.concat(frames, ignore_index=True))
