"""Gather the inputs, read the stories and check the rules for the Alerts tab."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .models import Alert, DailyClose, Facts, ReadStory, Story, as_utc
from .reader import KeywordReader, OllamaReader, Reader, ReaderUnavailable, StoryNotUnderstood
from .rules import check_rules, load_rules, price_change_pct

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
SAMPLES_DIR = PACKAGE_DIR / "samples"
DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"

PriceLoader = Callable[[str, date, date], Sequence[DailyClose]]


class SetupError(ValueError):
    """Something in the setup or the private files needs fixing."""


@dataclass(frozen=True)
class Settings:
    private_dir: Path | None = None  # None means: show the made-up samples
    model: str = DEFAULT_MODEL
    ollama_url: str = DEFAULT_OLLAMA_URL

    @classmethod
    def from_env(cls) -> "Settings":
        folder = os.environ.get("FINANCE_PRIVATE_DIR", "").strip()
        return cls(
            private_dir=_private_dir(folder) if folder else None,
            model=os.environ.get("FINANCE_NEWS_MODEL", "").strip() or DEFAULT_MODEL,
            ollama_url=os.environ.get("FINANCE_OLLAMA_URL", "").strip() or DEFAULT_OLLAMA_URL,
        )


@dataclass
class Report:
    alerts: list[Alert]
    is_sample: bool
    as_of: datetime
    reader: str
    stories_checked: int
    notes: list[str] = field(default_factory=list)


def _private_dir(folder: str) -> Path:
    path = Path(folder).expanduser().resolve()
    if path.is_relative_to(REPO_DIR):
        raise SetupError(
            "FINANCE_PRIVATE_DIR points inside the app's own folder, where your files could be "
            "committed by mistake. Choose a folder outside it."
        )
    if not path.is_dir():
        raise SetupError(f"The private folder {path} does not exist.")
    return path


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise SetupError(f"{path.name} was not found in {path.parent}.") from exc
    except ValueError as exc:
        raise SetupError(f"{path.name} is not valid JSON: {exc}") from exc


def _load_stories(path: Path) -> list[Story]:
    data = _load_json(path)
    if not isinstance(data, list):
        raise SetupError(f"{path.name} must be a list of stories.")
    stories = []
    for number, item in enumerate(data, start=1):
        try:
            stories.append(Story.from_dict(item))
        except (ValueError, TypeError, AttributeError) as exc:
            raise SetupError(f"Story {number} in {path.name}: {exc}") from exc
    return stories


def _load_holdings(path: Path) -> list[str]:
    data = _load_json(path)
    if not isinstance(data, list) or not all(isinstance(h, dict) and h.get("Ticker") for h in data):
        raise SetupError(f'{path.name} must be a list of entries that each have a "Ticker".')
    return [str(h["Ticker"]) for h in data]


def _sample_prices() -> dict[str, list[DailyClose]]:
    data = _load_json(SAMPLES_DIR / "prices.json")
    return {
        ticker: [DailyClose(date.fromisoformat(day), close) for day, close in closes.items()]
        for ticker, closes in data.items()
    }


# Reading a story with a model takes seconds, so each story is read once per run of the app.
_facts_cache: dict[tuple[str, Story], Facts] = {}


def read_stories(reader: Reader, stories: Iterable[Story]) -> tuple[list[ReadStory], int]:
    """Return the stories with their facts, and how many could not be understood."""
    done, failed = [], 0
    for story in stories:
        key = (reader.name, story)
        if key not in _facts_cache:
            try:
                _facts_cache[key] = reader.read(story)
            except StoryNotUnderstood:
                failed += 1
                continue
        done.append(ReadStory(story, _facts_cache[key]))
    return done, failed


def run_check(
    settings: Settings,
    portfolio_tickers: Iterable[str],
    load_prices: PriceLoader,
    reader: Reader | None = None,
    now: datetime | None = None,
) -> Report:
    notes = []
    folder = settings.private_dir
    source = folder or SAMPLES_DIR

    own_rules = source / "rules.toml"
    rules = [r for r in load_rules(own_rules if own_rules.exists() else PACKAGE_DIR / "rules.toml") if r.enabled]
    stories = _load_stories(source / "stories.json")

    if folder is None:
        # Fixed date, so the samples give the same alerts whenever the app is opened.
        as_of = datetime(2026, 1, 14, 22, tzinfo=timezone.utc)
        holdings = _load_holdings(source / "holdings.json")
    else:
        as_of = as_utc(now or datetime.now(timezone.utc))
        own_holdings = source / "holdings.json"
        holdings = _load_holdings(own_holdings) if own_holdings.exists() else list(portfolio_tickers)
        if not holdings:
            notes.append("You have no holdings listed, so rules about stocks you own cannot fire.")

    longest = timedelta(days=max((r.max_story_age_days for r in rules), default=0))
    recent = [s for s in stories if timedelta(0) <= as_of - s.published <= longest]

    reader = reader or OllamaReader(settings.model, settings.ollama_url)
    try:
        read, failed = read_stories(reader, recent)
    except ReaderUnavailable as exc:
        notes.append(f"{exc} The simple keyword stand-in read the stories instead, and it misses a lot.")
        reader = KeywordReader()
        read, failed = read_stories(reader, recent)
    if failed:
        notes.append(f"{failed} of {len(recent)} stories could not be understood and were skipped.")

    if folder is None:
        prices = _sample_prices()
    else:
        # Two weeks before the oldest story always includes a trading day before it.
        start = (as_of - longest - timedelta(days=14)).date()
        prices = {s.symbol: load_prices(s.symbol, start, as_of.date()) for s in recent}

    if any(r.needs_price for r in rules):
        unpriced = sorted(
            {s.symbol for s in recent if price_change_pct(prices.get(s.symbol, ()), s, as_of) is None}
        )
        if unpriced:
            notes.append(
                f"No price since the news yet for {', '.join(unpriced)}, so rules with a price limit were skipped there."
            )

    return Report(
        alerts=check_rules(rules, read, prices, holdings, as_of),
        is_sample=folder is None,
        as_of=as_of,
        reader=reader.name,
        stories_checked=len(read),
        notes=notes,
    )
