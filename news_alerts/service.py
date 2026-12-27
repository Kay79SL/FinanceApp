"""Gather the inputs, read the stories and check the rules for the Alerts tab."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .companies import Companies
from .live import LiveNews, load_news
from .models import Alert, DailyClose, Facts, ReadStory, Story, as_utc
from .reader import KeywordReader, OllamaReader, Reader, ReaderUnavailable, StoryNotUnderstood
from .rules import check_rules, load_rules, price_change_pct

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
SAMPLES_DIR = PACKAGE_DIR / "samples"
SAMPLE_TIME = datetime(2026, 1, 14, 22, tzinfo=timezone.utc)
DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"

PriceLoader = Callable[[str, date, date], Sequence[DailyClose]]
NewsLoader = Callable[[Sequence[str], datetime, Companies], LiveNews]
Progress = Callable[[str], None]


class SetupError(ValueError):
    """Something in the setup or the private files needs fixing."""


@dataclass(frozen=True)
class Settings:
    private_dir: Path | None = None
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
    source: str = ""
    unrelated: int = 0  # live stories left out because their headline names another company or none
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


def _load_tickers(path: Path) -> list[str]:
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


def read_stories(
    reader: Reader, stories: Sequence[Story], progress: Progress = lambda text: None
) -> tuple[list[ReadStory], int]:
    """Return the stories with their facts, and how many could not be understood."""
    done, failed = [], 0
    for number, story in enumerate(stories, start=1):
        progress(f"Reading story {number} of {len(stories)}...")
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
    load_news: NewsLoader = load_news,
    progress: Progress = lambda text: None,
) -> Report:
    notes = []
    folder = settings.private_dir
    planner = list(portfolio_tickers)
    is_sample = folder is None and not planner
    source = SAMPLES_DIR if is_sample else folder

    def own(name: str) -> Path | None:
        return source / name if source and (source / name).exists() else None

    rules = [r for r in load_rules(own("rules.toml") or PACKAGE_DIR / "rules.toml") if r.enabled]
    longest = timedelta(days=max((r.max_story_age_days for r in rules), default=0))
    holdings_file, watchlist_file, stories_file = own("holdings.json"), own("watchlist.json"), own("stories.json")
    holdings = _load_tickers(holdings_file) if holdings_file else planner
    if not holdings:
        notes.append("You have no holdings listed, so rules about stocks you own cannot fire.")

    # Fixed date, so the samples give the same alerts whenever the app is opened.
    as_of = SAMPLE_TIME if is_sample else as_utc(now or datetime.now(timezone.utc))
    unrelated = 0
    if stories_file:
        stories = _load_stories(stories_file)
        news_source = "stories.json"
        if not is_sample:
            notes.append("Stories came from your stories.json. Remove or rename that file to use live Yahoo news.")
    else:
        progress("Getting news from Yahoo...")
        companies = Companies()
        watched = holdings + (_load_tickers(watchlist_file) if watchlist_file else [])
        symbols, skipped = companies.split_us(watched)
        holdings = companies.split_us(holdings)[0]
        if skipped:
            notes.append(f"Not checked, because they are not in this app's list of US stocks: {', '.join(skipped)}.")
        live = load_news(symbols, as_of - longest, companies)
        stories, unrelated = live.stories, live.unrelated
        news_source = "Yahoo Finance"
        notes += live.notes

    recent = [s for s in stories if timedelta(0) <= as_of - s.published <= longest]

    reader = reader or OllamaReader(settings.model, settings.ollama_url)
    try:
        read, failed = read_stories(reader, recent, progress)
    except ReaderUnavailable as exc:
        notes.append(f"{exc} The simple keyword stand-in read the stories instead, and it misses a lot.")
        reader = KeywordReader()
        read, failed = read_stories(reader, recent, progress)
    if failed:
        notes.append(f"{failed} of {len(recent)} stories could not be understood and were skipped.")

    if is_sample:
        prices = _sample_prices()
    else:
        progress("Getting prices from Yahoo...")
        # Two weeks before the oldest story always includes a trading day before it.
        start = (as_of - longest - timedelta(days=14)).date()
        prices = {symbol: load_prices(symbol, start, as_of.date()) for symbol in sorted({s.symbol for s in recent})}

    if any(r.needs_price for r in rules):
        no_prices = sorted({s.symbol for s in recent if not prices.get(s.symbol)})
        waiting = sorted(
            {s.symbol for s in recent if price_change_pct(prices.get(s.symbol, ()), s, as_of) is None} - set(no_prices)
        )
        if no_prices:
            notes.append(f"Could not get prices for {', '.join(no_prices)}, so rules with a price limit were skipped there.")
        if waiting:
            notes.append(
                f"Some news on {', '.join(waiting)} is newer than the latest price, "
                "so rules with a price limit skipped those stories for now."
            )

    return Report(
        alerts=check_rules(rules, read, prices, holdings, as_of),
        is_sample=is_sample,
        as_of=as_of,
        reader=reader.name,
        stories_checked=len(read),
        source=news_source,
        unrelated=unrelated,
        notes=notes,
    )
