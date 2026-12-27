"""Recent Yahoo stories about the stocks being watched, ready for the rules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import stock_news

from .companies import Companies
from .models import Story

# Yahoo stops at 170 stories or fewer, however many are asked for. A list shorter than
# FULL_LIST is taken to be everything there is.
MOST_STORIES = 300
FULL_LIST = 50

_PROBLEMS = {
    "rate_limited": "Yahoo is limiting requests, try again later",
    "network": "Yahoo could not be reached",
    "bad_response": "Yahoo sent a reply that could not be read",
}


@dataclass
class LiveNews:
    stories: list[Story] = field(default_factory=list)
    unrelated: int = 0  # left out because the headline does not name the company
    notes: list[str] = field(default_factory=list)


def load_news(symbols: Sequence[str], since: datetime, companies: Companies, fetch_list=None, **options) -> LiveNews:
    """Get news and press releases since a time. Only the symbols are sent to Yahoo."""
    fetch_list = fetch_list or stock_news.fetch_list
    cut_short: dict[str, float] = {}

    def fetch(symbol: str, count: int) -> list[dict]:
        news = fetch_list(symbol, count, "news")
        times = [s.published for s in (stock_news.parse_story(i, symbol) for i in news) if s and s.published]
        if len(news) >= FULL_LIST and times and min(times) > since:
            cut_short[symbol] = (datetime.now(timezone.utc) - min(times)) / timedelta(days=1)
        return fetch_list(symbol, count, "press releases") + news

    result = stock_news.get_news(symbols, per_symbol=MOST_STORIES, fetch=fetch, **options)

    live = LiveNews()
    for story in result.stories:
        if story.published is None or story.published < since:
            continue
        for item in story.to_dicts():
            if companies.headline_names(item["symbol"], story.title):
                live.stories.append(Story.from_dict(item))
            else:
                live.unrelated += 1

    for kind, problem in _PROBLEMS.items():
        failed = [symbol for symbol, error in result.errors.items() if error.kind == kind]
        if failed:
            live.notes.append(f"News was NOT checked for {', '.join(failed)}: {problem}.")
    if cut_short:
        reach = ", ".join(f"{symbol} ({days:.1f} days)" for symbol, days in cut_short.items())
        live.notes.append(f"Yahoo's news list did not go back far enough for {reach}. Check at least once a day.")
    return live
