"""Recent news stories for a list of stock symbols, from Yahoo Finance.

    from stock_news import get_news
    result = get_news(["AAPL", "SAP.DE"], max_age_days=3)
    for story in result.stories:   # newest first
        print(story.published, story.symbols, story.title, story.link)
    for symbol, error in result.errors.items():
        print("could not check", symbol, error.kind)

A symbol in `errors` was NOT checked, or not successfully. That is different from
a symbol which was checked and has no news, so alerts should not treat it as quiet.

Privacy: the only thing taken from the caller and sent out is the symbol. Anything
that does not look like a symbol raises ValueError before any request is made, so
never pass holdings, amounts or notes.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

import yfinance as yf
from yfinance.exceptions import YFRateLimitError

_SYMBOL = re.compile(r"\^?[A-Z0-9][A-Z0-9.\-=]{0,14}")
# Copies of one story are published close together. The same headline weeks apart
# ("Stock market today") is a different story.
_SAME_TITLE_WINDOW = timedelta(days=2)


@dataclass(frozen=True)
class Story:
    title: str
    source: str
    published: datetime | None  # UTC; None if Yahoo gave no usable time
    link: str
    symbols: tuple[str, ...]  # requested symbols whose feed carried this story
    summary: str = ""
    tagged_symbols: tuple[str, ...] = ()  # companies Yahoo says the story is about

    def to_dicts(self) -> list[dict]:
        """One dict per symbol, in the shape that the alerts' Story.from_dict() reads.

        Empty for a story without a time, because the alerts need one.
        """
        if self.published is None:
            return []
        return [
            {
                "title": self.title,
                "source": self.source,
                "published": self.published.isoformat(),
                "url": self.link,
                "symbol": symbol,
                "text": self.summary,
            }
            for symbol in self.symbols
        ]


@dataclass(frozen=True)
class NewsError:
    kind: str  # "rate_limited", "network" or "bad_response"
    message: str


@dataclass
class NewsResult:
    stories: list[Story] = field(default_factory=list)
    errors: dict[str, NewsError] = field(default_factory=dict)


def clean_symbols(symbols: str | Iterable[str]) -> list[str]:
    """Upper-case and de-duplicate symbols; raise ValueError for anything else."""
    if isinstance(symbols, str):
        symbols = [symbols]
    if isinstance(symbols, Mapping):
        raise ValueError("Pass a list of symbols, not a mapping of holdings")
    cleaned = []
    for symbol in symbols:
        text = symbol.strip().upper() if isinstance(symbol, str) else ""
        # A bare number is far more likely to be an amount than a symbol. Numeric
        # Yahoo symbols always carry an exchange suffix, such as 0700.HK.
        if not _SYMBOL.fullmatch(text) or re.fullmatch(r"[\d.\-]+", text):
            raise ValueError("Not a stock symbol; nothing was sent")
        cleaned.append(text)
    return list(dict.fromkeys(cleaned))


class _FeedErrors(logging.Handler):
    """yfinance logs an unreadable reply and returns []; this tells it from no news."""

    def __init__(self, symbol: str):
        super().__init__(logging.ERROR)
        self.symbol = symbol
        self.message = ""

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        if text.lstrip().startswith(f"{self.symbol}:"):
            self.message = text.strip()


class BadResponse(Exception):
    """Yahoo answered, but not with a news list."""


def fetch_list(symbol: str, count: int, tab: str) -> list[dict]:
    """One of Yahoo's lists for a symbol, as yfinance's article dicts, unchanged."""
    logger = logging.getLogger("yfinance")
    errors = _FeedErrors(symbol)
    logger.addHandler(errors)
    try:
        items = yf.Ticker(symbol).get_news(count=count, tab=tab)
    finally:
        logger.removeHandler(errors)
    if errors.message:
        raise BadResponse(errors.message)
    if not isinstance(items, list):
        raise BadResponse(f"{symbol}: expected a list of stories")
    return items


def fetch_raw(symbol: str, count: int = 100) -> list[dict]:
    """Yahoo's press releases and news for a symbol, up to `count` of each.

    Both are read because company announcements can take a day to show up in the
    news list, and then only as commentary.
    """
    return fetch_list(symbol, count, "press releases") + fetch_list(symbol, count, "news")


def _time(value: object) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_story(item: object, symbol: str) -> Story | None:
    """Turn one article dict into a Story, or None without a title and web link."""
    content = item.get("content") if isinstance(item, dict) else None
    if not isinstance(content, dict):
        return None
    title = " ".join(str(content.get("title") or "").split())
    link = ""
    for key in ("canonicalUrl", "clickThroughUrl"):
        url = (content.get(key) or {}).get("url") or ""
        if urlsplit(url).scheme in ("http", "https"):
            link = url
            break
    if not title or not link:
        return None
    tickers = (content.get("finance") or {}).get("stockTickers") or []
    return Story(
        title=title,
        source=(content.get("provider") or {}).get("displayName") or "Unknown",
        published=_time(content.get("pubDate") or content.get("displayTime")),
        link=link,
        symbols=(symbol,),
        summary=" ".join(str(content.get("summary") or "").split()),
        tagged_symbols=tuple(t["symbol"] for t in tickers if t and t.get("symbol")),
    )


def _link_key(link: str) -> str:
    parts = urlsplit(link)
    # Some publishers put the article id in the query, so drop only tracking.
    query = "&".join(
        p for p in parts.query.split("&")
        if p and not re.match(r"(utm_|\.?tsrc=|guc|ncid=|src=)", p)
    )
    host = parts.netloc.lower().removeprefix("www.")
    return f"{host}{parts.path.rstrip('/')}?{query}"


def merge_duplicates(stories: Iterable[Story]) -> list[Story]:
    """Keep each story once, newest first, listing every symbol it appeared under."""
    kept: list[Story] = []
    by_link: dict[str, int] = {}
    by_title: dict[str, list[int]] = {}
    for story in stories:
        link, title = _link_key(story.link), story.title.casefold()
        index = by_link.get(link)
        if index is None and story.published:
            for i in by_title.get(title, []):
                other = kept[i].published
                if other and abs(other - story.published) <= _SAME_TITLE_WINDOW:
                    index = i
                    break
        if index is None:
            index = len(kept)
            kept.append(story)
            by_title.setdefault(title, []).append(index)
        else:
            old = kept[index]
            kept[index] = replace(
                old,
                symbols=tuple(dict.fromkeys(old.symbols + story.symbols)),
                tagged_symbols=tuple(dict.fromkeys(old.tagged_symbols + story.tagged_symbols)),
            )
        by_link[link] = index
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    return sorted(kept, key=lambda s: s.published or oldest, reverse=True)


def get_news(
    symbols: str | Iterable[str],
    *,
    per_symbol: int = 100,
    max_age_days: float | None = None,
    retries: int = 2,
    pause: float = 0.5,
    fetch=fetch_raw,
    sleep=time.sleep,
) -> NewsResult:
    """Fetch recent stories for each symbol. Failures are reported, never raised.

    `per_symbol` applies to news and to press releases separately. Yahoo returns
    newest first, and 100 stories can cover under two days for the
    busiest companies, so read at least daily.

    With `max_age_days`, older stories and stories without a time are left out.
    Failed requests are retried after 2, 4, ... seconds. If Yahoo is still rate
    limiting after that, the remaining symbols are not requested at all.
    """
    wanted = clean_symbols(symbols)
    result = NewsResult()
    found: list[Story] = []
    for position, symbol in enumerate(wanted):
        if position:
            sleep(pause)
        error = None
        for attempt in range(retries + 1):
            if attempt:
                sleep(2**attempt)
            try:
                items = fetch(symbol, per_symbol)
                error = None
                break
            except YFRateLimitError as exc:
                error = NewsError("rate_limited", str(exc))
            except BadResponse as exc:
                error = NewsError("bad_response", str(exc))
            except Exception as exc:  # yfinance passes on several HTTP libraries' errors
                error = NewsError("network", f"{type(exc).__name__}: {exc}")
        if error:
            result.errors[symbol] = error
            if error.kind == "rate_limited":
                for skipped in wanted[position + 1 :]:
                    result.errors[skipped] = NewsError(
                        "rate_limited", "Not requested: Yahoo was already rate limiting"
                    )
                break
            continue
        found += [s for s in (parse_story(i, symbol) for i in items) if s]

    if max_age_days is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
        found = [s for s in found if s.published and s.published >= cutoff]
    result.stories = merge_duplicates(found)
    return result
