"""The plain data passed between the story reader, the rules and the app."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone

EVENTS = (
    "profit_forecast_cut",
    "profit_forecast_raised",
    "results_missed",
    "results_beat",
    "dividend_cut",
    "dividend_raised",
    "takeover",
    "legal_or_regulatory",
    "leadership_change",
    "product_news",
    "other",
)
SENTIMENTS = ("good", "bad", "neutral")


def as_utc(value: datetime | str) -> datetime:
    """Read a time as UTC. A time without a zone is taken to be UTC already."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class Story:
    title: str
    source: str
    published: datetime
    url: str
    symbol: str
    text: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "Story":
        missing = [k for k in ("title", "source", "published", "url", "symbol") if not data.get(k)]
        if missing:
            raise ValueError(f"A story is missing: {', '.join(missing)}")
        return cls(
            title=str(data["title"]).strip(),
            source=str(data["source"]).strip(),
            published=as_utc(data["published"]),
            url=str(data["url"]).strip(),
            symbol=str(data["symbol"]).strip().upper(),
            text=str(data.get("text") or "").strip(),
        )


@dataclass(frozen=True)
class Facts:
    company: str
    event: str
    sentiment: str

    def __post_init__(self):
        if self.event not in EVENTS:
            raise ValueError(f"Unknown event type: {self.event!r}")
        if self.sentiment not in SENTIMENTS:
            raise ValueError(f"Unknown sentiment: {self.sentiment!r}")


@dataclass(frozen=True)
class ReadStory:
    """A story together with the facts read from it."""

    story: Story
    facts: Facts


@dataclass(frozen=True)
class DailyClose:
    day: date
    close: float


@dataclass(frozen=True)
class Alert:
    ticker: str
    suggest: str  # "buy" or "sell": what to consider, never an order
    rule: str
    reason: str
    as_of: datetime
    price_change_pct: float | None  # None when there were too few prices to work it out
    story: Story
    facts: Facts
