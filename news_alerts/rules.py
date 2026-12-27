"""Load the rules file and check stories and prices against it.

check_rules() is pure. It does not use the network, the disk or today's date,
so the same call works for live alerts and for replaying a past day.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime, timedelta
from pathlib import Path

from .models import EVENTS, SENTIMENTS, Alert, DailyClose, ReadStory, Story, as_utc

# The apps load prices from 14 calendar days before the oldest story, which always covers this.
MOST_DAYS_BEFORE = 5


class RulesError(ValueError):
    """The rules file has a mistake. The message says where."""


@dataclass(frozen=True)
class Rule:
    name: str
    suggest: str
    events: tuple[str, ...] = ()
    sentiment: str | None = None
    owned: bool | None = None
    price_falls_more_than: float | None = None
    price_rises_more_than: float | None = None
    price_days_before: int = 0
    max_story_age_days: float = 3
    cooldown_days: float = 7
    enabled: bool = True

    @property
    def needs_price(self) -> bool:
        return self.price_falls_more_than is not None or self.price_rises_more_than is not None


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_rule(data: dict, position: int) -> Rule:
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise RulesError(f"Rule {position} needs a name.")

    def fail(message: str):
        raise RulesError(f'Rule "{name}": {message}')

    # A misspelled condition must not be ignored: the rule would fire too often.
    unknown = sorted(set(data) - {f.name for f in fields(Rule)})
    if unknown:
        fail(f"unknown setting {', '.join(unknown)}.")
    if data.get("suggest") not in ("buy", "sell"):
        fail('suggest must be "buy" or "sell".')

    events = data.get("events", [])
    if not isinstance(events, list) or any(e not in EVENTS for e in events):
        fail(f"events must be a list using only: {', '.join(EVENTS)}.")
    if "sentiment" in data and data["sentiment"] not in SENTIMENTS:
        fail(f"sentiment must be one of: {', '.join(SENTIMENTS)}.")
    for key in ("owned", "enabled"):
        if key in data and not isinstance(data[key], bool):
            fail(f"{key} must be true or false.")
    for key in ("price_falls_more_than", "price_rises_more_than", "max_story_age_days", "cooldown_days"):
        if key in data and (not _is_number(data[key]) or data[key] < 0):
            fail(f"{key} must be a number, zero or more.")
    if "price_falls_more_than" in data and "price_rises_more_than" in data:
        fail("use price_falls_more_than or price_rises_more_than, not both.")
    days_before = data.get("price_days_before", 0)
    if type(days_before) is not int or not 0 <= days_before <= MOST_DAYS_BEFORE:
        fail(f"price_days_before must be a whole number from 0 to {MOST_DAYS_BEFORE}.")
    if "price_days_before" in data and not {"price_falls_more_than", "price_rises_more_than"} & set(data):
        fail("price_days_before needs price_falls_more_than or price_rises_more_than.")
    if not events and "sentiment" not in data:
        fail("add events or sentiment, or every story would match.")

    return Rule(**{**data, "name": name.strip(), "events": tuple(events)})


def parse_rules(text: str) -> list[Rule]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise RulesError(f"The rules file could not be read: {exc}") from exc
    unknown = sorted(set(data) - {"rule"})
    entries = data.get("rule", [])
    if unknown or not isinstance(entries, list):
        raise RulesError("Each rule must start with a line that says [[rule]].")
    rules = [_parse_rule(entry, i) for i, entry in enumerate(entries, start=1)]
    names = [r.name for r in rules]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise RulesError(f"Two rules share the name: {', '.join(repeated)}.")
    return rules


def load_rules(path: str | Path) -> list[Rule]:
    # utf-8-sig, because Notepad can add a byte-order mark.
    return parse_rules(Path(path).read_text(encoding="utf-8-sig"))


def _start_and_latest(
    prices: Sequence[DailyClose], story: Story, as_of: datetime, days_before: int
) -> tuple[DailyClose, DailyClose] | None:
    story_day = story.published.date()
    known = sorted((p for p in prices if p.day <= as_of.date()), key=lambda p: p.day)
    before = [p for p in known if p.day < story_day]
    if not before or known[-1].day < story_day:
        return None
    start = before[max(0, len(before) - 1 - days_before)]  # the first close, for a newly listed stock
    return (start, known[-1]) if start.close > 0 else None


def price_change_pct(
    prices: Sequence[DailyClose], story: Story, as_of: datetime, days_before: int = 0
) -> float | None:
    """Percent move from the last close before the story's day to the latest close.

    days_before starts that many trading days earlier, for news that arrives
    after the price has moved. Closes dated after as_of are ignored. Returns None
    if there is no close on or after the story's day yet, or none before it.
    """
    found = _start_and_latest(prices, story, as_of, days_before)
    return (found[1].close / found[0].close - 1) * 100 if found else None


def _story_matches(rule: Rule, item: ReadStory, owned: bool, as_of: datetime) -> bool:
    age = as_of - item.story.published
    return (
        timedelta(0) <= age <= timedelta(days=rule.max_story_age_days)
        and (not rule.events or item.facts.event in rule.events)
        and (rule.sentiment is None or item.facts.sentiment == rule.sentiment)
        and (rule.owned is None or rule.owned == owned)
    )


def _price_matches(rule: Rule, change: float | None) -> bool:
    if not rule.needs_price:
        return True
    if change is None:
        return False
    # Rounded so that a move of exactly 5% is not "more than 5%" by a float error.
    change = round(change, 6)
    if rule.price_falls_more_than is not None:
        return change < -rule.price_falls_more_than
    return change > rule.price_rises_more_than


def _reason(item: ReadStory, owned: bool, change: float | None, since: DailyClose | None) -> str:
    parts = [
        f"{item.facts.company}: {item.facts.event.replace('_', ' ')} ({item.facts.sentiment} news)",
        "you own it" if owned else "you do not own it",
    ]
    if change is not None and since is not None:
        direction = "down" if change < 0 else "up"
        parts.append(f"price {direction} {abs(change):.1f}% since the close on {since.day:%d %b}")
    return ", ".join(parts) + "."


def _in_cooldown(rule: Rule, ticker: str, as_of: datetime, history: Sequence[Alert]) -> bool:
    return any(
        past.rule == rule.name
        and past.ticker == ticker
        and timedelta(0) <= as_of - past.as_of < timedelta(days=rule.cooldown_days)
        for past in history
    )


def check_rules(
    rules: Iterable[Rule],
    stories: Iterable[ReadStory],
    prices: Mapping[str, Sequence[DailyClose]],
    holdings: Iterable[str],
    as_of: datetime,
    history: Sequence[Alert] = (),
) -> list[Alert]:
    """Return the alerts that are due at as_of.

    Anything later than as_of is ignored, so it is safe to pass a full history.
    A daily close counts on its own date, so use an as_of after the market has
    closed. A rule gives at most one alert per ticker, for the newest matching
    story. `history` holds earlier alerts, which the cooldown is checked against.
    """
    as_of = as_utc(as_of)
    held = {t.strip().upper() for t in holdings}
    newest_first = sorted(stories, key=lambda s: s.story.published, reverse=True)
    alerts = []
    for rule in rules:
        if not rule.enabled:
            continue
        done = set()
        for item in newest_first:
            ticker = item.story.symbol
            owned = ticker in held
            if ticker in done or not _story_matches(rule, item, owned, as_of):
                continue
            closes = prices.get(ticker, ())
            change = price_change_pct(closes, item.story, as_of, rule.price_days_before)
            if not _price_matches(rule, change) or _in_cooldown(rule, ticker, as_of, history):
                continue
            done.add(ticker)
            found = _start_and_latest(closes, item.story, as_of, rule.price_days_before)
            alerts.append(
                Alert(
                    ticker=ticker,
                    suggest=rule.suggest,
                    rule=rule.name,
                    reason=_reason(item, owned, change, found[0] if found else None),
                    as_of=as_of,
                    price_change_pct=change,
                    story=item.story,
                    facts=item.facts,
                )
            )
    return alerts
