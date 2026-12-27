"""Run the alert rules from news_alerts on one moment in the past."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

from news_alerts.models import Alert, DailyClose, Facts, ReadStory, Story
from news_alerts.rules import Rule, check_rules

from .data import DataError
from .engine import Checker, Known


def _read_story(row: dict) -> ReadStory:
    try:
        facts = Facts(
            company=row.get("company") or row["ticker"],
            event=row["event"].strip(),
            sentiment=row["sentiment"].strip(),
        )
    except ValueError as exc:
        raise DataError(f"Story {row['title']!r} ({row['published']}): {exc}.") from exc
    story = Story(
        title=row["title"],
        source=row.get("source", ""),
        published=row["published_at"].to_pydatetime(),
        url=row.get("url", ""),
        symbol=row["ticker"],
        text=row.get("text", ""),
    )
    return ReadStory(story, facts)


def check_stories(stories: pd.DataFrame) -> None:
    """Fail early if any story has an event or sentiment the rules don't know."""
    for row in stories.to_dict("records"):
        _read_story(row)


def rules_checker(rules: Sequence[Rule], owned: Iterable[str] = ()) -> Checker:
    rules = list(rules)
    owned = frozenset(owned)
    oldest = pd.Timedelta(days=max((r.max_story_age_days for r in rules), default=0))

    def check(known: Known) -> list[Alert]:
        # No rule can use an older story, so skip them to save time.
        recent = known.stories[known.stories["published_at"] >= known.as_of - oldest]
        if recent.empty:
            return []
        prices = {}
        for ticker in recent["ticker"].unique():
            bars = known.prices[known.prices["ticker"] == ticker]
            prices[ticker] = [
                DailyClose(day.date(), close) for day, close in zip(bars["date"], bars["close"])
            ]
        return check_rules(
            rules,
            [_read_story(row) for row in recent.to_dict("records")],
            prices,
            owned,
            known.as_of.to_pydatetime(),
            known.past_alerts,
        )

    return check
