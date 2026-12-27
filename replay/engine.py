"""Walk through the past one day at a time and collect the alerts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import pandas as pd

from news_alerts.models import Alert

from .data import check_moment


@dataclass(frozen=True)
class Known:
    """Everything that was known at one moment. Nothing later is in here."""

    as_of: pd.Timestamp
    day: pd.Timestamp
    stories: pd.DataFrame
    prices: pd.DataFrame
    past_alerts: tuple[Alert, ...] = field(default=())


Checker = Callable[[Known], Iterable[Alert]]


def replay(
    checker: Checker, stories: pd.DataFrame, prices: pd.DataFrame, start=None
) -> list[Alert]:
    """Ask `checker` for alerts at each day's close, oldest day first.

    The checker gets copies cut off at that moment, so it can't reach later rows.
    `start` skips checking before that date, but earlier data stays visible.
    """
    alerts: list[Alert] = []
    for day in prices["date"].drop_duplicates():
        if start is not None and day < pd.Timestamp(start):
            continue
        as_of = check_moment(day)
        known = Known(
            as_of=as_of,
            day=day,
            stories=stories.iloc[: stories["known_at"].searchsorted(as_of, side="right")].copy(),
            prices=prices.iloc[: prices["date"].searchsorted(day, side="right")].copy(),
            past_alerts=tuple(alerts),
        )
        for alert in checker(known):
            if alert.as_of != as_of:
                raise ValueError(f"The rule {alert.rule!r} dated an alert {alert.as_of}, not {as_of}.")
            alerts.append(alert)
    return alerts
