"""Measure what prices did after each alert, and compare with doing nothing clever.

An alert comes after the close, so the first price anyone could get is the next
trading day's open. Every change is measured from that open to a later open.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from news_alerts.models import Alert

from .data import CHECK_ZONE

HORIZONS = {"1 day": 1, "1 week": 5, "1 month": 21}  # in trading days
ENOUGH_ALERTS = 30


def _changes_by_ticker(prices: pd.DataFrame, start=None) -> dict[str, pd.DataFrame]:
    """For each ticker, the later change for an alert on each of its days."""
    result = {}
    for ticker, bars in prices.groupby("ticker"):
        opens = bars.set_index("date")["open"].sort_index()
        entry = opens.shift(-1)
        table = pd.DataFrame(
            {name: opens.shift(-1 - days) / entry - 1 for name, days in HORIZONS.items()}
        )
        result[ticker] = table if start is None else table[table.index >= pd.Timestamp(start)]
    return result


def outcomes(alerts: list[Alert], prices: pd.DataFrame) -> pd.DataFrame:
    """One row per alert. A change is empty when the prices end too soon."""
    changes = _changes_by_ticker(prices)
    rows = []
    for a in alerts:
        day = pd.Timestamp(a.as_of).tz_convert(CHECK_ZONE).tz_localize(None).normalize()
        table = changes.get(a.ticker)
        # The stock may not have traded that day, so start from its last trading day.
        position = -1 if table is None else table.index.searchsorted(day, side="right") - 1
        found = position >= 0
        rows.append(
            {
                "day": day,
                "ticker": a.ticker,
                "action": a.suggest,
                "rule": a.rule,
                "reason": a.reason,
                **{h: float(table[h].iloc[position]) if found else np.nan for h in HORIZONS},
            }
        )
    columns = ["day", "ticker", "action", "rule", "reason", *HORIZONS]
    return pd.DataFrame(rows, columns=columns)


def separate_count(scored: pd.DataFrame, prices: pd.DataFrame, horizon: str) -> int:
    """Alerts whose time spans don't overlap for the same ticker.

    Five alerts on one stock in one week share most of the same month, so for
    the 1 month result they are close to one piece of evidence, not five.
    """
    total = 0
    known = scored.dropna(subset=[horizon])
    for ticker, group in known.groupby("ticker"):
        days = pd.Index(prices.loc[prices["ticker"] == ticker, "date"].sort_values())
        free_from = -1
        for position in sorted(days.get_indexer(group["day"], method="ffill")):
            if position >= free_from:
                total += 1
                free_from = position + HORIZONS[horizon]
    return total


@dataclass(frozen=True)
class Comparison:
    action: str
    horizon: str
    alerts: int  # alerts with a known result
    separate: int
    average: float
    right: float  # share that moved the way the alert hoped
    holding: float
    random: float
    random_as_good: float  # share of random tries that did as well or better

    @property
    def too_few(self) -> bool:
        return self.separate < ENOUGH_ALERTS


def _holding_pace(prices: pd.DataFrame, ticker: str, days: int, start) -> float:
    """Growth over `days` at the steady pace of holding for the whole period."""
    bars = prices[prices["ticker"] == ticker]
    if start is not None:
        bars = bars[bars["date"] >= pd.Timestamp(start)]
    opens = bars.sort_values("date")["open"].to_numpy()
    return (opens[-1] / opens[0]) ** (days / (len(opens) - 1)) - 1


def compare(
    scored: pd.DataFrame, prices: pd.DataFrame, start=None, tries: int = 2000, seed: int = 0
) -> list[Comparison]:
    """Compare alerts with holding the same stocks and with random days.

    Each random try takes the same number of days for each ticker as the alerts.
    """
    rng = np.random.default_rng(seed)
    changes = _changes_by_ticker(prices, start)
    result = []
    for action, group in scored.groupby("action"):
        for horizon, days in HORIZONS.items():
            known = group.dropna(subset=[horizon])
            if known.empty:
                continue
            totals = np.zeros(tries)
            held = 0.0
            for ticker, count in known["ticker"].value_counts().items():
                pool = changes[ticker][horizon].dropna().to_numpy()
                totals += pool[rng.integers(0, len(pool), size=(tries, count))].sum(axis=1)
                held += count * _holding_pace(prices, ticker, days, start)
            random_averages = totals / len(known)
            average = known[horizon].mean()
            sign = 1 if action == "buy" else -1
            result.append(
                Comparison(
                    action=action,
                    horizon=horizon,
                    alerts=len(known),
                    separate=separate_count(group, prices, horizon),
                    average=average,
                    right=float((sign * known[horizon] > 0).mean()),
                    holding=held / len(known),
                    random=float(random_averages.mean()),
                    random_as_good=float((sign * random_averages >= sign * average).mean()),
                )
            )
    return result


def holding_totals(prices: pd.DataFrame, start=None) -> dict[str, float]:
    """Total change per ticker from the first open to the last open."""
    if start is not None:
        prices = prices[prices["date"] >= pd.Timestamp(start)]
    opens = prices.sort_values("date").groupby("ticker")["open"]
    return (opens.last() / opens.first() - 1).to_dict()
