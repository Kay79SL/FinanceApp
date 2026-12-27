"""Turn the results into plain text."""

from __future__ import annotations

import pandas as pd

from .score import ENOUGH_ALERTS, HORIZONS, Comparison, holding_totals


def _pct(value: float) -> str:
    return "not known" if pd.isna(value) else f"{value:+.1%}"


def text_report(
    scored: pd.DataFrame,
    comparisons: list[Comparison],
    prices: pd.DataFrame,
    start=None,
    list_alerts: int = 20,
) -> str:
    days = prices["date"] if start is None else prices.loc[prices["date"] >= pd.Timestamp(start), "date"]
    lines = [
        f"Replayed {days.min():%Y-%m-%d} to {days.max():%Y-%m-%d}, "
        f"{prices['ticker'].nunique()} stocks.",
        f"Alerts: {len(scored)} "
        f"({(scored['action'] == 'buy').sum()} buy, {(scored['action'] == 'sell').sum()} sell).",
        "",
    ]
    if scored.empty:
        lines.append("No rule fired, so there is nothing to judge.")
        return "\n".join(lines)

    for action in ("buy", "sell"):
        rows = [c for c in comparisons if c.action == action]
        if not rows:
            continue
        hoped = "rise" if action == "buy" else "fall"
        lines.append(f"Average price change after a {action} alert (you hope for a {hoped}):")
        lines.append(
            f"  {'after':<8}{'alerts':>7}{'separate':>10}{'change':>9}{'holding':>9}"
            f"{'random':>9}{'right':>7}  random days did as well"
        )
        for c in rows:
            lines.append(
                f"  {c.horizon:<8}{c.alerts:>7}{c.separate:>10}{_pct(c.average):>9}"
                f"{_pct(c.holding):>9}{_pct(c.random):>9}{c.right:>7.0%}"
                f"  {c.random_as_good:.0%} of the time"
                + ("  TOO FEW TO JUDGE" if c.too_few else "")
            )
        lines.append("")

    waiting = [f"{int(scored[h].isna().sum())} at {h}" for h in HORIZONS if scored[h].isna().any()]
    if waiting:
        lines += [f"Left out because the prices end too soon: {', '.join(waiting)}.", ""]
    if any(c.too_few for c in comparisons):
        lines += [
            f"WARNING: rows marked TOO FEW TO JUDGE have under {ENOUGH_ALERTS} separate alerts.",
            "Their numbers can easily be luck. Don't act on them.",
            "",
        ]

    lines.append("Buying at the start and holding to the end:")
    lines += [f"  {t:<10}{_pct(v):>9}" for t, v in holding_totals(prices, start).items()]
    lines.append("")

    lines.append(f"Alerts (first {list_alerts}):" if len(scored) > list_alerts else "Alerts:")
    for row in scored.head(list_alerts).to_dict("records"):
        after = ", ".join(f"{h} {_pct(row[h])}" for h in HORIZONS)
        lines.append(f"  {row['day']:%Y-%m-%d} {row['ticker']} {row['action']} [{row['rule']}] {after}")
    return "\n".join(lines)
