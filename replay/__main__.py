"""Command line: python -m replay --help"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from news_alerts.rules import RulesError, load_rules

from .data import DataError, download_prices, load_prices, load_stories
from .engine import replay
from .report import text_report
from .rules import check_stories, rules_checker
from .score import compare, outcomes

ROOT = Path(__file__).parents[1]
SAMPLE = Path(__file__).parent / "sample"
SAMPLE_OWNED = "FAKEA,FAKEB"


def _tickers(text: str) -> list[str]:
    return [t.strip().upper() for t in text.split(",") if t.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m replay",
        description="Show how your alert rules would have done on past stories and prices.",
    )
    parser.add_argument("--sample", action="store_true", help="use the made-up sample data")
    parser.add_argument("--stories", help="CSV file of past stories")
    parser.add_argument("--prices", help="CSV file of daily prices; left out, Yahoo Finance is used")
    parser.add_argument("--rules", default=ROOT / "news_alerts" / "rules.toml", help="rules file")
    parser.add_argument("--owned", help="tickers to treat as owned the whole time, like AAPL,MSFT")
    parser.add_argument("--start", help="first day to check, like 2024-01-01")
    parser.add_argument("--save", help="also save every alert to this CSV file")
    args = parser.parse_args(argv)
    if args.sample == bool(args.stories):
        parser.error("give either --stories FILE or --sample")
    if args.sample and args.prices:
        parser.error("--sample brings its own prices")

    try:
        rules = [r for r in load_rules(args.rules) if r.enabled]
        if args.sample:
            print("MADE-UP SAMPLE: these companies, stories and prices are not real.\n")
            stories = load_stories(SAMPLE / "made_up_stories.csv")
            prices = load_prices(SAMPLE / "made_up_prices.csv")
        else:
            stories = load_stories(args.stories)
        check_stories(stories)
        if stories.empty:
            raise DataError("The stories file has no stories.")
        if not args.sample:
            if args.prices:
                prices = load_prices(args.prices)
            else:
                # Two extra weeks, so there is a close before the first story.
                begin = stories["published_at"].min() - pd.Timedelta(days=14)
                prices = download_prices(sorted(stories["ticker"].unique()), f"{begin:%Y-%m-%d}")
        # Days before the first story can't raise an alert, so they are not compared.
        start = args.start or f"{stories['published_at'].min():%Y-%m-%d}"
        if (prices["date"] >= start).sum() == 0:
            raise DataError(f"There are no prices on or after {start}.")
        owned = _tickers(args.owned if args.owned is not None else SAMPLE_OWNED if args.sample else "")
        without = sorted(set(stories["ticker"]) - set(prices["ticker"]))
        if without:
            print(f"No prices for {', '.join(without)}, so their alerts have no result.\n")
        if not owned and any(r.owned for r in rules):
            print("Some rules need a stock you own. Use --owned to name some, or they never fire.\n")

        alerts = replay(rules_checker(rules, owned), stories, prices, start)
    except (DataError, RulesError, OSError) as exc:
        print(f"Can't run the replay: {exc}", file=sys.stderr)
        return 1

    scored = outcomes(alerts, prices)
    print(text_report(scored, compare(scored, prices, start), prices, start))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(args.save, index=False)
        print(f"\nSaved every alert to {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
