"""Measure how well Yahoo's news feed covers large US companies.

    python scripts/check_news_coverage.py [--save-raw DIR] [--titles]

"Headline" counts stories whose headline names the company, and "Mentioned" those that
name it in the headline or summary. "Reaches back" is the age of the oldest story
returned, so it shows how often the feed must be read to miss nothing.
"""

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stock_news import fetch_list, get_news  # noqa: E402

# symbol: (exchange, words that identify the company in a headline)
US = {
    "AAPL": ("Nasdaq", "Apple|AAPL|iPhone"),
    "MSFT": ("Nasdaq", "Microsoft|MSFT"),
    "NVDA": ("Nasdaq", "Nvidia|NVDA"),
    "AMZN": ("Nasdaq", "Amazon|AMZN|AWS"),
    "JPM": ("NYSE", "JPMorgan|JP Morgan|J.P. Morgan|JPM"),
    "JNJ": ("NYSE", "Johnson & Johnson|J&J|JNJ"),
    "XOM": ("NYSE", "Exxon|ExxonMobil|XOM"),
    "KO": ("NYSE", "Coca-Cola|Coca Cola|Coke"),
    "CAT": ("NYSE", "Caterpillar"),
    "PFE": ("NYSE", "Pfizer|PFE"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-raw", type=Path, help="write each raw reply here")
    parser.add_argument("--titles", action="store_true", help="also list every headline")
    args = parser.parse_args()

    for tab in ("news", "press releases"):
        report(tab, args)


def report(tab: str, args: argparse.Namespace) -> None:
    def fetch(symbol, count):
        items = fetch_list(symbol, count, tab)
        if args.save_raw:
            args.save_raw.mkdir(parents=True, exist_ok=True)
            path = args.save_raw / f"{symbol} {tab}.json"
            path.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
        return items

    print(f"\n{tab.capitalize()}\n")
    print("| Symbol | Exchange | Stories | Last 24h | Last 7 days | Newest (h) | Reaches back (days) | Headline | Mentioned |")
    print("|---|---|---|---|---|---|---|---|---|")
    details = []
    for symbol, (exchange, names) in US.items():
        result = get_news([symbol], fetch=fetch)
        if symbol in result.errors:
            print(f"| {symbol} | {exchange} | failed: {result.errors[symbol].kind} | | | | | | |", flush=True)
            details.append(f"\n{symbol}: {result.errors[symbol].message}")
            continue
        pattern = re.compile(rf"(?<!\w)(?:{names})(?!\w)", re.IGNORECASE)
        now = datetime.now(timezone.utc)
        ages = [(now - s.published).total_seconds() / 3600 for s in result.stories if s.published]
        about = [bool(pattern.search(f"{s.title} {s.summary}")) for s in result.stories]
        headline = sum(bool(pattern.search(s.title)) for s in result.stories)
        newest, oldest = (f"{min(ages):.0f}", f"{max(ages) / 24:.1f}") if ages else ("-", "-")
        print(
            f"| {symbol} | {exchange} | {len(about)} | {sum(a <= 24 for a in ages)} | "
            f"{sum(a <= 168 for a in ages)} | {newest} | {oldest} | {headline} | {sum(about)} |",
            flush=True,
        )
        details.append(f"\n{symbol}")
        details += [
            f"  {'about' if ok else 'other'} {s.published:%Y-%m-%d %H:%M} [{s.source}] {s.title}"
            if s.published else f"  {'about' if ok else 'other'} no time [{s.source}] {s.title}"
            for s, ok in zip(result.stories, about)
        ]
    if args.titles:
        print("\n".join(details))


if __name__ == "__main__":
    main()
