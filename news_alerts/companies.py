"""US-listed companies, and whether a headline names one of them.

Yahoo tags every story in a stock's list with that stock, even when the story is
about something else, so its tags cannot be used to filter. The headline can.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Names that headlines use but the official company name does not give away.
OTHER_NAMES = {
    "AMZN": ("AWS",),
    "BAC": ("BofA",),
    "BK": ("BNY",),
    "BRK-A": ("Berkshire",),
    "BRK-B": ("Berkshire",),
    "C": ("Citi",),
    "COP": ("Conoco",),
    "DIS": ("Disney",),
    "GE": ("GE", "General Electric"),
    "GM": ("GM",),
    "GOOG": ("Google", "YouTube"),
    "GOOGL": ("Google", "YouTube"),
    "GS": ("Goldman",),
    "JNJ": ("J&J",),
    "JPM": ("JPMorgan", "JP Morgan", "JPMorganChase"),
    "KO": ("Coke",),
    "LLY": ("Lilly",),
    "META": ("Facebook", "Instagram", "WhatsApp"),
    "PG": ("P&G",),
    "SCHW": ("Schwab",),
}

# "Apple Inc. - Common Stock" and "Deere & Company Common Stock" to "Apple" and "Deere".
_SHARE_TYPE = re.compile(
    r"\s+(?:- |(?:New |Voting |Class [A-Z] )*(?:Common|Ordinary|Capital) |Class [A-Z]\b|American Depositary|Depositary|\d+\.).*$"
)
_LEGAL_ENDING = re.compile(
    r"(?:[\s,]+(?:&|and|inc|incorporated|corp|corporation|co|company|companies|plc|ltd|limited|group|holdings?|n\.?v|s\.?a)\.?"
    r"|\.com)$",
    re.IGNORECASE,
)


def _short_name(official: str) -> str:
    name = _SHARE_TYPE.sub("", re.sub(r"\([^)]*\)", "", official)).strip().removeprefix("The ")
    while True:
        shorter = _LEGAL_ENDING.sub("", name).strip()
        if not shorter or shorter == name:
            return name
        name = shorter


def _plain(text: str) -> str:
    """Make "J.P. Morgan" and "JP Morgan", or "Coca-Cola" and "Coca Cola", the same."""
    text = text.replace("’", "'").replace(".", "")
    return " ".join(re.sub(r"[-‐‑–—/]", " ", text).split())


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


class Companies:
    """The US listings in data/, with symbols written as Yahoo writes them (BRK-B)."""

    def __init__(self, data_dir: Path = DATA_DIR):
        listings = [r for r in _read(data_dir / "master_tickers.csv") if r["Ticker"] and "$" not in r["Ticker"]]
        self._names = {r["Ticker"].replace(".", "-"): _plain(_short_name(r["Name"] or "")) for r in listings}
        self._everyday = {r["Ticker"]: _plain(r["Name"]) for r in _read(data_dir / "forbes_top100_tickers.csv")}
        self._by_first_word: dict[str, set[str]] = {}
        for row in listings:
            name = self._names[row["Ticker"].replace(".", "-")]
            if name and row["ETF"] != "Y":
                self._by_first_word.setdefault(name.split()[0].lower(), set()).add(name)
        self._patterns: dict[str, tuple[re.Pattern, re.Pattern | None]] = {}

    def split_us(self, tickers: Iterable[str]) -> tuple[list[str], list[str]]:
        """Return the US-listed tickers as Yahoo symbols, and the rest unchanged."""
        us, other = [], []
        for ticker in dict.fromkeys(t.strip().upper() for t in tickers):
            symbol = ticker.replace(".", "-")
            if symbol in self._names:
                us.append(symbol)
            elif ticker:
                other.append(ticker)
        return list(dict.fromkeys(us)), other

    def _names_for(self, symbol: str) -> set[str]:
        official = self._names.get(symbol, "")
        names = {official, self._everyday.get(symbol, ""), *map(_plain, OTHER_NAMES.get(symbol, ()))}
        # "Exxon" is enough for Exxon Mobil, but "Bank" is not for Bank of America.
        first = official.split()[0] if official else ""
        if len(first) >= 4 and len(self._by_first_word.get(first.lower(), ())) == 1:
            names.add(first)
        return names - {""}

    def _pattern(self, symbol: str) -> tuple[re.Pattern, re.Pattern | None]:
        if symbol not in self._patterns:
            names = self._names_for(symbol)
            # Capitals matter: "Target" is a company and "target" is not. "TARGET" is allowed for
            # press releases, and "Nvidia" for a company officially called NVIDIA.
            spellings = {s for n in names for s in (n, n.upper(), *([n.title()] if n.isupper() and len(n) > 4 else []))}
            parts = [rf"(?<![\w&]){re.escape(s)}(?![\w&])" for s in sorted(spellings, key=len, reverse=True)]
            ticker = re.escape(symbol.replace("-", " "))
            parts.append(rf"\((?:[\w ]+: ?)?{ticker}\)")  # (KO) or (NYSE: KO)
            if len(symbol) >= 3:  # shorter ones, such as IT and ON, are also words
                parts.append(rf"(?<!\w){ticker}(?!\w)")
            # "Coca-Cola Europacific Partners" is not Coca-Cola.
            namesakes = {
                other
                for name in names
                for other in self._by_first_word.get(name.split()[0].lower(), ())
                if other not in names and other.lower().startswith(name.lower() + " ")
            }
            longer = "|".join(re.escape(n) for n in sorted(namesakes, key=len, reverse=True))
            self._patterns[symbol] = (
                re.compile("|".join(parts)),
                re.compile(rf"(?<!\w)(?:{longer})(?!\w)", re.IGNORECASE) if longer else None,
            )
        return self._patterns[symbol]

    def headline_names(self, symbol: str, headline: str) -> bool:
        wanted, namesakes = self._pattern(symbol)
        text = _plain(headline)
        if namesakes:
            text = namesakes.sub(" ", text)
        return bool(wanted.search(text))
