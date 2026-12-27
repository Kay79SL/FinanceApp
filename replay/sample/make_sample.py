"""Rebuild the made-up sample. None of these companies, prices or stories are real."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
COMPANIES = {"FAKEA": "Fake Apples", "FAKEB": "Fake Boats", "FAKEC": "Fake Clocks"}
GOOD = ["raises its profit forecast", "wins a large contract", "reports record sales"]
BAD = ["cuts its profit forecast", "faces an investigation", "recalls a product"]
PLAIN = ["opens a new office", "names a new board member", "will present at a conference"]


def main() -> None:
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2023-01-02", "2024-12-31")
    prices, stories = [], []
    for ticker, company in COMPANIES.items():
        moves = rng.normal(0.0003, 0.013, len(days))
        for i in np.flatnonzero(rng.random(len(days)) < 0.06):
            tone = rng.choice(["good", "bad", "plain"])
            words = {"good": GOOD, "bad": BAD, "plain": PLAIN}[tone]
            minute = int(rng.integers(8 * 60, 23 * 60))
            stories.append(
                {
                    "published": f"{days[i]:%Y-%m-%d}T{minute // 60:02d}:{minute % 60:02d}:00Z",
                    "ticker": ticker,
                    "title": f"MADE UP: {company} {rng.choice(words)}",
                    "source": "Made-up sample",
                }
            )
            # The price jumps on the day of the story and drifts a little after.
            push = {"good": 1, "bad": -1, "plain": 0}[tone]
            moves[i] += push * 0.03
            moves[i + 1 : i + 6] += push * 0.002
        close = 100 * np.exp(moves.cumsum())
        open_ = np.r_[100, close[:-1]] * np.exp(rng.normal(0, 0.003, len(days)))
        prices.append(
            pd.DataFrame(
                {"date": days.strftime("%Y-%m-%d"), "ticker": ticker,
                 "open": open_.round(2), "close": close.round(2)}
            )
        )
    pd.concat(prices).to_csv(HERE / "made_up_prices.csv", index=False)
    pd.DataFrame(stories).sort_values("published").to_csv(HERE / "made_up_stories.csv", index=False)


if __name__ == "__main__":
    main()
