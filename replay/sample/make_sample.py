"""Rebuild the made-up sample. None of these companies, prices or stories are real."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
COMPANIES = {"FAKEA": "Fake Apples", "FAKEB": "Fake Boats", "FAKEC": "Fake Clocks"}
# event, sentiment, words, price jump that day
KINDS = [
    ("profit_forecast_raised", "good", "raises its profit forecast", 0.03),
    ("results_beat", "good", "beats expectations with its results", 0.03),
    ("results_beat", "good", "beats expectations but warns on costs", -0.05),
    ("profit_forecast_cut", "bad", "cuts its profit forecast", -0.07),
    ("dividend_cut", "bad", "cuts its dividend", -0.04),
    ("product_news", "neutral", "shows a new product", 0.0),
]


def main() -> None:
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2023-01-02", "2024-12-31")
    prices, stories = [], []
    for ticker, company in COMPANIES.items():
        moves = rng.normal(0.0014, 0.013, len(days))
        for i in np.flatnonzero(rng.random(len(days)) < 0.06):
            event, sentiment, words, jump = KINDS[rng.integers(len(KINDS))]
            minute = int(rng.integers(8 * 60, 23 * 60))
            stories.append(
                {
                    "published": f"{days[i]:%Y-%m-%d}T{minute // 60:02d}:{minute % 60:02d}:00Z",
                    "ticker": ticker,
                    "title": f"MADE UP: {company} {words}",
                    "source": "Made-up sample",
                    "company": company,
                    "event": event,
                    "sentiment": sentiment,
                }
            )
            moves[i] += jump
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
