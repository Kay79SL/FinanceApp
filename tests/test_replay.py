import numpy as np
import pandas as pd
import pytest

from replay.data import DataError, prepare_prices, prepare_stories
from replay.engine import Alert, replay
from replay.score import compare, holding_totals, outcomes, separate_count


def make_prices(opens, ticker="TEST", start="2024-01-01"):
    opens = np.asarray(opens, dtype=float)
    return prepare_prices(
        pd.DataFrame(
            {
                "date": pd.bdate_range(start, periods=len(opens)),
                "ticker": ticker,
                "open": opens,
                "close": opens * 1.01,
            }
        )
    )


def make_stories(*published):
    return prepare_stories(
        pd.DataFrame({"published": published, "ticker": "TEST", "title": [f"s{i}" for i in range(len(published))]})
    )


def alert(day, action="buy", ticker="TEST"):
    return Alert(day=pd.Timestamp(day), ticker=ticker, action=action, rule="r")


def snoop(known):
    """A rule that tries hard to react to everything it is shown."""
    recent = known.prices.groupby("ticker")["close"].agg(["last", "mean"])
    for ticker, row in recent.iterrows():
        if row["last"] > row["mean"] or len(known.stories) % 2:
            yield Alert(known.day, ticker, "buy", "snoop", f"{row['last']:.6f}/{len(known.stories)}")


# --- No future data ---------------------------------------------------------


def test_each_day_sees_only_what_was_known():
    prices = make_prices(np.arange(10, 30))
    stories = make_stories("2024-01-03T15:00:00Z", "2024-01-10T23:30:00Z", "2024-01-12")
    seen = []

    def spy(known):
        assert known.prices["date"].max() == known.day
        assert (known.stories["known_at"] <= known.as_of).all()
        seen.append(known.day)
        return []

    replay(spy, stories, prices)
    assert seen == list(prices["date"])


def test_changing_the_future_never_changes_earlier_alerts():
    rng = np.random.default_rng(1)
    prices = make_prices(100 + rng.normal(size=60).cumsum())
    stories = make_stories(*[f"{d:%Y-%m-%d}T15:00:00Z" for d in prices["date"][::4]])
    full = replay(snoop, stories, prices)
    assert full
    for cut in prices["date"][5::9]:
        wild = prices.copy()
        wild.loc[wild["date"] > cut, ["open", "close"]] *= 50
        fewer_stories = stories[stories["known_at"] <= pd.Timestamp(cut, tz="UTC") + pd.Timedelta(hours=20)]
        changed = replay(snoop, fewer_stories.reset_index(drop=True), wild)
        assert [a for a in changed if a.day <= cut] == [a for a in full if a.day <= cut]


def test_a_rule_cannot_edit_the_data_later_days_see():
    prices = make_prices(np.arange(10, 20))
    before = prices.copy()

    def vandal(known):
        known.prices["close"] = 0.0
        return []

    replay(vandal, make_stories("2024-01-02"), prices)
    pd.testing.assert_frame_equal(prices, before)


@pytest.mark.parametrize(
    "published, first_day",
    [
        ("2024-01-03T20:59:00Z", "2024-01-03"),  # 15:59 in New York
        ("2024-01-03T21:01:00Z", "2024-01-04"),  # 16:01, after the close
        ("2024-07-03T19:59:00Z", "2024-07-03"),  # summer time
        ("2024-07-03T20:01:00Z", "2024-07-04"),
        ("2024-01-03", "2024-01-04"),  # no time given, so wait a day
        ("2024-01-05", "2024-01-08"),  # Friday story, Monday check
    ],
)
def test_when_a_story_becomes_known(published, first_day):
    prices = make_prices(np.full(6, 10.0), start="2024-01-02" if "-01-" in published else "2024-07-01")
    days = []

    def note(known):
        if len(known.stories):
            days.append(known.day)
        return []

    replay(note, make_stories(published), prices)
    assert days[0] == pd.Timestamp(first_day)


def test_entry_is_the_next_open_not_the_alert_days_price():
    opens = np.full(40, 100.0)
    opens[5] = 1.0  # the alert day's own price must not matter
    opens[6] = 200.0
    opens[7], opens[11], opens[27] = 210.0, 220.0, 100.0
    prices = make_prices(opens)
    row = outcomes([alert(prices["date"][5])], prices).iloc[0]
    assert row["1 day"] == pytest.approx(0.05)
    assert row["1 week"] == pytest.approx(0.10)
    assert row["1 month"] == pytest.approx(-0.50)


# --- Scoring ----------------------------------------------------------------


def test_result_is_empty_when_prices_end_too_soon():
    prices = make_prices(np.arange(10, 20))
    row = outcomes([alert(prices["date"][5])], prices).iloc[0]
    assert not pd.isna(row["1 day"])
    assert pd.isna(row["1 week"]) and pd.isna(row["1 month"])


def test_steady_growth_makes_alerts_holding_and_random_equal():
    prices = make_prices(100 * 1.01 ** np.arange(80))
    scored = outcomes([alert(d) for d in prices["date"][10:40:10]], prices)
    for c, days in zip(compare(scored, prices), (1, 5, 21)):
        expected = 1.01**days - 1
        assert c.average == pytest.approx(expected)
        assert c.holding == pytest.approx(expected)
        assert c.random == pytest.approx(expected)


def test_perfect_alerts_beat_random_days_and_sell_counts_falls_as_right():
    opens = np.full(200, 100.0)
    opens[1::2] = 110.0  # up on odd days, down on even days
    prices = make_prices(opens)
    good_buys = [alert(d) for d in prices["date"][1:150:2]]  # buys at 100, next open 110
    good_sells = [alert(d, "sell") for d in prices["date"][0:150:2]]
    results = {(c.action, c.horizon): c for c in compare(outcomes(good_buys + good_sells, prices), prices)}
    for action in ("buy", "sell"):
        c = results[action, "1 day"]
        assert c.right == 1.0
        assert c.random_as_good < 0.01
        assert not c.too_few


def test_overlapping_alerts_do_not_count_as_separate_evidence():
    prices = make_prices(np.arange(100, 200))
    scored = outcomes([alert(d) for d in prices["date"][:40]], prices)
    assert separate_count(scored, prices, "1 day") == 40
    assert separate_count(scored, prices, "1 month") == 2
    by_horizon = {c.horizon: c for c in compare(scored, prices)}
    assert not by_horizon["1 day"].too_few
    assert by_horizon["1 month"].too_few


def test_holding_total():
    assert holding_totals(make_prices([100, 90, 150])) == {"TEST": pytest.approx(0.5)}


# --- Bad input --------------------------------------------------------------


def test_time_without_zone_is_refused():
    with pytest.raises(DataError, match="time zone"):
        make_stories("2024-01-03T15:00:00")


def test_duplicate_prices_are_refused():
    prices = make_prices([1, 2, 3])
    with pytest.raises(DataError, match="twice"):
        prepare_prices(pd.concat([prices, prices.head(1)]))
