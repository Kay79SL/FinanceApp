import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from news_alerts.models import Alert, Facts, Story
from news_alerts.rules import load_rules
from replay.__main__ import main
from replay.data import DataError, check_moment, download_prices, load_prices, load_stories, prepare_prices, prepare_stories
from replay.engine import replay
from replay.rules import check_stories, rules_checker
from replay.score import compare, holding_totals, outcomes, separate_count

ROOT = Path(__file__).parents[1]
SAMPLE = ROOT / "replay" / "sample"
RULES_FILE = ROOT / "news_alerts" / "rules.toml"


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
        pd.DataFrame({"published": published, "ticker": "TEST", "title": "t", "event": "other", "sentiment": "neutral"})
    )


def alert(day, action="buy", ticker="TEST"):
    return make_alert(check_moment(day), ticker, action)


def make_alert(as_of, ticker="TEST", action="buy", reason=""):
    story = Story("t", "s", as_of, "u", ticker)
    return Alert(ticker, action, "r", reason, as_of, None, story, Facts("c", "other", "neutral"))


def snoop(known):
    """A rule that tries hard to react to everything it is shown."""
    recent = known.prices.groupby("ticker")["close"].agg(["last", "mean"])
    for ticker, row in recent.iterrows():
        if row["last"] > row["mean"] or len(known.stories) % 2:
            yield make_alert(known.as_of, ticker, reason=f"{row['last']:.6f}/{len(known.stories)}")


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
        assert [a for a in changed if a.as_of <= check_moment(cut)] == [
            a for a in full if a.as_of <= check_moment(cut)
        ]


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


def test_alert_on_a_day_the_stock_did_not_trade_uses_its_next_open():
    prices = make_prices([100, 100, 100, 200, 300])
    holiday = prices["date"][2]
    row = outcomes([alert(holiday)], prices[prices["date"] != holiday]).iloc[0]
    assert row["1 day"] == pytest.approx(0.5)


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


# --- The real alert rules on the made-up sample -----------------------------


@pytest.fixture(scope="module")
def sample():
    return load_stories(SAMPLE / "made_up_stories.csv"), load_prices(SAMPLE / "made_up_prices.csv")


def test_real_rules_do_not_use_the_future(sample):
    stories, prices = sample
    check = rules_checker(load_rules(RULES_FILE), ["FAKEA", "FAKEB"])
    full = replay(check, stories, prices)
    assert {a.suggest for a in full} == {"buy", "sell"}
    days = prices["date"].drop_duplicates()
    for cut in days.iloc[60::120]:
        moment = check_moment(cut)
        past_only = replay(
            check,
            stories[stories["known_at"] <= moment].reset_index(drop=True),
            prices[prices["date"] <= cut].reset_index(drop=True),
        )
        assert past_only == [a for a in full if a.as_of <= moment]


def test_rules_for_owned_stocks_need_owned_stocks(sample):
    alerts = replay(rules_checker(load_rules(RULES_FILE)), *sample)
    assert {a.suggest for a in alerts} == {"buy"}


def test_unknown_event_is_explained():
    stories = make_stories("2024-01-03")
    stories["event"] = "aliens"
    with pytest.raises(DataError, match="aliens"):
        check_stories(stories)


def test_command_line_sample_says_it_is_made_up_and_warns(capsys, tmp_path):
    assert main(["--sample", "--save", str(tmp_path / "out" / "alerts.csv")]) == 0
    printed = capsys.readouterr().out
    assert "MADE-UP SAMPLE" in printed and "TOO FEW TO JUDGE" in printed
    assert len(pd.read_csv(tmp_path / "out" / "alerts.csv")) > 10


def test_every_sample_story_is_marked_made_up(sample):
    assert sample[0]["title"].str.startswith("MADE UP:").all()


def test_download_reads_yahoo_style_tables(monkeypatch):
    # Yahoo is faked here: yfinance returns two header rows, (field, ticker).
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date")

    def download(ticker, **_):
        fields = ["Close", "High", "Low", "Open", "Volume"]
        columns = pd.MultiIndex.from_product([fields, [ticker]], names=["Price", "Ticker"])
        return pd.DataFrame([[2, 3, 1, 1.5, 9], [3, 4, 2, 2.5, 9]], index=index, columns=columns)

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=download))
    prices = download_prices(["AAA", "BBB"], "2024-01-01")
    assert list(prices["ticker"]) == ["AAA", "BBB", "AAA", "BBB"]
    assert list(prices["open"]) == [1.5, 1.5, 2.5, 2.5]
