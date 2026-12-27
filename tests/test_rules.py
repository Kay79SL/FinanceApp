from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from news_alerts.models import DailyClose, Facts, ReadStory, Story
from news_alerts.rules import RulesError, check_rules, load_rules, parse_rules

RULES_FILE = Path(__file__).parents[1] / "news_alerts" / "rules.toml"
STORY_TIME = datetime(2026, 1, 14, 9, tzinfo=timezone.utc)
AS_OF = datetime(2026, 1, 14, 22, tzinfo=timezone.utc)

SELL = """
[[rule]]
name = "Forecast cut"
suggest = "sell"
owned = true
events = ["profit_forecast_cut"]
price_falls_more_than = 5
"""


def read(symbol="ACME", event="profit_forecast_cut", sentiment="bad", published=STORY_TIME, title="t"):
    story = Story(title, "Sample Wire", published, "https://example.com/a", symbol)
    return ReadStory(story, Facts("Acme", event, sentiment))


def closes(*values, last=date(2026, 1, 14)):
    n = len(values)
    return [DailyClose(last - timedelta(days=n - 1 - i), v) for i, v in enumerate(values)]


def check(text=SELL, stories=None, prices=None, holdings=("ACME",), as_of=AS_OF, history=()):
    prices = {"ACME": closes(100, 94)} if prices is None else prices
    return check_rules(parse_rules(text), stories or [read()], prices, holdings, as_of, history)


def test_forecast_cut_with_big_fall_suggests_considering_a_sale():
    [alert] = check()
    assert (alert.ticker, alert.suggest, alert.rule) == ("ACME", "sell", "Forecast cut")
    assert alert.price_change_pct == pytest.approx(-6)
    assert "down 6.0%" in alert.reason
    assert alert.story.url == "https://example.com/a"


@pytest.mark.parametrize("close, fires", [(94.99, True), (95, False), (99, False), (106, False)])
def test_fall_must_be_more_than_the_limit(close, fires):
    assert bool(check(prices={"ACME": closes(100, close)})) is fires


@pytest.mark.parametrize("close, fires", [(105.01, True), (105, False), (90, False)])
def test_rise_must_be_more_than_the_limit(close, fires):
    text = SELL.replace("price_falls", "price_rises")
    assert bool(check(text, prices={"ACME": closes(100, close)})) is fires


def test_looking_back_catches_a_fall_before_the_story():
    # Real Pfizer closes, 11 to 16 December 2026. The forecast came out on the 15th,
    # but the first story that made its meaning clear was published on the 16th.
    days = [(11, 27.82), (14, 27.96), (15, 26.59), (16, 25.50)]
    late = dict(
        stories=[read(published=datetime(2026, 12, 16, 15, 42, tzinfo=timezone.utc))],
        prices={"ACME": [DailyClose(date(2026, 12, d), close) for d, close in days]},
        as_of=datetime(2026, 12, 16, 22, tzinfo=timezone.utc),
    )
    assert check(**late) == []
    [alert] = check(SELL + "price_days_before = 1\n", **late)
    assert alert.price_change_pct == pytest.approx(-8.8, abs=0.05)
    [alert] = check(SELL + "price_days_before = 2\n", **late)
    assert "down 8.3% since the close on 11 Dec" in alert.reason
    [alert] = check(SELL + "price_days_before = 5\n", **late)
    assert "since the close on 11 Dec" in alert.reason  # the earliest close there is


def test_other_events_and_unowned_companies_do_not_match():
    assert check(stories=[read(event="results_missed")]) == []
    assert check(holdings=["OTHER"]) == []


def test_owned_false_matches_only_companies_not_held():
    text = SELL.replace("owned = true", "owned = false")
    assert check(text) == []
    assert len(check(text, holdings=[])) == 1


def test_sentiment_condition():
    text = SELL + 'sentiment = "good"\n'
    assert check(text) == []
    assert len(check(text, stories=[read(sentiment="good")])) == 1


def test_missing_prices_stop_only_rules_that_need_a_price():
    assert check(prices={}) == []
    [alert] = check(SELL.replace("price_falls_more_than = 5", ""), prices={})
    assert alert.price_change_pct is None


def test_disabled_rule_does_not_fire():
    assert check(SELL + "enabled = false\n") == []


def test_later_prices_and_stories_are_ignored():
    prices = {"ACME": closes(100, 98, 80, last=date(2026, 1, 15))}
    assert check(prices=prices) == []
    assert len(check(prices=prices, as_of=AS_OF + timedelta(days=1))) == 1
    assert check(stories=[read(published=AS_OF + timedelta(hours=1))]) == []


def test_old_stories_expire():
    assert check(as_of=STORY_TIME + timedelta(days=3, minutes=1)) == []


def test_cooldown_uses_the_history_passed_in():
    first = check()
    prices = {"ACME": closes(100, 90, 80, last=date(2026, 1, 15))}
    again = dict(stories=[read(published=STORY_TIME + timedelta(days=1))], prices=prices)
    later = AS_OF + timedelta(days=1)
    assert check(**again, as_of=later, history=first) == []
    assert len(check(**again, as_of=later)) == 1
    assert len(check(SELL + "cooldown_days = 0\n", **again, as_of=later, history=first)) == 1


def test_one_alert_per_rule_and_ticker_using_the_newest_story():
    stories = [read(title="old"), read(title="new", published=STORY_TIME + timedelta(hours=2))]
    [alert] = check(stories=stories)
    assert alert.story.title == "new"


@pytest.mark.parametrize(
    "change, message",
    [
        (("price_falls_more_than", "price_fals_more_than"), "unknown setting"),
        (('"sell"', '"hold"'), "suggest must be"),
        (("profit_forecast_cut", "profit_warning"), "events must be"),
        (("= 5", '= "5"'), "must be a number"),
        (("= 5", "= -5"), "zero or more"),
        (("= 5", "= 5\nprice_days_before = 1.5"), "whole number from 0 to 5"),
        (("= 5", "= 5\nprice_days_before = 6"), "whole number from 0 to 5"),
        (("price_falls_more_than = 5", "price_days_before = 1"), "needs price_falls"),
        (("owned = true", 'owned = "yes"'), "true or false"),
        (('events = ["profit_forecast_cut"]', ""), "every story would match"),
        (("[[rule]]", "[rule]"), r"\[\[rule\]\]"),
    ],
)
def test_mistakes_in_the_file_are_explained(change, message):
    with pytest.raises(RulesError, match=message):
        parse_rules(SELL.replace(*change))


def test_repeated_names_are_refused():
    with pytest.raises(RulesError, match="share the name"):
        parse_rules(SELL + SELL)


def test_shipped_rules_load_even_with_a_notepad_byte_order_mark(tmp_path):
    copy = tmp_path / "rules.toml"
    copy.write_text(RULES_FILE.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert load_rules(copy) == load_rules(RULES_FILE)
    assert len(load_rules(RULES_FILE)) == 3
