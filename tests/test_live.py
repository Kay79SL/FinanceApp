from datetime import date, datetime, timedelta, timezone

import pytest
from yfinance.exceptions import YFRateLimitError

from news_alerts import service
from news_alerts.companies import Companies
from news_alerts.live import LiveNews, load_news
from news_alerts.models import DailyClose, Story
from news_alerts.reader import KeywordReader
from news_alerts.service import Settings, run_check
from news_alerts.tab import report_view

NOW = datetime.now(timezone.utc)
COMPANIES = Companies()


@pytest.fixture(autouse=True)
def empty_cache():
    service._facts_cache.clear()


def article(title, hours_old=2, **content):
    published = (NOW - timedelta(hours=hours_old)).strftime("%Y-%m-%dT%H:%M:%SZ")
    link = f"https://example.com/{abs(hash((title, hours_old)))}"
    return {"content": {"title": title, "pubDate": published, "canonicalUrl": {"url": link}, **content}}


def fetcher(news=(), releases=()):
    return lambda symbol, count, tab: list(news if tab == "news" else releases)


def load(symbols, fetch, days=3):
    return load_news(symbols, NOW - timedelta(days=days), COMPANIES, fetch, sleep=lambda _: None)


@pytest.mark.parametrize("symbol, headline", [
    ("AAPL", "Apple’s iPhone sales fall"),
    ("NVDA", "Nvidia beats estimates"),
    ("JPM", "J.P. Morgan raises dividend"),
    ("JPM", "JPMorgan sets July target"),
    ("XOM", "ExxonMobil provides 2027 guidance"),
    ("KO", "Why Coca Cola stock fell"),
    ("KO", "Drinks maker (NYSE: KO) cuts guidance"),
    ("PFE", "PFIZER CUTS DIVIDEND"),
    ("PFE", "PFE Down 5% on Soft 2027 Outlook"),
    ("GOOGL", "Google fined in Europe"),
    ("BRK-B", "Berkshire buys a railroad"),
    ("GE", "Has GE stock run too far?"),
])
def test_headlines_that_name_the_company(symbol, headline):
    assert COMPANIES.headline_names(symbol, headline)


@pytest.mark.parametrize("symbol, headline", [
    ("KO", "5 dividend stocks to buy now"),
    ("KO", "Coca-Cola Europacific Partners raises guidance"),
    ("GE", "GE Vernova stock downgraded again"),
    ("TGT", "Analyst cuts price target on Nike"),
    ("BAC", "Bank stocks fall"),
    ("AAPL", "Pineapple prices rise"),
    ("T", "AT home with T cells"),
])
def test_headlines_about_something_else(symbol, headline):
    assert not COMPANIES.headline_names(symbol, headline)


def test_only_us_listings_are_kept_and_written_as_yahoo_writes_them():
    assert COMPANIES.split_us(["brk.b", "SAP.DE", "BP.L", "AAPL", "AAPL", "BTC-USD"]) == (
        ["BRK-B", "AAPL"], ["SAP.DE", "BP.L", "BTC-USD"]
    )


def test_news_and_releases_are_filtered_by_company_and_age():
    live = load(["PFE"], fetcher(
        news=[article("Pfizer cuts guidance"), article("5 stocks to buy"), article("Pfizer names CEO", 24 * 5)],
        releases=[article("Pfizer increases dividend", summary="Text")],
    ))
    assert {s.title for s in live.stories} == {"Pfizer cuts guidance", "Pfizer increases dividend"}
    assert live.unrelated == 1 and live.notes == []
    assert {s.symbol for s in live.stories} == {"PFE"}


def test_a_shared_story_counts_only_for_the_company_in_the_headline():
    live = load(["PFE", "MRK"], fetcher(news=[article("Pfizer cuts guidance")]))
    assert [s.symbol for s in live.stories] == ["PFE"] and live.unrelated == 1


def test_a_list_that_stops_too_soon_is_reported():
    busy = [article(f"Nvidia story {i}", i / 5) for i in range(150)]
    assert "NVDA (1.2 days)" in load(["NVDA"], fetcher(news=busy)).notes[0]
    assert load(["NVDA"], fetcher(news=busy), days=1).notes == []
    assert load(["NVDA"], fetcher(news=busy[:49])).notes == []


def test_failures_are_not_shown_as_quiet_days():
    def fetch(symbol, count, tab):
        if symbol == "AAPL":
            raise ConnectionError("down")
        raise YFRateLimitError

    notes = load(["AAPL", "PFE", "KO"], fetch).notes
    assert "NOT checked for PFE, KO: Yahoo is limiting requests" in notes[0]
    assert "NOT checked for AAPL: Yahoo could not be reached" in notes[1]


def falling(ticker, start, end):
    today = NOW.date()
    return [DailyClose(today - timedelta(days=4), 100), DailyClose(today, 90)]


def news_of(*stories, asked=None):
    def fake(symbols, since, companies):
        if asked is not None:
            asked.extend(symbols)
        return LiveNews(list(stories), unrelated=7)
    return fake


CUT = Story("Pfizer cuts guidance", "s", NOW - timedelta(minutes=1), "https://example.com", "PFE")


def test_planner_stocks_use_live_news_without_a_private_folder():
    asked = []
    report = run_check(Settings(), ["PFE", "SAP.DE"], falling, KeywordReader(), NOW, news_of(CUT, asked=asked))
    assert asked == ["PFE"] and not report.is_sample and report.source == "Yahoo Finance"
    assert [(a.ticker, a.suggest) for a in report.alerts] == [("PFE", "sell")]
    assert report.notes == ["Not checked, because they are not in this app's list of US stocks: SAP.DE."]
    assert "7 other stories were left out" in str(report_view(report))


def test_watchlist_is_checked_but_not_treated_as_owned(tmp_path):
    (tmp_path / "holdings.json").write_text('[{"Ticker": "BRK.B", "Shares": 12345}]')
    (tmp_path / "watchlist.json").write_text('[{"Ticker": "PFE"}]')
    asked = []
    beat = Story("Pfizer beats estimates", "s", CUT.published, CUT.url, "PFE")
    report = run_check(Settings(tmp_path), [], falling, KeywordReader(), NOW, news_of(CUT, beat, asked=asked))
    assert asked == ["BRK-B", "PFE"]
    assert [(a.suggest, a.facts.event) for a in report.alerts] == [("buy", "results_beat")]


def test_a_class_share_written_with_a_dot_is_still_owned(tmp_path):
    (tmp_path / "holdings.json").write_text('[{"Ticker": "BRK.B"}]')
    cut = Story("Berkshire cuts dividend", "s", CUT.published, CUT.url, "BRK-B")
    [alert] = run_check(Settings(tmp_path), [], falling, KeywordReader(), NOW, news_of(cut)).alerts
    assert alert.ticker == "BRK-B" and alert.suggest == "sell"


def test_failed_prices_are_told_apart_from_prices_not_in_yet():
    failed = run_check(Settings(), ["PFE"], lambda *a: [], KeywordReader(), NOW, news_of(CUT))
    assert "Could not get prices for PFE" in failed.notes[0]
    old = [DailyClose(date(2026, 1, 2), 100)]
    waiting = run_check(Settings(), ["PFE"], lambda *a: old, KeywordReader(), NOW, news_of(CUT))
    assert "newer than the latest price" in waiting.notes[0]
