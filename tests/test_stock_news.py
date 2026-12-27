import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from yfinance.exceptions import YFRateLimitError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stock_news
from stock_news import BadResponse, get_news

FIXTURES = Path(__file__).parent / "fixtures"
NOW = datetime.now(timezone.utc)


def article(title="Title", link="https://example.com/a", published=NOW, **content):
    return {"id": link, "content": {
        "title": title, "provider": {"displayName": "Paper"},
        "pubDate": published and published.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "canonicalUrl": {"url": link}, **content}}


def run(symbols, replies, **options):
    """get_news against canned replies; returns the result, requests and sleeps."""
    asked, slept = [], []

    def fetch(symbol, count):
        asked.append(symbol)
        reply = replies[symbol]
        if isinstance(reply, list) and reply and isinstance(reply[0], Exception):
            reply = reply.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return get_news(symbols, fetch=fetch, sleep=slept.append, **options), asked, slept


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.json")), ids=lambda p: p.stem)
def test_saved_yahoo_responses(path):
    items = json.loads(path.read_text(encoding="utf-8"))
    result, _, _ = run([path.stem], {path.stem: items})
    assert not result.errors
    assert len(result.stories) == len(items) > 0
    for story in result.stories:
        assert story.title and story.source != "Unknown"
        assert story.link.startswith("https://")
        assert story.published.tzinfo == timezone.utc
        assert story.symbols == (path.stem,)
    times = [s.published for s in result.stories]
    assert times == sorted(times, reverse=True)


def test_no_news_is_not_an_error():
    result, _, _ = run(["AAPL"], {"AAPL": []})
    assert result.stories == [] and result.errors == {}


def test_shared_story_is_kept_once_with_both_symbols():
    a = article(link="https://example.com/a?utm_source=x")
    b = article(link="https://www.example.com/a/")
    result, _, _ = run(["AAPL", "MSFT"], {"AAPL": [a], "MSFT": [b]})
    assert [s.symbols for s in result.stories] == [("AAPL", "MSFT")]


def test_article_id_in_query_is_not_a_duplicate():
    items = [article("One", "https://example.com/n?id=1"), article("Two", "https://example.com/n?id=2")]
    assert len(run(["AAPL"], {"AAPL": items})[0].stories) == 2


def test_same_title_is_duplicate_only_when_close_in_time():
    items = [
        article("Markets Today", "https://a.com/1"),
        article("markets today", "https://b.com/2", NOW - timedelta(hours=3)),
        article("Markets Today", "https://a.com/3", NOW - timedelta(days=9)),
    ]
    assert [s.link for s in run(["AAPL"], {"AAPL": items})[0].stories] == ["https://a.com/1", "https://a.com/3"]


def test_max_age_and_missing_time():
    items = [article("New", "https://a.com/1"),
             article("Old", "https://a.com/2", NOW - timedelta(days=5)),
             article("Undated", "https://a.com/3", None)]
    assert len(run(["AAPL"], {"AAPL": items})[0].stories) == 3
    assert [s.title for s in run(["AAPL"], {"AAPL": items}, max_age_days=3)[0].stories] == ["New"]


def test_broken_articles_are_skipped():
    items = [None, {}, {"content": None}, article(""), article(link="javascript:alert(1)"),
             article("Good", provider=None, finance=None)]
    result, _, _ = run(["AAPL"], {"AAPL": items})
    assert [(s.title, s.source) for s in result.stories] == [("Good", "Unknown")]


def test_retry_then_success():
    replies = {"AAPL": [ConnectionError("down"), article()]}
    result, asked, slept = run(["AAPL"], replies)
    assert len(result.stories) == 1 and not result.errors
    assert asked == ["AAPL", "AAPL"] and slept == [2]


def test_network_failure_leaves_other_symbols_working():
    result, asked, _ = run(["AAPL", "SAP.DE"], {"AAPL": ConnectionError("down"), "SAP.DE": [article()]})
    assert result.errors["AAPL"].kind == "network"
    assert result.stories[0].symbols == ("SAP.DE",)
    assert asked == ["AAPL"] * 3 + ["SAP.DE"]


def test_rate_limit_stops_further_requests():
    result, asked, slept = run(["AAPL", "MSFT", "SAP.DE"], {"AAPL": YFRateLimitError()})
    assert asked == ["AAPL"] * 3 and slept == [2, 4]
    assert {s: e.kind for s, e in result.errors.items()} == dict.fromkeys(["AAPL", "MSFT", "SAP.DE"], "rate_limited")


@pytest.mark.parametrize("bad", [
    ["AAPL 50 shares"], ["1500"], ["1500.50"], ["€1500"], [""], [None], [("AAPL", 50)], {"AAPL": 50},
])
def test_only_symbols_can_be_sent(bad):
    with pytest.raises(ValueError):
        get_news(bad, fetch=lambda *_: pytest.fail("a request was made"))


def test_symbols_are_normalised():
    _, asked, _ = run([" aapl ", "AAPL", "0700.HK", "novo-b.co", "^GSPC"],
                      {s: [] for s in ("AAPL", "0700.HK", "NOVO-B.CO", "^GSPC")})
    assert asked == ["AAPL", "0700.HK", "NOVO-B.CO", "^GSPC"]


def test_unreadable_reply_is_an_error_not_silence(monkeypatch):
    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        def get_news(self, count, tab):
            logging.getLogger("yfinance").error(f"{self.symbol}: Failed to retrieve the news")
            return []

    monkeypatch.setattr(stock_news.yf, "Ticker", Ticker)
    with pytest.raises(BadResponse):
        stock_news.fetch_raw("AAPL")
    result = get_news(["AAPL"], sleep=lambda _: None)
    assert result.errors["AAPL"].kind == "bad_response"


def test_alert_dicts_have_one_entry_per_symbol_and_need_a_time():
    items = [article(summary="Text"), article("Undated", "https://example.com/u", None)]
    result, _, _ = run(["AAPL", "MSFT"], {"AAPL": items, "MSFT": items[:1]})
    dicts = [d for story in result.stories for d in story.to_dicts()]
    assert [(d["symbol"], d["title"], d["text"]) for d in dicts] == [("AAPL", "Title", "Text"), ("MSFT", "Title", "Text")]
    assert dicts[0]["url"] == "https://example.com/a"
    assert datetime.fromisoformat(dicts[0]["published"]).tzinfo is not None


def test_press_releases_and_news_are_both_read(monkeypatch):
    lists = {"press releases": [article("Release", "https://example.com/r")], "news": [article()]}

    class Ticker:
        def __init__(self, symbol):
            pass

        def get_news(self, count, tab):
            return lists[tab]

    monkeypatch.setattr(stock_news.yf, "Ticker", Ticker)
    result = get_news(["PFE"], sleep=lambda _: None)
    assert {s.title for s in result.stories} == {"Release", "Title"}
