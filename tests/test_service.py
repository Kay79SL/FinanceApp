import json
from datetime import date, datetime, timezone

import pytest

from news_alerts import service
from news_alerts.models import DailyClose
from news_alerts.reader import KeywordReader, ReaderUnavailable, StoryNotUnderstood
from news_alerts.service import Settings, SetupError, run_check
from news_alerts.tab import report_view

NOW = datetime(2026, 1, 14, 22, tzinfo=timezone.utc)
STORY = dict(
    title="Acme cuts profit forecast", source="s", published="2026-01-14T09:00:00Z", url="https://example.com", symbol="ACME"
)


@pytest.fixture(autouse=True)
def empty_cache():
    service._facts_cache.clear()


def no_prices(*args):
    raise AssertionError("samples must not download prices")


def falling(ticker, start, end):
    return [DailyClose(date(2026, 1, 13), 100), DailyClose(date(2026, 1, 14), 90)]


def private(tmp_path, stories=(STORY,), **files):
    (tmp_path / "stories.json").write_text(json.dumps(list(stories)))
    for name, content in files.items():
        (tmp_path / name.replace("_", ".")).write_text(content)
    return Settings(private_dir=tmp_path)


def test_samples_give_three_alerts():
    report = run_check(Settings(), [], no_prices, KeywordReader())
    assert [(a.ticker, a.suggest) for a in report.alerts] == [
        ("KETTLE.DEMO", "sell"),
        ("LANTERN.DEMO", "sell"),
        ("MARBLE.DEMO", "buy"),
    ]
    assert report.is_sample and report.notes == []


def test_private_folder_uses_the_planner_when_it_has_no_holdings_file(tmp_path):
    settings = private(tmp_path)
    assert len(run_check(settings, ["ACME"], falling, KeywordReader(), NOW).alerts) == 1
    report = run_check(settings, [], falling, KeywordReader(), NOW)
    assert report.alerts == [] and "no holdings" in report.notes[0]


def test_private_holdings_and_rules_files_win(tmp_path):
    rule = '[[rule]]\nname = "Mine"\nsuggest = "buy"\nowned = true\nsentiment = "bad"\n'
    settings = private(tmp_path, holdings_json='[{"Ticker": "acme"}]', rules_toml=rule)
    [alert] = run_check(settings, [], falling, KeywordReader(), NOW).alerts
    assert alert.rule == "Mine"


def test_missing_price_is_reported(tmp_path):
    report = run_check(private(tmp_path), ["ACME"], lambda *a: [], KeywordReader(), NOW)
    assert report.alerts == [] and any("prices for ACME" in n for n in report.notes)


def test_old_stories_are_not_sent_to_the_model(tmp_path):
    old = {**STORY, "published": "2025-12-01T09:00:00Z"}
    assert run_check(private(tmp_path, [old]), ["ACME"], falling, KeywordReader(), NOW).stories_checked == 0


def test_falls_back_to_keywords_and_says_so():
    class Off:
        name = "off"

        def read(self, story):
            raise ReaderUnavailable("Ollama is off.")

    report = run_check(Settings(), [], no_prices, Off())
    assert len(report.alerts) == 3
    assert report.reader == KeywordReader.name and "Ollama is off." in report.notes[0]


def test_a_story_the_model_cannot_read_is_counted():
    class Fussy(KeywordReader):
        name = "fussy"

        def read(self, story):
            if "Marble" in story.title:
                raise StoryNotUnderstood
            return super().read(story)

    report = run_check(Settings(), [], no_prices, Fussy())
    assert len(report.alerts) == 2 and "1 of 5 stories" in report.notes[0]


def test_private_folder_inside_the_repository_is_refused(monkeypatch):
    monkeypatch.setenv("FINANCE_PRIVATE_DIR", str(service.REPO_DIR / "data"))
    with pytest.raises(SetupError, match="outside"):
        Settings.from_env()


@pytest.mark.parametrize("content", ["{}", "[1]", "nope", '[{"title": "t"}]'])
def test_broken_story_files_are_explained(tmp_path, content):
    settings = private(tmp_path, stories_json=content)
    with pytest.raises(SetupError, match="stories.json"):
        run_check(settings, [], falling, KeywordReader(), NOW)


def test_only_web_links_are_clickable_and_text_is_escaped(tmp_path):
    bad = {**STORY, "url": "javascript:alert(1)", "title": "Acme cuts profit forecast <script>"}
    html = str(report_view(run_check(private(tmp_path, [bad]), ["ACME"], falling, KeywordReader(), NOW)))
    assert "javascript:" not in html and "<script>" not in html
    assert "Your rule:" in html and "Article:" in html
