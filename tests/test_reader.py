import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from news_alerts.models import Facts, Story
from news_alerts.reader import KeywordReader, OllamaReader, ReaderUnavailable, StoryNotUnderstood


def story(title, text=""):
    return Story.from_dict(
        dict(title=title, source="s", published="2026-01-14T09:00:00Z", url="https://example.com", symbol="acme", text=text)
    )


@pytest.mark.parametrize(
    "title, event, sentiment",
    [
        ("Acme cuts profit forecast", "profit_forecast_cut", "bad"),
        ("Acme BEATS estimates", "results_beat", "good"),
        ("Acme opens an office", "other", "neutral"),
    ],
)
def test_keyword_reader(title, event, sentiment):
    assert KeywordReader().read(story(title)) == Facts("ACME", event, sentiment)


def test_keyword_reader_trusts_the_headline_over_the_text():
    facts = KeywordReader().read(story("Acme beats estimates", "It cuts dividend every winter."))
    assert facts.event == "results_beat"


def test_story_missing_a_field_is_refused():
    with pytest.raises(ValueError, match="url"):
        Story.from_dict(dict(title="t", source="s", published="2026-01-14", symbol="A"))


@pytest.fixture
def ollama():
    """A stand-in server that gives a set answer in Ollama's format."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            server.request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(server.status)
            self.end_headers()
            self.wfile.write(json.dumps({"message": {"content": server.answer}}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.status = 200
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.reader = OllamaReader("test-model", f"http://127.0.0.1:{server.server_port}", timeout=5)
    yield server
    server.shutdown()
    server.server_close()


def test_ollama_reader_returns_facts(ollama):
    ollama.answer = '{"company": "Acme", "event": "dividend_cut", "sentiment": "bad"}'
    assert ollama.reader.read(story("Acme halves its payout")) == Facts("Acme", "dividend_cut", "bad")
    assert ollama.request["model"] == "test-model"
    assert "Acme halves its payout" in ollama.request["messages"][1]["content"]


@pytest.mark.parametrize("answer", ["not json", "{}", "[]", '{"company": "A", "event": "party", "sentiment": "bad"}'])
def test_unusable_answers_are_reported(ollama, answer):
    ollama.answer = answer
    with pytest.raises(StoryNotUnderstood):
        ollama.reader.read(story("t"))


def test_missing_model_says_how_to_get_it(ollama):
    ollama.status, ollama.answer = 404, ""
    with pytest.raises(ReaderUnavailable, match="ollama pull test-model"):
        ollama.reader.read(story("t"))


def test_ollama_not_running():
    with pytest.raises(ReaderUnavailable, match="did not answer"):
        OllamaReader("m", "http://127.0.0.1:9", timeout=2).read(story("t"))
