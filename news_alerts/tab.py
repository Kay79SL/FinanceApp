"""The Alerts tab, as a Shiny module."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from shiny import module, reactive, render, ui

from .models import Alert
from .rules import RulesError
from .service import PriceLoader, Report, Settings, SetupError, run_check

RECHECK_HOURS = 6  # a busy stock can fill Yahoo's news list in under two days

CSS = """
.alert-card { border:1px solid var(--border, #ddd); border-left-width:6px; border-radius:12px;
  padding:12px 16px; margin:0 0 12px 0; background:#fff; overflow-wrap:anywhere; }
.alert-card.sell { border-left-color:#b00020; }
.alert-card.buy { border-left-color:#1b7f3a; }
.alert-card h4 { margin:0 0 6px 0; font-weight:800; }
.alert-card p { margin:4px 0; }
.alert-note { border-radius:8px; padding:8px 12px; margin:0 0 10px 0; background:#fff6dd; color:#4d3b00; }
"""


@module.ui
def alerts_ui():
    return ui.div(
        ui.tags.style(CSS),
        ui.h3("Alerts", style="margin:0 0 4px 0; font-weight:900;"),
        ui.p("News that matched your rules. These are prompts to look, not advice, and nothing is traded for you."),
        ui.input_action_button("check", "Check now"),
        ui.div(ui.output_ui("status"), style="margin-top:14px;"),
        ui.div(ui.output_ui("results"), style="margin-top:14px; max-width:900px;"),
    )


def _article(alert: Alert):
    title = alert.story.title
    # Only web links: a story's address comes from outside the app.
    if alert.story.url.lower().startswith(("https://", "http://")):
        title = ui.tags.a(title, href=alert.story.url, target="_blank", rel="noopener noreferrer")
    return ui.p(
        ui.tags.strong("Article: "), title,
        f" ({alert.story.source}, {alert.story.published:%d %b %Y %H:%M} UTC)",
    )


def alert_card(alert: Alert):
    return ui.div(
        ui.h4(f"{alert.ticker}: consider whether to {alert.suggest}"),
        ui.p(ui.tags.strong("Your rule: "), alert.rule),
        ui.p(ui.tags.strong("Why: "), alert.reason),
        _article(alert),
        class_=f"alert-card {alert.suggest}",
    )


def _note(text: str):
    return ui.div(text, class_="alert-note")


def report_view(report: Report):
    parts = []
    if report.is_sample:
        parts.append(_note("These are made-up companies and stories. See the README to use your own."))
    parts += [_note(n) for n in report.notes]
    if report.unrelated:
        parts.append(
            ui.p(f"{report.unrelated} other stories were left out because the headline does not name your stock.")
        )
    parts.append(
        ui.p(
            f"{len(report.alerts)} {'alert' if len(report.alerts) == 1 else 'alerts'} from {report.stories_checked} recent stories ({report.source}), "
            f"as of {report.as_of:%d %b %Y %H:%M} UTC. Read by: {report.reader}."
        )
    )
    return ui.TagList(*parts, *[alert_card(a) for a in report.alerts])


@module.server
def alerts_server(
    input,
    output,
    session,
    is_open: Callable[[], bool],
    portfolio_tickers: Callable[[], list[str]],
    load_prices: PriceLoader,
):
    progress = {"text": ""}  # written by the background thread, read by status()
    last = {"report": None, "waiting": False}

    # In a background thread, because a local model can take seconds per story.
    @reactive.extended_task
    async def check(tickers: list[str]) -> Report:
        return await asyncio.to_thread(
            lambda: run_check(
                Settings.from_env(), tickers, load_prices, progress=lambda text: progress.update(text=text)
            )
        )

    def start():
        with reactive.isolate():
            if check.status() != "running":
                progress["text"] = "Starting..."
                check.invoke(portfolio_tickers())

    @reactive.effect
    def _on_first_open():
        if is_open():
            with reactive.isolate():
                first_time = check.status() == "initial"
            if first_time:
                start()

    @reactive.effect
    @reactive.event(input.check)
    def _on_click():
        start()

    @reactive.effect
    def _recheck():
        if check.status() not in ("success", "error"):
            last["waiting"] = False
        elif last["waiting"]:  # the timer below went off
            start()
        else:
            last["waiting"] = True
            reactive.invalidate_later(RECHECK_HOURS * 3600)

    @render.ui
    def status():
        if check.status() not in ("initial", "running"):
            return None
        reactive.invalidate_later(1)
        return ui.p(progress["text"] or "Starting...")

    @render.ui
    def results():
        if check.status() in ("initial", "running"):
            # Reading can take minutes, so the previous alerts stay on screen.
            return report_view(last["report"]) if last["report"] else None
        try:
            last["report"] = check.result()
            return report_view(last["report"])
        except (RulesError, SetupError) as exc:
            last["report"] = None
            return _note(str(exc))
