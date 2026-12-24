"""
Daily signal report for the Pure Python Quant pipeline.

Runs engine() for every ticker in WATCHLIST, writes the triggered predictions
to a Markdown file at results/{YYYY}/{YYYY-MM-DD}.md, and deletes report files
older than RETENTION_DAYS. Intended to run once per trading day from the
GitHub Actions workflow in .github/workflows/daily-signals.yml.

A failure for one ticker is recorded in the report and does not stop the run.
If the US market has no trading data for the date (weekend or holiday), no
report is written.

The watchlist table in README.md (between the WATCHLIST markers) is rewritten
from WATCHLIST on every run, so adding a ticker here also documents it.

Usage:
    python daily_report.py [date]      date (YYYY-MM-DD) defaults to the latest
                                       finished session, see default_target_date()
    python daily_report.py --docs-only only refresh the README watchlist
"""

import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

from data_fetcher import fetch_data
from engine import engine

# To add a stock, put its Yahoo Finance ticker in a group (or add a new group).
# The watchlist table in README.md is regenerated from this dict on every run.
WATCHLIST = {
    "Big Tech": ["AAPL", "MSFT", "GOOGL", "AMZN", "META"],
    "Semis / AI": ["NVDA", "AMD", "AVGO", "TSM"],
    "Index ETFs": ["SPY", "QQQ"],
    "High-volatility": ["TSLA", "PLTR", "COIN"],
}

CALENDAR_TICKER = "SPY"
RESULTS_DIR = Path("results")
RETENTION_DAYS = 365
# A session counts as finished from 22:00 UTC, after the US close all year round
SESSION_READY_HOUR_UTC = 22
README_PATH = Path("README.md")
DOCS_START = "<!-- WATCHLIST:START -->"
DOCS_END = "<!-- WATCHLIST:END -->"


def all_tickers():
    """
    Flatten WATCHLIST into one list of upper-case tickers, without duplicates.

    Returns:
        list: Tickers in the order they appear in WATCHLIST.
    """
    tickers = []
    for group in WATCHLIST.values():
        for ticker in group:
            ticker = ticker.strip().upper()
            if ticker and ticker not in tickers:
                tickers.append(ticker)
    return tickers


def render_watchlist_docs():
    """
    Build the Markdown watchlist table that goes between the README markers.

    Returns:
        str: Markdown text listing each WATCHLIST group and its tickers.
    """
    lines = [
        f"{len(all_tickers())} tickers. Generated from `WATCHLIST` in `daily_report.py`; do not edit by hand.",
        "",
        "| Group | Tickers |",
        "|-------|---------|",
    ]
    seen = set()
    for group, tickers in WATCHLIST.items():
        shown = []
        for ticker in tickers:
            ticker = ticker.strip().upper()
            if ticker and ticker not in seen:
                seen.add(ticker)
                shown.append(ticker)
        if shown:
            lines.append(f"| {group} | {', '.join(shown)} |")
    return "\n".join(lines)


def update_docs():
    """
    Replace the watchlist section of README.md with the current WATCHLIST.

    Only the text between DOCS_START and DOCS_END is rewritten.

    Returns:
        bool: True if README.md changed, False if it was already current or
              the markers are missing.
    """
    text = README_PATH.read_text(encoding="utf-8")
    start = text.find(DOCS_START)
    end = text.find(DOCS_END)
    if start == -1 or end == -1 or end < start:
        print(f"Watchlist markers not found in {README_PATH}. Docs not updated.")
        return False

    updated = (
        text[:start + len(DOCS_START)]
        + "\n" + render_watchlist_docs() + "\n"
        + text[end:]
    )
    if updated == text:
        return False

    README_PATH.write_text(updated, encoding="utf-8")
    return True


def default_target_date(now):
    """
    Pick the date to report on when none is given.

    GitHub often starts scheduled runs hours late, so a run planned for 22:30
    UTC can start after midnight. Until SESSION_READY_HOUR_UTC the previous
    day is used, so a late run still reports on the session it was meant for.

    Parameters:
        now: Current time as a datetime in UTC.

    Returns:
        str: ISO date string (YYYY-MM-DD).
    """
    return (now - timedelta(hours=SESSION_READY_HOUR_UTC)).date().isoformat()


def is_trading_day(target_date):
    """
    Check whether the US market traded on a date by fetching one day of SPY.

    Parameters:
        target_date: ISO date string (YYYY-MM-DD).

    Returns:
        bool: True if Yahoo Finance returned a price bar for the date.
    """
    end_date = (
        datetime.strptime(target_date, "%Y-%m-%d") + timedelta(days=1)
    ).strftime("%Y-%m-%d")
    rows = fetch_data(CALENDAR_TICKER, target_date, end_date)
    return any(row["Date"] == target_date for row in rows)


def run_watchlist(target_date):
    """
    Run the pipeline for every ticker in WATCHLIST.

    Parameters:
        target_date: ISO date string (YYYY-MM-DD) to generate predictions for.

    Returns:
        tuple: (predictions, quiet, errors) where predictions is a list of
               Prediction objects, quiet is a list of tickers with no triggered
               signal, and errors maps ticker to an error message.
    """
    predictions = []
    quiet = []
    errors = {}

    for ticker in all_tickers():
        print(f"Running pipeline for {ticker}...")
        try:
            ticker_predictions = engine(ticker.lower(), target_date)
        except Exception as exc:
            traceback.print_exc()
            errors[ticker] = f"{type(exc).__name__}: {exc}"
            continue

        if ticker_predictions:
            predictions.extend(ticker_predictions)
        else:
            quiet.append(ticker)

    return predictions, quiet, errors


def render_report(target_date, predictions, quiet, errors):
    """
    Build the Markdown report for one day.

    Predictions are sorted by horizon, then by probability (highest first).

    Parameters:
        target_date: ISO date string the report covers.
        predictions: List of Prediction objects from run_watchlist().
        quiet: Tickers with no triggered signal.
        errors: Dict mapping ticker to error message.

    Returns:
        str: The report as Markdown text.
    """
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Daily signals: {target_date}",
        "",
        f"Generated {generated} · {len(all_tickers())} tickers · "
        f"{len(predictions)} signals triggered",
        "",
        "## Triggered signals",
        "",
    ]

    if predictions:
        lines += [
            "| Ticker | Horizon | Signal | Probability | Expected move | Conditions met |",
            "|---|---|---|---|---|---|",
        ]
        ordered = sorted(predictions, key=lambda p: (p.expected_days, -p.probability, p.ticker))
        for p in ordered:
            signal = "Bullish" if p.signal_type == "HIGH" else "Bearish"
            lines.append(
                f"| {p.ticker.upper()} | {p.expected_days}d | {signal} | "
                f"{p.probability * 100:.1f}% | {p.expected_change_pct * 100:+.2f}% | "
                f"{'<br>'.join(p.rules_matched)} |"
            )
    else:
        lines.append("No champion signals triggered today.")

    lines += ["", "## No signal", "", ", ".join(quiet) if quiet else "None"]

    if errors:
        lines += ["", "## Errors", ""]
        lines += [f"- **{ticker}**: {message}" for ticker, message in errors.items()]

    lines += [
        "",
        "---",
        "",
        "Horizons are trading days. Probabilities are historical win rates "
        "scaled by 0.8. Not financial advice.",
        "",
    ]
    return "\n".join(lines)


def write_report(target_date, report):
    """
    Save the report to results/{YYYY}/{YYYY-MM-DD}.md.

    Parameters:
        target_date: ISO date string the report covers.
        report: Markdown text from render_report().

    Returns:
        Path: Location of the written file.
    """
    folder = RESULTS_DIR / target_date[:4]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{target_date}.md"
    path.write_text(report, encoding="utf-8")
    return path


def delete_old_reports(today):
    """
    Delete report files dated more than RETENTION_DAYS before today.

    The date is read from the file name, not the file's modification time,
    because a fresh git checkout resets modification times. Year folders left
    empty are removed.

    Parameters:
        today: datetime.date the run is for.

    Returns:
        list: Paths of the deleted files.
    """
    cutoff = today - timedelta(days=RETENTION_DAYS)
    deleted = []

    for path in RESULTS_DIR.glob("*/*.md"):
        try:
            report_date = datetime.strptime(path.stem, "%Y-%m-%d").date()
        except ValueError:
            continue
        if report_date < cutoff:
            path.unlink()
            deleted.append(path)

    for folder in RESULTS_DIR.glob("*"):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()

    return deleted


if __name__ == "__main__":
    args = sys.argv[1:]
    docs_only = "--docs-only" in args
    args = [arg for arg in args if arg != "--docs-only"]

    now = datetime.now(timezone.utc)
    target_date = args[0] if args else default_target_date(now)

    if update_docs():
        print(f"Updated watchlist in {README_PATH}.")
    if docs_only:
        sys.exit(0)

    for path in delete_old_reports(now.date()):
        print(f"Deleted old report {path}")

    if not is_trading_day(target_date):
        print(f"No US market data for {target_date} (weekend or holiday). No report written.")
        sys.exit(0)

    predictions, quiet, errors = run_watchlist(target_date)
    path = write_report(target_date, render_report(target_date, predictions, quiet, errors))
    print(f"Report saved to {path}: {len(predictions)} signals, {len(errors)} errors.")

    if len(errors) == len(all_tickers()):
        print("Every ticker failed.")
        sys.exit(1)
