"""
Unified orchestrator for the Pure Python Quant pipeline.

Runs the workflow: fetch market data, build a fresh feature matrix, load or
discover champion signals, and generate predictions for a given date.

Champion signals are cached per ticker for 30 days (see cache_manager.py) so
rule discovery is skipped on cache hits. Price data and the feature matrix are
always rebuilt so indicator values reflect the latest market data.

Debug JSON under {ticker}_ticker/ is written only by individual module __main__
blocks, not by engine(). Champion cache files are written to cache/ on miss.
"""

import sys
from datetime import datetime, timedelta
from typing import List, Optional

from data_fetcher import fetch_data
from matrix_creator import build_feature_matrix
from gini_engine import gini_engine
from best_signal_finder import gini_output_to_values, finder
from predictor import generate_predictions
from classes import Prediction
from cache_manager import get_champions, _save_champions_to_cache

DEFAULT_START_DATE = "2020-01-01"


def engine(ticker: str, target_date: Optional[str] = None) -> List[Prediction]:
    """
    Run the quant pipeline and return predictions for a date.

    Pipeline steps:
        1. Fetch historical price data from Yahoo Finance (2020-01-01 → target date)
        2. Build a fresh feature matrix with technical indicators and targets
        3. Load cached champion signals via get_champions(), or on cache miss:
           run gini_engine + finder and save results to cache/
        4. Evaluate champion rules against the target date's market data

    On a cache hit, steps 3 discovery is skipped (~25–30 s saved). The matrix is
    always rebuilt so live indicator values are current for the target date.

    Parameters:
        ticker: Stock symbol (e.g., "aapl").
        target_date: ISO date string (YYYY-MM-DD). Defaults to today.

    Returns:
        List[Prediction]: Predictions for champion signals triggered on target_date.

    Raises:
        ValueError: If no market data could be fetched for the ticker.
    """
    if target_date is None:
        target_date = datetime.today().strftime("%Y-%m-%d")

    end_date = (
        datetime.strptime(target_date, "%Y-%m-%d") + timedelta(days=1)
    ).strftime("%Y-%m-%d")

    raw_data = fetch_data(ticker, DEFAULT_START_DATE, end_date)
    if not raw_data:
        raise ValueError(f"No market data returned for ticker '{ticker}'.")

    matrix = build_feature_matrix(raw_data)

    champions = get_champions(ticker)
    if not champions:
        gini_results = gini_engine(matrix)
        champions = finder(
            gini_output_to_values(gini_results["Target"]),
            gini_output_to_values(gini_results["Target_90"]),
            gini_output_to_values(gini_results["Target_180"]),
            gini_output_to_values(gini_results["Target_365"]),
        )
        _save_champions_to_cache(ticker, champions)

    return generate_predictions(ticker, target_date, matrix, champions)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python engine.py <ticker> [date]")
        print("  date defaults to today (YYYY-MM-DD)")
        sys.exit(1)

    cli_ticker = sys.argv[1]
    cli_date = sys.argv[2] if len(sys.argv) > 2 else None

    print(f"Running pipeline for {cli_ticker.upper()}...")
    predictions = engine(cli_ticker, cli_date)

    date_label = cli_date or datetime.today().strftime("%Y-%m-%d")
    print("-" * 70)
    if not predictions:
        print(f"No champion trading signals were triggered on {date_label}.")
    else:
        print(f"Found {len(predictions)} active trading signals for {date_label}:")
        for p in predictions:
            print(p)
            print(f"   Conditions met: {', '.join(p.rules_matched)}")
    print("-" * 70)
