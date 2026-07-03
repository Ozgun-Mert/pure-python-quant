"""
Champion signal cache module for the Pure Python Quant pipeline.

Rule discovery via the Gini Engine is computationally expensive (~25–30 seconds
per ticker). This module persists the eight champion signals selected by
best_signal_finder so subsequent engine() calls can skip rediscovery when a
valid cache entry exists.

Cache files are stored under cache/ as {ticker}_champions.json (gitignored).
Each entry includes a last_updated timestamp and expires after CACHE_EXPIRY_DAYS.
Price data and the feature matrix are always rebuilt on every engine() call so
live predictions reflect the latest market data; only champion selection is cached.
"""

import json
import os
from datetime import datetime, timedelta
from typing import Dict, Optional

from classes import Value

CACHE_DIR = "cache"
CACHE_EXPIRY_DAYS = 30


def _get_cache_file_path(ticker: str) -> str:
    """
    Build the on-disk path for a ticker's champion cache file.

    Creates the cache/ directory if it does not exist. File names are lowercase
    (e.g. cache/aapl_champions.json) so lookups are case-insensitive.

    Parameters:
        ticker: Stock symbol (e.g., "AAPL" or "aapl").

    Returns:
        str: Absolute-style path string to the ticker's cache JSON file.
    """
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)

    return os.path.join(CACHE_DIR, f"{ticker.lower()}_champions.json")


def _load_cached_champions(ticker: str) -> Optional[Dict[str, Value]]:
    """
    Load champion signals from disk if a fresh cache entry exists.

    Reads the ticker's cache file, validates the last_updated timestamp against
    CACHE_EXPIRY_DAYS (30 days), and deserializes each champion Value object.
    Returns None when the file is missing, expired, or unreadable — signalling
    a cache miss to the caller.

    Parameters:
        ticker: Stock symbol whose champions should be loaded.

    Returns:
        dict | None: Flat champions dict (eight keys from finder()) mapping to
                     Value objects or None slots. None on cache miss or expiry.
    """
    file_path = _get_cache_file_path(ticker)

    if not os.path.exists(file_path):
        return None

    with open(file_path, "r", encoding="utf-8") as f:
        cached_data = json.load(f)

    last_updated = datetime.fromisoformat(cached_data["last_updated"])
    if datetime.now() - last_updated > timedelta(days=CACHE_EXPIRY_DAYS):
        return None

    print(f"Cache hit for {ticker.upper()}. Skipping rule discovery.")

    champions = {}
    for key, val_dict in cached_data["champions"].items():
        champions[key] = Value.from_dict(val_dict) if val_dict else None

    return champions


def _save_champions_to_cache(ticker: str, champions: Dict[str, Value]) -> None:
    """
    Persist champion signals to disk for future engine() calls.

    Serializes each Value via to_dict(), records the current timestamp, and
    writes a JSON file under cache/. Called by engine.py after a cache miss
    once gini_engine and finder have completed.

    Parameters:
        ticker: Stock symbol whose champions are being saved.
        champions: Flat dict of eight champion Value objects from finder().
    """
    file_path = _get_cache_file_path(ticker)

    if not os.path.exists(os.path.dirname(file_path)):
        os.makedirs(os.path.dirname(file_path))

    serialized_champions = {
        key: (val.to_dict() if val else None)
        for key, val in champions.items()
    }

    cache_data = {
        "last_updated": datetime.now().isoformat(),
        "ticker": ticker.lower(),
        "champions": serialized_champions,
    }

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, indent=4)

    print(f"Champions for {ticker.upper()} saved to cache.")


def get_champions(ticker: str) -> Optional[Dict[str, Value]]:
    """
    Public entry point for loading cached champion signals.

    Thin wrapper around _load_cached_champions() used by engine.py before
    deciding whether to run the Gini Engine and champion selection.

    Parameters:
        ticker: Stock symbol (e.g., "aapl").

    Returns:
        dict | None: Cached champions on hit; None on miss (triggers discovery).
    """
    return _load_cached_champions(ticker)