"""
equity/data.py
Data layer for the equity system.

Two backends, deliberately separated:

* :func:`load_daily` -- FREE split/dividend-adjusted NSE **daily** OHLCV via
  yfinance. This is the backtesting backbone: it has *years* of history, which is
  what honest walk-forward validation needs. Cached to parquet.

* :func:`groww_live_quote` -- a documented STUB for the official ``growwapi`` SDK,
  used only for the live read-only signal scan. It needs your API credentials in a
  local ``.env`` (never committed) and is NOT called during backtesting. It never
  places orders -- only reads quotes/candles.

Groww's own historical API gives candles only (1-min floor, ~3 months intraday,
full daily) and NO tick/order-book history, so microstructure features from the
crypto lab cannot be reproduced here -- see the project README.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "equity"

# A small, liquid large-cap universe (NSE). Liquid names keep the min-liquidity
# constraint satisfied and the adjusted history clean. Override as needed.
DEFAULT_UNIVERSE: List[str] = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "KOTAKBANK.NS",
    "AXISBANK.NS", "HINDUNILVR.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "WIPRO.NS", "ADANIPORTS.NS",
    "ASIANPAINT.NS", "NTPC.NS", "POWERGRID.NS", "ULTRACEMCO.NS", "NESTLEIND.NS",
]

_COLS = ["open", "high", "low", "close", "volume"]


def _cache_path(symbol: str, start: str, end: str, interval: str) -> Path:
    safe = symbol.replace(".", "_")
    return CACHE_DIR / f"{safe}_{interval}_{start}_{end}.parquet"


def _flatten(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """yfinance returns MultiIndex (field, ticker) columns even for one ticker."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel("Ticker", axis=1) if "Ticker" in df.columns.names else df.droplevel(1, axis=1)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df.dropna()


def load_daily(
    symbol: str,
    start: str = "2015-01-01",
    end: str = "2024-12-31",
    interval: str = "1d",
    cache: bool = True,
) -> pd.DataFrame:
    """Adjusted daily OHLCV for one symbol as a DataFrame indexed by date."""
    pq = _cache_path(symbol, start, end, interval)
    if cache and pq.exists():
        return pd.read_parquet(pq)

    import yfinance as yf  # imported lazily so tests/backtests can run offline on cache
    raw = yf.download(symbol, start=start, end=end, interval=interval,
                      progress=False, auto_adjust=True, threads=False)
    if raw is None or len(raw) == 0:
        raise RuntimeError(f"no data returned for {symbol} ({start}..{end})")
    df = _flatten(raw, symbol)
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(pq)
    return df


def load_universe(
    symbols: Optional[Iterable[str]] = None,
    start: str = "2015-01-01",
    end: str = "2024-12-31",
    interval: str = "1d",
    pause: float = 0.4,
) -> dict[str, pd.DataFrame]:
    """Load many symbols into ``{symbol: DataFrame}``; skips symbols that fail."""
    symbols = list(symbols) if symbols is not None else DEFAULT_UNIVERSE
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            out[sym] = load_daily(sym, start, end, interval)
        except Exception as e:  # noqa: BLE001 - one bad symbol shouldn't kill the run
            print(f"  ! skip {sym}: {type(e).__name__}: {e}")
            continue
        if not _cache_path(sym, start, end, interval).exists():
            time.sleep(pause)  # be polite to the source on cold fetches
    return out


def audit(df: pd.DataFrame) -> dict:
    """Data-quality report: gaps, duplicate dates, obvious bad rows."""
    idx = df.index
    gaps = idx.to_series().diff().dt.days
    bad_ohlc = int(((df["high"] < df["low"]) |
                    (df["close"] <= 0) | (df["open"] <= 0)).sum())
    return {
        "rows": int(len(df)),
        "start": str(idx.min().date()) if len(df) else None,
        "end": str(idx.max().date()) if len(df) else None,
        "monotonic": bool(idx.is_monotonic_increasing),
        "duplicate_dates": int(idx.duplicated().sum()),
        "max_gap_days": int(gaps.max()) if len(df) > 1 else 0,
        "bad_ohlc_rows": bad_ohlc,
        "median_daily_turnover_cr": round(
            float((df["close"] * df["volume"]).median() / 1e7), 2),  # Rs. crore
    }


# --------------------------------------------------------------------------- #
# Live (read-only) -- Groww SDK stub. NOT used in backtesting. Never places orders.
# --------------------------------------------------------------------------- #
def groww_live_quote(symbols: Iterable[str]):  # pragma: no cover - needs creds + network
    """Fetch live quotes via the official growwapi SDK for the signal scan.

    Requires GROWW_API_KEY / GROWW_API_SECRET (or GROWW_TOTP_SECRET) in the
    environment (e.g. a local .env). This function READS quotes only; it never
    imports or calls any order-placement method. Wire this up only when you're
    ready for live scanning; backtests never touch it.
    """
    raise NotImplementedError(
        "Live Groww scanning is intentionally not wired yet. Set GROWW_API_KEY / "
        "GROWW_TOTP_SECRET in a local .env and implement read-only quote/candle "
        "calls via the growwapi SDK here. No order methods will be used."
    )
