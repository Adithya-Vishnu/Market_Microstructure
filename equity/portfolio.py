"""
equity/portfolio.py
Read-only portfolio access + P&L.

Two modes, chosen automatically:
  LIVE  -- if Groww API credentials are present in the environment / a local
           ``.env`` (GROWW_API_KEY + GROWW_API_SECRET or GROWW_TOTP_SECRET), read
           holdings and last prices through the official ``growwapi`` SDK.
           ONLY read methods are ever called. No order method is imported.
  PAPER -- otherwise, read ``data/portfolio.json`` (your own list of holdings)
           and use the last daily close from the free data layer as the price.

Symbols are stored yfinance-style (``RELIANCE.NS``); the Groww trading symbol
is the same without the suffix.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAPER_FILE = ROOT / "data" / "portfolio.json"
EXAMPLE_FILE = ROOT / "data" / "portfolio.example.json"


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines) -- no extra dependency."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def live_credentials_present() -> bool:
    _load_dotenv()
    return bool(os.environ.get("GROWW_API_KEY")) and bool(
        os.environ.get("GROWW_API_SECRET") or os.environ.get("GROWW_TOTP_SECRET"))


def groww_symbol(sym: str) -> str:
    return sym[:-3] if sym.endswith(".NS") else sym


@dataclass
class Holding:
    symbol: str
    qty: float
    avg_price: float
    entry_date: str                 # YYYY-MM-DD
    stop: Optional[float] = None
    target: Optional[float] = None
    ltp: Optional[float] = None
    prev_close: Optional[float] = None

    @property
    def days_held(self) -> int:
        try:
            return (date.today() - datetime.strptime(self.entry_date, "%Y-%m-%d").date()).days
        except ValueError:
            return 0


# --------------------------------------------------------------------------- #
# loading holdings
# --------------------------------------------------------------------------- #
def load_paper_holdings(path: Path = PAPER_FILE) -> List[Holding]:
    src = path if path.exists() else EXAMPLE_FILE
    if not src.exists():
        return []
    raw = json.loads(src.read_text())
    return [Holding(**{k: v for k, v in h.items() if k in Holding.__dataclass_fields__})
            for h in raw.get("holdings", [])]


def _groww_client():  # pragma: no cover - needs creds + network
    from growwapi import GrowwAPI  # read-only usage only
    key = os.environ["GROWW_API_KEY"]
    if os.environ.get("GROWW_TOTP_SECRET"):
        import pyotp
        totp = pyotp.TOTP(os.environ["GROWW_TOTP_SECRET"]).now()
        token = GrowwAPI.get_access_token(api_key=key, totp=totp)
    else:
        token = GrowwAPI.get_access_token(api_key=key, secret=os.environ["GROWW_API_SECRET"])
    return GrowwAPI(token)


def load_live_holdings() -> List[Holding]:  # pragma: no cover - needs creds + network
    """Holdings via the Groww SDK (READ ONLY). Field names follow the SDK docs;
    adjust the mapping below if your SDK version differs."""
    api = _groww_client()
    resp = api.get_holdings_for_user(timeout=10)
    out: List[Holding] = []
    for h in resp.get("holdings", []):
        sym = h.get("trading_symbol") or h.get("symbol")
        qty = float(h.get("quantity", 0) or 0)
        if not sym or qty <= 0:
            continue
        out.append(Holding(symbol=f"{sym}.NS", qty=qty,
                           avg_price=float(h.get("average_price", 0) or 0),
                           entry_date=str(h.get("created_at", date.today()))[:10]))
    return out


def load_holdings() -> tuple[List[Holding], str]:
    """Returns (holdings, mode) with mode in {'LIVE', 'PAPER'}."""
    if live_credentials_present():
        try:
            return load_live_holdings(), "LIVE"
        except Exception as e:  # noqa: BLE001 - fall back rather than crash the dashboard
            print(f"  ! live holdings failed ({type(e).__name__}: {e}); using paper file")
    return load_paper_holdings(), "PAPER"


# --------------------------------------------------------------------------- #
# prices + levels
# --------------------------------------------------------------------------- #
def fetch_prices(holdings: List[Holding], mode: str) -> Dict[str, pd.DataFrame]:
    """Attach ltp/prev_close to each holding. Returns the daily frames used
    (needed downstream for ATR-based levels). LIVE uses SDK LTP when available,
    else the last daily close (labelled as such in the UI)."""
    from equity.data import load_daily
    frames: Dict[str, pd.DataFrame] = {}
    today = date.today().isoformat()
    for h in holdings:
        try:
            df = load_daily(h.symbol, start="2023-01-01", end=today, cache=False)
        except Exception:  # noqa: BLE001
            df = pd.DataFrame()
        frames[h.symbol] = df
        if len(df) >= 2:
            h.ltp = float(df["close"].iloc[-1])
            h.prev_close = float(df["close"].iloc[-2])
    if mode == "LIVE":  # pragma: no cover
        try:
            api = _groww_client()
            for h in holdings:
                q = api.get_ltp(segment="CASH", exchange_trading_symbols=f"NSE_{groww_symbol(h.symbol)}")
                val = next(iter(q.values())) if isinstance(q, dict) and q else None
                if val:
                    h.ltp = float(val)
        except Exception as e:  # noqa: BLE001
            print(f"  ! live LTP failed ({type(e).__name__}); using last close")
    return frames


def assign_levels(holdings: List[Holding], frames: Dict[str, pd.DataFrame],
                  stop_mult: float = 1.5, rr: float = 3.0) -> None:
    """Fill missing stop/target from ATR around the holding's entry price.
    (The same barrier geometry the backtest was validated on.)"""
    from equity.features import average_true_range
    for h in holdings:
        df = frames.get(h.symbol)
        if h.stop is not None and h.target is not None:
            continue
        if df is None or len(df) < 20:
            continue
        atr = float(average_true_range(df, 14).iloc[-1])
        if not atr or atr != atr:
            continue
        if h.stop is None:
            h.stop = round(h.avg_price - stop_mult * atr, 2)
        if h.target is None:
            h.target = round(h.avg_price + rr * stop_mult * atr, 2)


def summarize(holdings: List[Holding]) -> tuple[pd.DataFrame, dict]:
    rows = []
    for h in holdings:
        ltp = h.ltp if h.ltp is not None else h.avg_price
        value = ltp * h.qty
        cost = h.avg_price * h.qty
        day = (ltp - h.prev_close) * h.qty if h.prev_close else 0.0
        rows.append({
            "symbol": h.symbol, "qty": h.qty, "avg": h.avg_price, "ltp": ltp,
            "value": value, "pnl": value - cost, "pnl_pct": (ltp / h.avg_price - 1) * 100 if h.avg_price else 0.0,
            "day_pnl": day, "stop": h.stop, "target": h.target, "days_held": h.days_held,
        })
    df = pd.DataFrame(rows)
    total_value = float(df["value"].sum()) if len(df) else 0.0
    if len(df):
        df["weight_pct"] = df["value"] / total_value * 100 if total_value else 0.0
    totals = {
        "value": total_value,
        "cost": float((df["avg"] * df["qty"]).sum()) if len(df) else 0.0,
        "pnl": float(df["pnl"].sum()) if len(df) else 0.0,
        "day_pnl": float(df["day_pnl"].sum()) if len(df) else 0.0,
        "n": int(len(df)),
        "max_weight_pct": float(df["weight_pct"].max()) if len(df) else 0.0,
    }
    return df, totals
