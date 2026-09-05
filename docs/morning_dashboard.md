# Morning Dashboard — setup & daily use

A local, **read-only** dashboard you open each morning. It shows your portfolio
P&L, fires **rule-based** exit alerts on your holdings, and ranks today's setups
by expected value after costs. It **never places orders** and is not investment
advice. Read [equity_findings.md](equity_findings.md) first: out-of-sample, the
honest default at ₹3,000 delivery is **NO TRADE**.

## 1. Run it

```bash
streamlit run dashboard/morning.py
```

Headless (for a scheduler / terminal):

```bash
python -m equity.daily            # print the morning report
python -m equity.daily --notify   # also send alerts to your configured channels
```

First run trains the scan model (~1–2 min) and caches it under `data/cache/equity/`.

## 2. Your holdings

**PAPER mode (default):** copy `data/portfolio.example.json` → `data/portfolio.json`
and list what you hold. `stop`/`target` may be `null` (filled from ATR using the
same 1.5×ATR / 1:3 geometry the backtest was validated on). This file is gitignored.

**LIVE mode (Groww, read-only):** create a local `.env` (gitignored) with your
API credentials — you set these yourself; the code only ever calls *read*
methods (holdings, prices). No order method is imported anywhere.

```
GROWW_API_KEY=...
GROWW_TOTP_SECRET=...        # or GROWW_API_SECRET=...
```

The SDK field names in `equity/portfolio.py::load_live_holdings` follow the
current `growwapi` docs; adjust the mapping if your SDK version differs.

## 3. Alerts / notifications (optional)

Alerts are hard rules: `STOP_HIT`, `TARGET_HIT`, `MAX_HOLDING_REACHED`,
`NEAR_STOP`, `CONCENTRATION`, `DRAWDOWN_HALT`, `DAILY_LOSS_HALT`.
To receive them off-screen, add to `.env` (your own bot / mailbox):

```
TELEGRAM_BOT_TOKEN=...   TELEGRAM_CHAT_ID=...
SMTP_HOST=...  SMTP_PORT=587  SMTP_USER=...  SMTP_PASS=...  ALERT_EMAIL_TO=...
```

## 4. Schedule it every morning (Windows Task Scheduler)

```powershell
schtasks /Create /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 08:45 /TN "MorningReport" ^
  /TR "cmd /c cd /d \"C:\Users\adith\Desktop\finance_self project\" && python -m equity.daily --notify"
```

## 5. Reading the scan honestly

- **Estimated probability** is the *out-of-sample* target-hit rate of the setup's
  strength bucket (STRONG ≈ 25%, MODERATE ≈ 21%, WEAK ≈ 16%), not the model's raw
  score (shown separately). The dashboard cannot be more confident than history.
- **EV after costs** uses the bucket's realized OOS expectancy minus the full
  delivery cost model. Intraday EV is shown for reference but is **unvalidated**.
- Every `NO TRADE` lists the exact gate that failed (R:R, EV, sizing, liquidity,
  positions, daily/weekly loss, drawdown).

## 6. Hard limits (edit `equity/risk.py::RiskLimits`)

₹3,000 max/position · ₹75 planned risk · R:R ≥ 1:3 · max 3 positions · 2 trades/day ·
daily loss ₹150 · weekly loss ₹300 · 10% drawdown halt · min liquidity ₹25 cr/day.
