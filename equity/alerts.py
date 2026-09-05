"""
equity/alerts.py
Rule-based alerts for OPEN holdings + a notifier you control.

An alert is a hard rule firing (stop hit, target hit, drawdown breach, ...) --
never an opinion. Notifications are OFF unless you set a channel in your local
.env:
  Telegram : TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID   (your own bot -> your chat)
  Email    : SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASS, ALERT_EMAIL_TO
"""
from __future__ import annotations

import json
import os
import smtplib
import urllib.parse
import urllib.request
from dataclasses import dataclass
from email.message import EmailMessage
from typing import List

import pandas as pd

from equity.risk import RiskLimits, PortfolioState, exit_rule


@dataclass
class Alert:
    level: str      # "EXIT" (act now per rules) | "WARN" | "INFO"
    symbol: str
    rule: str
    message: str


def evaluate(holdings_df: pd.DataFrame, totals: dict, state: PortfolioState,
             limits: RiskLimits = RiskLimits(), max_holding: int = 20) -> List[Alert]:
    alerts: List[Alert] = []
    for _, r in holdings_df.iterrows():
        rule = exit_rule(r["ltp"], r["stop"], r["target"], int(r["days_held"]), max_holding)
        if rule == "STOP_HIT":
            alerts.append(Alert("EXIT", r["symbol"], rule,
                                f"{r['symbol']}: LTP {r['ltp']:.2f} <= stop {r['stop']:.2f}. "
                                f"Predefined stop-loss rule triggered (P&L Rs.{r['pnl']:+.0f})."))
        elif rule == "TARGET_HIT":
            alerts.append(Alert("EXIT", r["symbol"], rule,
                                f"{r['symbol']}: LTP {r['ltp']:.2f} >= target {r['target']:.2f}. "
                                f"Target rule triggered -- book per plan (P&L Rs.{r['pnl']:+.0f})."))
        elif rule == "MAX_HOLDING_REACHED":
            alerts.append(Alert("EXIT", r["symbol"], rule,
                                f"{r['symbol']}: held {int(r['days_held'])}d >= max {max_holding}d. "
                                f"Time-stop rule triggered (P&L Rs.{r['pnl']:+.0f})."))
        elif r["stop"] is not None and r["ltp"] <= r["stop"] * 1.01:
            alerts.append(Alert("WARN", r["symbol"], "NEAR_STOP",
                                f"{r['symbol']}: LTP {r['ltp']:.2f} within 1% of stop {r['stop']:.2f}."))
        if r.get("weight_pct", 0) > limits.max_single_name_pct * 100:
            alerts.append(Alert("WARN", r["symbol"], "CONCENTRATION",
                                f"{r['symbol']} is {r['weight_pct']:.0f}% of portfolio "
                                f"(cap {limits.max_single_name_pct*100:.0f}%)."))

    if state.drawdown >= limits.max_drawdown:
        alerts.append(Alert("EXIT", "PORTFOLIO", "DRAWDOWN_HALT",
                            f"Drawdown {state.drawdown*100:.1f}% >= {limits.max_drawdown*100:.0f}%. "
                            "Hard rule: no new trades; review all positions."))
    if totals.get("day_pnl", 0.0) <= -limits.max_daily_loss:
        alerts.append(Alert("EXIT", "PORTFOLIO", "DAILY_LOSS_HALT",
                            f"Day P&L Rs.{totals['day_pnl']:+.0f} breached daily loss limit "
                            f"Rs.{limits.max_daily_loss:.0f}. No new trades today."))
    return alerts


def format_alerts(alerts: List[Alert]) -> str:
    if not alerts:
        return "No rule-based alerts. Nothing requires action."
    lines = []
    for a in alerts:
        lines.append(f"[{a.level}] {a.rule} -- {a.message}")
    return "\n".join(lines)


def notify(alerts: List[Alert], subject: str = "Morning dashboard alerts") -> dict:
    """Send alerts through whichever channels are configured. Returns status."""
    from equity.portfolio import _load_dotenv
    _load_dotenv()
    status = {"telegram": "not configured", "email": "not configured"}
    if not alerts:
        return status
    body = format_alerts(alerts)

    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat:
        try:
            data = urllib.parse.urlencode({"chat_id": chat, "text": f"{subject}\n\n{body}"}).encode()
            req = urllib.request.Request(f"https://api.telegram.org/bot{tok}/sendMessage", data=data)
            with urllib.request.urlopen(req, timeout=15) as r:
                status["telegram"] = "sent" if r.status == 200 else f"http {r.status}"
        except Exception as e:  # noqa: BLE001
            status["telegram"] = f"failed: {type(e).__name__}"

    host, to = os.environ.get("SMTP_HOST"), os.environ.get("ALERT_EMAIL_TO")
    if host and to:
        try:
            msg = EmailMessage()
            msg["Subject"], msg["From"], msg["To"] = subject, os.environ.get("SMTP_USER", to), to
            msg.set_content(body)
            with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", "587")), timeout=20) as s:
                s.starttls()
                if os.environ.get("SMTP_USER"):
                    s.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASS", ""))
                s.send_message(msg)
            status["email"] = "sent"
        except Exception as e:  # noqa: BLE001
            status["email"] = f"failed: {type(e).__name__}"
    return status
