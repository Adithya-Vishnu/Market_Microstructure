"""
equity/scan.py
Daily opportunity scan: score today's setups, compute EV after costs from
OUT-OF-SAMPLE evidence, size by risk, apply every hard gate, and rank.

Honesty notes baked in:
  * ``entry`` is an ESTIMATE (last close); the real entry is tomorrow's open.
  * The model's raw score only *buckets* a setup (STRONG / MODERATE / WEAK).
    The displayed probability and the EV come from what that bucket actually
    returned in embargoed walk-forward (``oos_bucket_stats``) -- so the scan can
    never be more confident than history was. Raw scores are shown separately.
  * Costs default to DELIVERY (any overnight hold). Intraday EV is shown too,
    but intraday is unvalidated (see docs/equity_findings.md).
  * Most days the correct output is NO TRADE.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from equity.costs import CostConfig, round_trip
from equity.features import FEATURE_COLUMNS, build_features
from equity.labeling import BarrierParams
from equity.risk import PortfolioState, RiskLimits, check_setup, size_position
from equity.walkforward import _default_model, build_dataset, oos_bucket_stats

MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "cache" / "equity" / "scan_model.joblib"


@dataclass
class ModelBundle:
    model: object
    thr90: float
    thr95: float
    oos: dict                # bucket -> {n, p_target, e_r}  (out-of-sample, empirical)
    params: BarrierParams
    trained_rows: int


def train_or_load(universe: Dict[str, pd.DataFrame], params: BarrierParams,
                  force: bool = False) -> ModelBundle:
    import joblib
    if MODEL_PATH.exists() and not force:
        try:
            b = joblib.load(MODEL_PATH)
            if getattr(b, "oos", None) and b.params == params:
                return b
        except Exception:  # noqa: BLE001 - stale/incompatible cache -> retrain
            pass
    ds = build_dataset(universe, params)
    oos = oos_bucket_stats(ds, params)            # walk-forward, embargoed
    spw = (ds["label"] == 0).sum() / max(1, (ds["label"] == 1).sum())
    model = _default_model(spw)
    model.fit(ds[FEATURE_COLUMNS], ds["label"])   # final model on all history (scoring only)
    p = model.predict_proba(ds[FEATURE_COLUMNS])[:, 1]
    bundle = ModelBundle(model=model, thr90=float(np.quantile(p, 0.90)),
                         thr95=float(np.quantile(p, 0.95)), oos=oos,
                         params=params, trained_rows=int(len(ds)))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def scan(universe: Dict[str, pd.DataFrame], bundle: ModelBundle,
         limits: RiskLimits = RiskLimits(), state: Optional[PortfolioState] = None,
         cfg: CostConfig = CostConfig()) -> pd.DataFrame:
    state = state or PortfolioState()
    P = bundle.params
    rows = []
    for sym, df in universe.items():
        f = build_features(df)
        last = f.iloc[-1]
        if last[FEATURE_COLUMNS].isna().any() or not np.isfinite(last["atr"]) or last["atr"] <= 0:
            continue
        entry = float(last["close"])                     # estimate of tomorrow's open
        stop_dist = P.stop_mult * float(last["atr"])
        stop = entry - stop_dist
        target = entry + P.rr * stop_dist
        score = float(bundle.model.predict_proba(last[FEATURE_COLUMNS].to_frame().T)[0, 1])
        strength = "STRONG" if score >= bundle.thr95 else ("MODERATE" if score >= bundle.thr90 else "WEAK")
        o = bundle.oos.get(strength, {})
        p_oos = float(o.get("p_target", float("nan")))
        e_r = float(o.get("e_r", float("nan")))        # OOS gross expectancy for this bucket

        sz = size_position(entry, stop, limits)
        risk_rs = sz.planned_risk if sz.ok else limits.risk_budget
        value = sz.position_value if sz.ok else limits.max_capital
        cost_del = round_trip(value, value, "delivery", cfg).total
        cost_int = round_trip(value, value, "intraday", cfg).total
        ev_del = (e_r - cost_del / risk_rs) * risk_rs if np.isfinite(e_r) else float("nan")
        ev_int = (e_r - cost_int / risk_rs) * risk_rs if np.isfinite(e_r) else float("nan")

        turnover_cr = float((df["close"] * df["volume"]).tail(60).median() / 1e7)
        decision = check_setup(entry, stop, target, ev_del if np.isfinite(ev_del) else -1e9,
                               turnover_cr, state, limits)
        if strength == "WEAK" and decision.trade:
            decision.trade = False
            decision.reasons.append(f"model score {score:.2f} below top-decile cutoff {bundle.thr90:.2f}")

        rows.append({
            "symbol": sym, "entry_est": round(entry, 2), "stop": round(stop, 2), "target": round(target, 2),
            "rr": P.rr, "shares": sz.shares,
            "capital": round(sz.position_value if sz.ok else 0.0, 0),
            "planned_loss": round(sz.planned_risk if sz.ok else 0.0, 0),
            "potential_profit": round((sz.planned_risk if sz.ok else 0.0) * P.rr, 0),
            "p_target_oos": round(p_oos, 3), "model_score": round(score, 3),
            "ev_delivery": round(ev_del, 1), "ev_intraday_ref": round(ev_int, 1),
            "liquidity_cr": round(turnover_cr, 0), "strength": strength,
            "decision": "TRADE" if decision.trade else "NO TRADE",
            "reasons": "; ".join(decision.reasons) if decision.reasons else "all gates passed",
        })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["decision", "ev_delivery"], ascending=[True, False]).reset_index(drop=True)
    return out


def opportunity_card(r: pd.Series) -> str:
    """The mandated TRADE OPPORTUNITY report block for one row."""
    return (
        f"TRADE OPPORTUNITY\n"
        f"Symbol: {r['symbol']}\nDirection: LONG\n"
        f"Entry (est. next open): {r['entry_est']}\nStop: {r['stop']}\n"
        f"Target 1: {r['target']}\nTarget 2: n/a\n"
        f"Capital allocated: Rs.{r['capital']:.0f} ({int(r['shares'])} sh)\n"
        f"Maximum planned loss: Rs.{r['planned_loss']:.0f}\n"
        f"Potential profit: Rs.{r['potential_profit']:.0f}\nR:R: 1:{r['rr']:.0f}\n"
        f"Estimated probability (out-of-sample, {r['strength']} bucket): {r['p_target_oos']*100:.0f}%  "
        f"[raw model score {r['model_score']:.2f}]\n"
        f"Expected value after costs: Rs.{r['ev_delivery']:+.0f} (delivery) / "
        f"Rs.{r['ev_intraday_ref']:+.0f} (intraday-ref, unvalidated)\n"
        f"Signal strength: {r['strength']}\n"
        f"Reason: ATR-based 1:{r['rr']:.0f} barrier setup; EV from walk-forward bucket outcomes\n"
        f"Risk factors: {r['reasons']}\n"
        f"Decision: {r['decision']}"
    )
