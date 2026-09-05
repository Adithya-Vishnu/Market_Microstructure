"""
equity/walkforward.py
Out-of-sample proof harness: does an ML-selected subset of asymmetric-R:R setups
have positive expectancy AFTER costs? And how does an account behave over many
trades (the ruin question)?

Method (leakage-controlled):
  * pool (features -> triple-barrier label + realized R) across the universe,
    sorted by time;
  * expanding-window walk-forward with an embargo gap (>= max_holding) between
    train and test so a train label can't peek into the test window;
  * each fold: fit a calibrated-ish gradient-boosted classifier on train, rank
    test setups by predicted P(target), take the top ``select_frac``, and measure
    the *realized* net R of those OOS picks (empirical, not model-implied);
  * Monte-Carlo bootstrap the pooled OOS net-R sequence for terminal-PnL and
    losing-streak distributions.

Run:  python -m equity.walkforward
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from equity.costs import CostConfig, round_trip
from equity.features import build_features, feature_list
from equity.labeling import BarrierParams, label_symbol


def build_dataset(universe: dict[str, pd.DataFrame], params: BarrierParams,
                  market: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    cols = feature_list(market is not None)
    rows = []
    for sym, df in universe.items():
        f = build_features(df, market)
        lab = label_symbol(f, params)
        x = f.loc[lab.index, cols].copy().reset_index(drop=True)
        x["label"] = lab["label"].values
        x["r"] = lab["r_multiple"].values
        x["date"] = lab.index.values
        x["symbol"] = sym
        rows.append(x.dropna(subset=cols))
    return pd.concat(rows, ignore_index=True).sort_values("date").reset_index(drop=True)


def _default_model(scale_pos_weight: float):
    from xgboost import XGBClassifier
    return XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
        eval_metric="logloss", n_jobs=-1, random_state=0, tree_method="hist",
    )


@dataclass
class WFResult:
    folds: list
    pooled_net_R_delivery: np.ndarray
    pooled_net_R_intraday: np.ndarray
    gross_ER: float
    mean_auc: float


def walk_forward(ds: pd.DataFrame, params: BarrierParams, cfg: CostConfig = CostConfig(),
                 risk_rupees: float = 75.0, n_folds: int = 5, init_frac: float = 0.40,
                 select_frac: float = 0.10,
                 model_factory: Callable = _default_model) -> WFResult:
    from sklearn.metrics import roc_auc_score

    cols = [c for c in ds.columns if c not in ("label", "r", "date", "symbol")]
    cost_del = round_trip(3000, 3000, "delivery", cfg).total / risk_rupees
    cost_int = round_trip(3000, 3000, "intraday", cfg).total / risk_rupees
    embargo = pd.Timedelta(days=int(params.max_holding * 1.6))

    qs = np.linspace(init_frac, 1.0, n_folds + 1)
    bounds = pd.to_datetime(pd.Series(ds["date"]).quantile(qs).values)

    folds, pooled, aucs = [], [], []
    for k in range(n_folds):
        te_s, te_e = bounds[k], bounds[k + 1]
        tr = ds[ds["date"] < te_s - embargo]
        te = ds[(ds["date"] >= te_s) & (ds["date"] < te_e)]
        if len(te) < 200 or tr["label"].nunique() < 2:
            continue
        spw = (tr["label"] == 0).sum() / max(1, (tr["label"] == 1).sum())
        model = model_factory(spw)
        model.fit(tr[cols], tr["label"])
        p = model.predict_proba(te[cols])[:, 1]
        auc = float(roc_auc_score(te["label"], p)) if te["label"].nunique() > 1 else float("nan")
        aucs.append(auc)
        sel = te[p >= np.quantile(p, 1 - select_frac)]
        pooled.append(sel["r"].values)
        folds.append({
            "fold": k, "train": int(len(tr)), "test": int(len(te)), "auc": round(auc, 3),
            "selected": int(len(sel)),
            "gross_ER": round(float(sel["r"].mean()), 3),
            "net_ER_delivery": round(float(sel["r"].mean() - cost_del), 3),
        })
    R = np.concatenate(pooled) if pooled else np.array([])
    return WFResult(folds, R - cost_del, R - cost_int,
                    float(R.mean()) if len(R) else float("nan"),
                    float(np.nanmean(aucs)) if aucs else float("nan"))


def monte_carlo(net_R: np.ndarray, risk_rupees: float = 75.0,
                horizons=(100, 500, 1000), paths: int = 4000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for n in horizons:
        draws = rng.choice(net_R, size=(paths, n), replace=True)
        term = risk_rupees * draws.sum(axis=1)
        losing = draws < 0
        streak = np.array([_max_run(row) for row in losing])
        out.append({
            "trades": n,
            "median_pnl": round(float(np.median(term))),
            "p5_pnl": round(float(np.percentile(term, 5))),
            "p95_pnl": round(float(np.percentile(term, 95))),
            "p_account_down": round(float(np.mean(term < 0)), 3),
            "p_streak_ge_10": round(float(np.mean(streak >= 10)), 3),
        })
    return out


def _max_run(mask: np.ndarray) -> int:
    mx = c = 0
    for v in mask:
        c = c + 1 if v else 0
        mx = max(mx, c)
    return mx


def oos_bucket_stats(ds: pd.DataFrame, params: BarrierParams, n_folds: int = 5,
                     init_frac: float = 0.40,
                     model_factory: Callable = _default_model) -> dict:
    """What STRONG / MODERATE / WEAK setups *actually* returned out-of-sample.

    Within each embargoed walk-forward fold, setups are bucketed by the model's
    score quantile (top 5% = STRONG, next 5% = MODERATE, rest = WEAK) and we
    record the realized R and target-hit rate. These OOS numbers -- not the raw
    model probability -- are what the daily scan uses for EV and the displayed
    probability, so the dashboard can't be more confident than history was.
    """
    cols = [c for c in ds.columns if c not in ("label", "r", "date", "symbol")]
    embargo = pd.Timedelta(days=int(params.max_holding * 1.6))
    qs = np.linspace(init_frac, 1.0, n_folds + 1)
    bounds = pd.to_datetime(pd.Series(ds["date"]).quantile(qs).values)
    acc = {b: {"r": [], "label": []} for b in ("STRONG", "MODERATE", "WEAK")}
    for k in range(n_folds):
        tr = ds[ds["date"] < bounds[k] - embargo]
        te = ds[(ds["date"] >= bounds[k]) & (ds["date"] < bounds[k + 1])]
        if len(te) < 200 or tr["label"].nunique() < 2:
            continue
        spw = (tr["label"] == 0).sum() / max(1, (tr["label"] == 1).sum())
        model = model_factory(spw)
        model.fit(tr[cols], tr["label"])
        p = model.predict_proba(te[cols])[:, 1]
        q95, q90 = np.quantile(p, 0.95), np.quantile(p, 0.90)
        bucket = np.where(p >= q95, "STRONG", np.where(p >= q90, "MODERATE", "WEAK"))
        for b in acc:
            m = bucket == b
            acc[b]["r"].append(te["r"].to_numpy()[m])
            acc[b]["label"].append(te["label"].to_numpy()[m])
    out = {}
    for b, v in acc.items():
        r = np.concatenate(v["r"]) if v["r"] else np.array([])
        lab = np.concatenate(v["label"]) if v["label"] else np.array([])
        out[b] = {
            "n": int(len(r)),
            "p_target": float(lab.mean()) if len(lab) else float("nan"),
            "e_r": float(r.mean()) if len(r) else float("nan"),
        }
    return out


def _main():
    from equity.data import DEFAULT_UNIVERSE, load_universe
    params = BarrierParams(stop_mult=1.5, rr=3.0, max_holding=20)
    uni = load_universe(DEFAULT_UNIVERSE, start="2015-01-01", end="2025-09-01")
    ds = build_dataset(uni, params)
    print(f"dataset: {len(ds):,} setups across {ds['symbol'].nunique()} symbols; "
          f"target-hit rate={ds['label'].mean():.3f}")
    res = walk_forward(ds, params)
    print(f"\nwalk-forward (top 10% by P(target), embargoed):  mean OOS AUC={res.mean_auc:.3f}")
    for f in res.folds:
        print("  ", f)
    print(f"\npooled OOS gross E[R]={res.gross_ER:+.3f}   "
          f"net E[R] delivery={res.pooled_net_R_delivery.mean():+.3f}   "
          f"net E[R] intraday-ref={res.pooled_net_R_intraday.mean():+.3f}")
    print("\nMonte-Carlo terminal PnL (Rs.75 risk/trade):")
    print("  DELIVERY (real cost for multi-day holds):")
    for r in monte_carlo(res.pooled_net_R_delivery):
        print("   ", r)
    print("  INTRADAY-reference (only if the edge holds intraday & squares off same-day):")
    for r in monte_carlo(res.pooled_net_R_intraday):
        print("   ", r)


if __name__ == "__main__":
    _main()
