"""Shared helpers of the research scripts: loading the event sets, the time split, the tree models."""
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from btcx.features import FEATURES

VAL_START = pd.Timestamp("2025-01-01").value // 10**6
TEST_START = pd.Timestamp("2026-01-01").value // 10**6
FEE_TAKER = 0.0005
LABEL_RET = 2 * FEE_TAKER


BASIC = ["ts", "dir", "etype", "wave", "level", "entry_px", "exit_px", "exit_ts", "closed", "bars_held", "gross_ret",
         "mfe_atr", "mae_atr", "tb30", "atr_at_signal", "bars_in_run", "prior_run", "run_start", "i"]


def load(path, features=True):
    """Closed events of one candidate set with label and time split; ``features=False`` keeps memory small."""
    ev = pd.read_parquet(path, columns=None if features else BASIC)
    ev = ev[ev["closed"] == 1].reset_index(drop=True)
    if features:
        ev[FEATURES] = ev[FEATURES].fillna(0.0).astype("float32")
    ev["label"] = (ev["gross_ret"] > LABEL_RET).astype("int8")
    ev["split"] = np.where(ev["ts"] < VAL_START, "train", np.where(ev["ts"] < TEST_START, "val", "test"))
    return ev


def fit_gbm(ev, target="label", params=None, rounds=3000, features=FEATURES, seed=7, verbose=True):
    """Gradient-boosted trees with early stopping on the validation year. target: 'label' or 'ret'."""
    tr, va = ev[ev["split"] == "train"], ev[ev["split"] == "val"]
    base = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=400, feature_fraction=0.6, bagging_fraction=0.7,
                bagging_freq=1, lambda_l2=20.0, max_bin=255, num_threads=2, verbose=-1, seed=seed)
    if target == "label":
        base.update(objective="binary", metric="auc")
        y_tr, y_va = tr["label"], va["label"]
    else:
        base.update(objective="huber", alpha=30.0, metric="l2")
        y_tr, y_va = (1e4 * tr["gross_ret"]).clip(-150, 150), (1e4 * va["gross_ret"]).clip(-150, 150)
    base.update(params or {})
    t0 = time.time()
    dtr = lgb.Dataset(tr[features], y_tr, free_raw_data=False)
    dva = lgb.Dataset(va[features], y_va, reference=dtr)
    model = lgb.train(base, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
    score = model.predict(ev[features], num_iteration=model.best_iteration)
    if verbose:
        msg = "%s: %d trees, %.0f s" % (target, model.best_iteration, time.time() - t0)
        if target == "label":
            msg += "  AUC " + "  ".join("%s %.4f" % (s, roc_auc_score(ev.loc[ev.split == s, "label"], score[ev.split == s]))
                                         for s in ("train", "val", "test"))
        print(msg, flush=True)
    return model, score


def slices(ev, score, split="test", qs=(1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01), ref="val"):
    """Performance of the top-q share of candidates; the cut-offs come from the reference split."""
    r = ev[ev["split"] == ref]
    d = ev[ev["split"] == split]
    rows = []
    for q in qs:
        thr = np.quantile(score[r.index], 1 - q) if q < 1 else -np.inf
        sel = d[score[d.index] >= thr]
        g = sel["gross_ret"]
        rows.append(dict(top=q, n=len(sel), per_day=len(sel) / max(1, (d.ts.max() - d.ts.min()) / 86.4e6),
                         gross_bps=1e4 * g.mean(), win10=(g > LABEL_RET).mean(), win0=(g > 0).mean(),
                         avg_win=1e4 * g[g > 0].mean() if (g > 0).any() else np.nan,
                         avg_loss=1e4 * g[g <= 0].mean() if (g <= 0).any() else np.nan,
                         bars=sel["bars_held"].mean(), natr=sel["f_natr_bps"].median()))
    return pd.DataFrame(rows)
