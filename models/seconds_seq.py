"""A sequence model that looks at the line itself: the last 300 seconds and the last 300 minutes, raw.

The tree models see about 140 hand-made summaries of the tape. This network gets the tape: per second the
return (in units of the current volatility), the volume against the last hour and the share of taker volume
that bought; and the same three series per minute for five hours. Two small convolutional towers read the two
scales, a few scalars (volatility level, time of day, seconds since the move started) are added, and two
outputs are trained together:

d6   does price run 6 units of volatility in favour before 6 against
w    does the "follow and leave when it weakens" trade make more than the fee

Buying and selling share one network: a sale is the mirrored tape. Training uses the first years, the next
half year stops the training and sets the thresholds, and the final year is only scored.

    python models/seconds_seq.py --ticks 'ticks/*.npz' --dir sec --out seconds_seq.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from analysis.seconds_features import load_ticks, volatility
from analysis.seconds_model import FEE_BPS, Outcomes, summary, take_trades

L = 300
AGES = (0, 1, 2, 3, 5, 10, 20, 30)


class Tower(nn.Module):
    def __init__(self, c_in=3, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, width, 5, stride=2, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, width, 3, stride=2, padding=1), nn.BatchNorm1d(width), nn.ReLU())

    def forward(self, x):
        h = self.net(x)
        return torch.cat([h.mean(dim=2), h.amax(dim=2), h[:, :, -1]], dim=1)      # the whole window, its peak, and now


class Net(nn.Module):
    def __init__(self, n_scalar):
        super().__init__()
        self.sec = Tower()
        self.minute = Tower()
        self.head = nn.Sequential(nn.Linear(2 * 3 * 64 + n_scalar, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2))

    def forward(self, a, b, s):
        return self.head(torch.cat([self.sec(a), self.minute(b), s], dim=1))


class Tape:
    """Per-second series and what is needed to cut windows out of them."""

    def __init__(self, pattern, last_days):
        ts0, n, a, flow, _, n_files, _, _ = load_ticks(pattern, False, last_days)
        p = 1e4 * np.log(a["close"])
        unit = volatility(p)[0]
        s = unit / math.sqrt(60.0)
        r = np.zeros(n, dtype=np.float32)
        r[1:] = np.clip((p[1:] - p[:-1]) / s[1:], -20, 20)
        tot = (flow["buy_vol"] + flow["sell_vol"]).astype(np.float64)
        ct = np.cumsum(tot)
        hour = np.empty(n)
        hour[3_600:] = (ct[3_600:] - ct[:-3_600]) / 3_600
        hour[:3_600] = ct[:3_600] / np.arange(1, 3_601)
        self.r = r
        self.v = np.log1p(tot / (hour + 1e-6)).astype(np.float32)
        self.f = np.where(tot > 0, (flow["buy_vol"] - flow["sell_vol"]) / np.where(tot > 0, tot, 1.0), 0.0).astype(np.float32)
        self.p = p
        self.unit = unit
        self.ct = ct
        self.cb = np.cumsum(flow["buy_vol"].astype(np.float64))
        self.hour = hour
        self.ts0 = ts0
        self.n = n
        self.off = np.arange(-L + 1, 1)
        self.moff = 60 * np.arange(-L, 1)

    def cut(self, idx, flip):
        """Windows that end at the seconds idx; flip marks the rows to mirror."""
        w = idx[:, None] + self.off[None, :]
        a = np.stack([self.r[w], self.v[w], self.f[w]], axis=1)
        m = idx[:, None] + self.moff[None, :]
        pm = self.p[m]
        tot = np.diff(self.ct[m], axis=1)
        buy = np.diff(self.cb[m], axis=1)
        un = self.unit[idx][:, None]
        b = np.stack([np.clip(np.diff(pm, axis=1) / un, -20, 20),
                      np.log1p(tot / (60.0 * self.hour[idx][:, None] + 1e-6)),
                      np.where(tot > 0, (2 * buy - tot) / np.where(tot > 0, tot, 1.0), 0.0)], axis=1).astype(np.float32)
        sign = np.where(flip, -1.0, 1.0).astype(np.float32)[:, None]
        a[:, 0] *= sign
        a[:, 2] *= sign
        b[:, 0] *= sign
        b[:, 2] *= sign
        return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--last-days", type=int, default=0)
    ap.add_argument("--val-start", default="2025-07-01")
    ap.add_argument("--test-start", default="2026-01-01")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--per-epoch", type=int, default=3_000_000)
    ap.add_argument("--batch", type=int, default=2_048)
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    t_start = time.time()
    torch.manual_seed(5)
    rng = np.random.default_rng(5)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tape = Tape(args.ticks, args.last_days)
    meta = pd.read_parquet(os.path.join(args.dir, "meta.parquet"))
    out = Outcomes(os.path.join(args.dir, "outcomes.npz"))
    assert int(meta["ts"].iloc[0] - meta["idx"].iloc[0] * 1000) == tape.ts0, "tape and decision points start at different times"
    sec = meta["ts"].to_numpy() // 1000
    age = meta["thr_age"].to_numpy()
    use = np.flatnonzero((np.isin(age, AGES) | ((sec % 300 == 0) & meta["grid"].to_numpy())) & (meta["idx"].to_numpy() > 60 * L + 3_700))
    idx = meta["idx"].to_numpy()[use]
    ts = meta["ts"].to_numpy()[use]
    unit = meta["unit"].to_numpy()[use].astype(np.float64)
    day = ts // 86_400_000
    v0 = pd.Timestamp(args.val_start).value // 10 ** 6
    t0 = pd.Timestamp(args.test_start).value // 10 ** 6
    purge = (14_400 + 120) * 1000
    tr = np.flatnonzero(ts < v0 - purge)
    va = np.flatnonzero((ts >= v0) & (ts < t0 - purge))
    te = np.flatnonzero(ts >= t0)
    y = {"d6": (out["d6_long_1"][use] > 0, out["d6_short_1"][use] > 0),
         "w": (out["w_long_1"][use] > FEE_BPS, out["w_short_1"][use] > FEE_BPS)}
    scal = np.stack([np.log(unit), np.sin(2 * math.pi * (ts // 1000 % 86_400) / 86_400), np.cos(2 * math.pi * (ts // 1000 % 86_400) / 86_400),
                     np.minimum(age[use], 61) / 61.0], axis=1).astype(np.float32)
    print("rows: train %d, validation %d, test %d; device %s; %.0f s" % (len(tr), len(va), len(te), dev, time.time() - t_start), flush=True)

    net = Net(scal.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = args.epochs * (args.per_epoch // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss()

    def batch(rows, flip):
        a, b = tape.cut(idx[rows], flip)
        return (torch.from_numpy(a).to(dev), torch.from_numpy(b).to(dev), torch.from_numpy(scal[rows]).to(dev))

    def predict(rows):
        """Probabilities for the tape as it is (a purchase) and mirrored (a sale): columns d6, w."""
        net.eval()
        res = [[], []]
        with torch.no_grad():
            for k in range(0, len(rows), 8_192):
                part = rows[k:k + 8_192]
                for j, flip in enumerate((False, True)):
                    res[j].append(torch.sigmoid(net(*batch(part, np.full(len(part), flip)))).cpu().numpy())
        net.train()
        return np.concatenate(res[0]), np.concatenate(res[1])

    def scores(rows):
        buy, sell = predict(rows)
        d_long = 0.5 * (buy[:, 0] + 1.0 - sell[:, 0])                      # one probability for the symmetric question
        return {"d6": (d_long, 1.0 - d_long), "w": (buy[:, 1], sell[:, 1])}

    def auc(rows, sc):
        return {k: float(roc_auc_score(np.concatenate([y[k][0][rows], y[k][1][rows]]), np.concatenate(sc[k]))) for k in y}

    history, best, best_state = [], -1.0, None
    va_eval = va if len(va) <= 400_000 else np.sort(rng.choice(va, 400_000, replace=False))
    step = 0
    for epoch in range(args.epochs):
        rows_e = rng.choice(tr, min(args.per_epoch, len(tr)), replace=False)
        tot = 0.0
        for k in range(0, len(rows_e) - args.batch + 1, args.batch):
            rows = np.sort(rows_e[k:k + args.batch])
            flip = rng.random(len(rows)) < 0.5
            target = np.stack([np.where(flip, y["d6"][1][rows], y["d6"][0][rows]), np.where(flip, y["w"][1][rows], y["w"][0][rows])], axis=1)
            logits = net(*batch(rows, flip))
            loss = loss_fn(logits, torch.from_numpy(target.astype(np.float32)).to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step < steps - 1:
                sched.step()
            step += 1
            tot += float(loss)
        a_val = auc(va_eval, scores(va_eval))
        history.append(dict(epoch=epoch + 1, train_loss=round(tot / max(1, len(rows_e) // args.batch), 5),
                            val_auc={k: round(v, 4) for k, v in a_val.items()}, seconds=round(time.time() - t_start)))
        print(history[-1], flush=True)
        if a_val["d6"] + a_val["w"] > best:
            best = a_val["d6"] + a_val["w"]
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)

    sv, st = scores(va), scores(te)
    test_days = len(np.unique(day[te]))
    report = {"rows": {"train": int(len(tr)), "validation": int(len(va)), "test": int(len(te))},
              "window": {"seconds": L, "minutes": L}, "parameters": int(sum(p.numel() for p in net.parameters())),
              "device": str(dev), "history": history, "auc_validation": {k: round(v, 4) for k, v in auc(va, sv).items()},
              "auc_test": {k: round(v, 4) for k, v in auc(te, st).items()}, "test_days": int(test_days), "levels": {}}
    held = {k: (out[k + "_long_held"][use], out[k + "_short_held"][use]) for k in y}
    res = {k: (out[k + "_long_1"][use], out[k + "_short_1"][use]) for k in y}
    for k in y:
        report["levels"][k] = []
        for q in (0.9, 0.98, 0.99, 0.995, 0.998, 0.999):
            th = float(np.quantile(np.maximum(*sv[k]), q))
            rows, sides = take_trades(idx[te], st[k][0], st[k][1], th, held[k][0][te], held[k][1][te])
            if len(rows) == 0:
                continue
            r_ = te[rows]
            g = np.where(sides > 0, res[k][0][r_], res[k][1][r_])
            over_l, over_s = st[k][0] >= th, (st[k][1] >= th) & (st[k][1] > st[k][0])
            right = (res[k][0][te][over_l] > 0).sum() + (res[k][1][te][over_s] > 0).sum()
            report["levels"][k].append(summary(g, day[r_], test_days, dict(
                top_share=round(1 - q, 4), rows_over=int(over_l.sum() + over_s.sum()),
                rows_right=round(float(right) / max(1, int(over_l.sum() + over_s.sum())), 4),
                target_bps=round(float(6.0 * unit[r_].mean()), 1), long_share=round(float((sides > 0).mean()), 3))))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    if args.save:
        pd.DataFrame({"ts": ts[te], "thr_age": age[use][te], "d6_long": st["d6"][0], "d6_short": st["d6"][1],
                      "w_long": st["w"][0], "w_short": st["w"][1]}).to_parquet(args.save)
    print("test AUC:", report["auc_test"], flush=True)
    for k in y:
        for lv in report["levels"][k]:
            print("   %-2s top %5.2f%%: %5d trades (%.1f a day), right %.1f%%, %+6.2f before and %+6.2f bps after fees (t %+.1f), drawdown %.0f%% of margin" % (
                k, 100 * lv["top_share"], lv["trades"], lv["per_day"], 100 * lv["win_before_fee"], lv["gross_bps"], lv["net_bps"], lv["t_net"],
                lv["margin_drawdown_pct"]), flush=True)
    print("done in %.0f s" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    sys.exit(main())
