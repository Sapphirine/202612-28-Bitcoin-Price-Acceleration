"""Sequence model for breakout follow-through (PyTorch, GPU if available).

For every event the model sees the last 120 one-minute bars, written as
direction-adjusted, ATR-scaled channels, in the same way a language model sees
the preceding tokens. A small Transformer encoder reads the bars; an optional
second branch reads the hand-made event features. Three variants are trained
to separate what the raw sequence adds from what the features already carry:

    seq       Transformer on the bar sequence only
    tab       MLP on the event features only
    seq+tab   both branches, concatenated

Split by time exactly as in spark/train_mllib.py (train before 2025,
validation 2025, test 2026 by default). Outputs: predictions.parquet, metrics.json and the model weights.

    python models/train_seq.py --raw 'data/raw/*.csv.gz' --mode stop --out out/seq_stop
"""
import argparse
import glob
import json
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from btcx.config import DEFAULT, PRESETS
from btcx.features import FEATURES, SEQ_CHANNELS, build_events
from btcx.gcs import localize, output_dir, publish


class SeqNet(nn.Module):
    def __init__(self, n_ch, n_tab, seq_len, variant="seq+tab", d=64, heads=4, layers=3, dropout=0.15):
        super().__init__()
        self.variant = variant
        width = 0
        if "seq" in variant:
            self.inp = nn.Linear(n_ch, d)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.pos = nn.Parameter(torch.zeros(1, seq_len + 1, d))
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers)
            self.norm = nn.LayerNorm(d)
            width += d
        if "tab" in variant:
            self.tab = nn.Sequential(nn.Linear(n_tab, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(2 * d, d), nn.GELU())
            width += d
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, seq, tab):
        parts = []
        if "seq" in self.variant:
            x = self.inp(seq)
            x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1) + self.pos
            parts.append(self.norm(self.enc(x)[:, 0]))
        if "tab" in self.variant:
            parts.append(self.tab(tab))
        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


def load_events(pattern, mode, label_ret):
    files = sorted(glob.glob(pattern))
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    ev, _, seq = build_events(raw, PRESETS[mode], with_sequences=True)
    keep = (ev["closed"] == 1).to_numpy()
    ev, seq = ev[keep].reset_index(drop=True), seq[keep]
    ev["year"] = pd.to_datetime(ev["ts"], unit="ms").dt.year
    ev["label"] = (ev["gross_ret"] > label_ret).astype("float32")
    return ev, seq


def predict(model, seq, tab, device, batch=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(tab), batch):
            s = torch.from_numpy(seq[i:i + batch]).to(device)
            t = torch.from_numpy(tab[i:i + batch]).to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out.append(torch.sigmoid(model(s, t)).float().cpu().numpy())
    return np.concatenate(out)


def train_variant(variant, seq, tab, y, idx, device, args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = SeqNet(seq.shape[2], tab.shape[1], seq.shape[1], variant, d=args.d, layers=args.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * (len(idx["train"]) // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()
    best = {"auc": -1.0, "epoch": -1, "state": None}
    history = []
    tr = idx["train"]
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        perm = np.random.permutation(tr)
        total = 0.0
        for b in range(0, len(perm), args.batch):
            j = np.sort(perm[b:b + args.batch])
            s = torch.from_numpy(seq[j]).to(device)
            t = torch.from_numpy(tab[j]).to(device)
            target = torch.from_numpy(y[j]).to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(s, t), target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.detach()) * len(j)
        p_val = predict(model, seq[idx["val"]], tab[idx["val"]], device)
        auc = float(roc_auc_score(y[idx["val"]], p_val))
        history.append({"epoch": epoch + 1, "train_loss": round(total / len(tr), 5), "val_auc": round(auc, 4),
                        "seconds": round(time.time() - t0, 1)})
        print(variant, history[-1], flush=True)
        if auc > best["auc"]:
            best = {"auc": auc, "epoch": epoch + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        elif epoch + 1 - best["epoch"] >= args.patience:
            break
    model.load_state_dict(best["state"])
    return model, history, best["epoch"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="stop")
    ap.add_argument("--label-bps", type=float, default=1e4 * 2 * DEFAULT.fee_taker)
    ap.add_argument("--val-start", default="2025-01-01", help="first day (UTC) of the validation period")
    ap.add_argument("--test-start", default="2026-01-01", help="first day (UTC) of the test period")
    ap.add_argument("--variants", default="seq,tab,seq+tab")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir, destination = output_dir(args.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    t0 = time.time()
    ev, seq = load_events(localize(args.raw), args.mode, args.label_bps / 1e4)
    print("events: %d  sequences: %s  built in %.0fs" % (len(ev), seq.shape, time.time() - t0), flush=True)

    ts = ev["ts"].to_numpy()
    val_ms, test_ms = (int(pd.Timestamp(d, tz="UTC").timestamp() * 1000) for d in (args.val_start, args.test_start))
    idx = {"train": np.where(ts < val_ms)[0], "val": np.where((ts >= val_ms) & (ts < test_ms))[0],
           "test": np.where(ts >= test_ms)[0]}
    tab = ev[FEATURES].to_numpy("float32")
    tab = np.nan_to_num(tab, nan=0.0, posinf=0.0, neginf=0.0)
    mean, std = tab[idx["train"]].mean(0), tab[idx["train"]].std(0) + 1e-6
    tab = np.clip((tab - mean) / std, -8.0, 8.0).astype("float32")
    y = ev["label"].to_numpy("float32")

    out = ev[["ts", "dir", "etype", "wave", "year", "gross_ret", "label"]].copy()
    metrics = {"mode": args.mode, "device": str(device),
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "label_bps": args.label_bps,
               "n": {k: int(len(v)) for k, v in idx.items()},
               "pos_rate": {k: round(float(y[v].mean()), 4) for k, v in idx.items()}, "variants": {}}
    for variant in args.variants.split(","):
        t0 = time.time()
        model, history, best_epoch = train_variant(variant, seq, tab, y, idx, device, args)
        p = predict(model, seq, tab, device)
        name = "p_" + variant.replace("+", "_")
        out[name] = p
        auc = {k: round(float(roc_auc_score(y[v], p[v])), 4) for k, v in idx.items() if len(v)}
        metrics["variants"][variant] = {"auc": auc, "best_epoch": best_epoch, "history": history,
                                        "params": int(sum(q.numel() for q in model.parameters())),
                                        "train_seconds": round(time.time() - t0, 1)}
        print(variant, "AUC", auc, flush=True)
        torch.save({"state": model.state_dict(), "variant": variant, "features": FEATURES,
                    "channels": SEQ_CHANNELS, "tab_mean": mean, "tab_std": std, "args": vars(args)},
                   os.path.join(out_dir, "model_%s.pt" % variant.replace("+", "_")))
    out.to_parquet(os.path.join(out_dir, "predictions.parquet"), index=False)
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    publish(out_dir, destination)
    print(json.dumps({k: v["auc"] for k, v in metrics["variants"].items()}))


if __name__ == "__main__":
    main()
