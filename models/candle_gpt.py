"""CandleGPT: a small GPT trained to predict the next 1-minute candle, token by token.

The question behind it: a language model predicts the next word from the
words before it; can the same machinery predict the next candle?

Every candle becomes one of 63 tokens:

    return class (7)   close-to-close return divided by the trailing 4-hour volatility,
                       cut at -2, -1, -0.25, +0.25, +1, +2 standard deviations
    range class (3)    high-low range relative to the ATR, terciles of the training years
    volume class (3)   traded value relative to its 20-minute mean, terciles of the training years

A decoder-only Transformer is trained on the training years with the usual
next-token cross-entropy and compared on the test year with two reference
predictors: the token frequencies (no context) and a first-order Markov chain
(previous candle only). Besides the full token we report the two things a
trader cares about separately: the size of the next move and its direction.

    python models/candle_gpt.py --raw 'data/raw/*.csv.gz' --out out/candle_gpt
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from btcx.gcs import localize, output_dir, publish
from btcx.indicators import add_indicators, regularize

RET_EDGES = np.array([-2.0, -1.0, -0.25, 0.25, 1.0, 2.0])
N_RET, N_RNG, N_VOL = 7, 3, 3
VOCAB = N_RET * N_RNG * N_VOL


def tokenize(raw, val_ms):
    df = add_indicators(regularize(raw))
    sigma = df["r1"].rolling(240).std(ddof=0).shift(1)
    z = (df["r1"] / sigma).to_numpy()
    rng = ((df["high"] - df["low"]) / df["atr"].shift(1)).to_numpy()
    vol = (df["vol_quote"] / df["vq20"].shift(1)).to_numpy()
    first = 300                                     # every rolling window is complete from here on
    z, rng, vol = (np.nan_to_num(a[first:], nan=0.0, posinf=0.0, neginf=0.0) for a in (z, rng, vol))
    ts = df["ts"].to_numpy()[first:]
    train = ts < val_ms
    rng_edges = np.quantile(rng[train], [1 / 3, 2 / 3])
    vol_edges = np.quantile(vol[train], [1 / 3, 2 / 3])
    ret_cls = np.digitize(z, RET_EDGES)
    tok = ret_cls * (N_RNG * N_VOL) + np.digitize(rng, rng_edges) * N_VOL + np.digitize(vol, vol_edges)
    meta = {"rng_edges": rng_edges.tolist(), "vol_edges": vol_edges.tolist(), "ret_edges": RET_EDGES.tolist()}
    return tok.astype("int64"), ts, meta


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x, mask):
        h = self.n1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class CandleGPT(nn.Module):
    def __init__(self, vocab=VOCAB, ctx=256, d=128, layers=4, heads=4, dropout=0.1):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("mask", torch.triu(torch.ones(ctx, ctx, dtype=torch.bool), diagonal=1))

    def hidden(self, idx):
        n = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(n, device=idx.device))
        for block in self.blocks:
            x = block(x, self.mask[:n, :n])
        return self.norm(x)

    def forward(self, idx):
        return self.head(self.hidden(idx))


def batches(tokens, ctx, batch, steps, rng):
    hi = len(tokens) - ctx - 1
    for _ in range(steps):
        starts = rng.integers(0, hi, size=batch)
        x = np.stack([tokens[s:s + ctx] for s in starts])
        y = np.stack([tokens[s + 1:s + ctx + 1] for s in starts])
        yield torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def log_probs(model, tokens, device, ctx, batch=256, warm=64):
    """Log-probability of every token given up to ctx-1 predecessors. Returns (positions, log-prob matrix)."""
    model.eval()
    warm = min(warm, ctx // 2)
    stride = ctx - warm
    starts = np.arange(0, len(tokens) - ctx, stride)
    pos, out = [], []
    for b in range(0, len(starts), batch):
        chunk = starts[b:b + batch]
        x = torch.from_numpy(np.stack([tokens[s:s + ctx] for s in chunk])).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            lp = F.log_softmax(model(x).float(), dim=-1)[:, warm - 1:-1].cpu().numpy()
        out.append(lp.reshape(-1, lp.shape[-1]))
        pos.append((chunk[:, None] + np.arange(warm, ctx)[None, :]).reshape(-1))
    return np.concatenate(pos), np.concatenate(out)


def describe(logp, target, name):
    """Cross-entropy of the full token, of the size of the move and of its direction."""
    ret_of = np.arange(VOCAB) // (N_RNG * N_VOL)
    p = np.exp(logp)
    p_ret = np.stack([p[:, ret_of == k].sum(1) for k in range(N_RET)], axis=1)
    t_ret = ret_of[target]
    size_of = np.abs(np.arange(N_RET) - 3)                     # 0 flat .. 3 strong, direction removed
    p_size = np.stack([p_ret[:, size_of == k].sum(1) for k in range(4)], axis=1)
    t_size = size_of[t_ret]
    n = len(target)
    moved = t_ret != 3
    p_up, p_dn = p_ret[:, 4:].sum(1), p_ret[:, :3].sum(1)
    p_up_given_move = p_up / np.maximum(p_up + p_dn, 1e-12)
    up = t_ret[moved] > 3
    q = np.clip(p_up_given_move[moved], 1e-6, 1 - 1e-6)
    dir_ce = float(-(np.where(up, np.log(q), np.log(1 - q))).mean())
    acc = float(((q > 0.5) == up).mean())
    confident = np.abs(q - 0.5) >= np.quantile(np.abs(q - 0.5), 0.9)
    return {
        "name": name, "tokens": int(n),
        "token_ce": round(float(-logp[np.arange(n), target].mean()), 4),
        "token_perplexity": round(float(math.exp(-logp[np.arange(n), target].mean())), 2),
        "token_top1_acc": round(float((logp.argmax(1) == target).mean()), 4),
        "size_ce": round(float(-np.log(np.maximum(p_size[np.arange(n), t_size], 1e-12)).mean()), 4),
        "size_top1_acc": round(float((p_size.argmax(1) == t_size).mean()), 4),
        "direction_ce": round(dir_ce, 4),
        "direction_acc": round(acc, 4),
        "direction_acc_se": round(float(math.sqrt(acc * (1 - acc) / moved.sum())), 4),
        "direction_acc_top_decile_confidence": round(float(((q > 0.5) == up)[confident].mean()), 4),
        "bars_with_a_move": int(moved.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-start", default="2025-01-01", help="first day (UTC) of the validation period")
    ap.add_argument("--test-start", default="2026-01-01", help="first day (UTC) of the test period")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir, destination = output_dir(args.out)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(localize(args.raw)))], ignore_index=True)
    val_ms, test_ms = (int(pd.Timestamp(d, tz="UTC").timestamp() * 1000) for d in (args.val_start, args.test_start))
    tokens, ts, meta = tokenize(raw, val_ms)
    split = {"train": tokens[ts < val_ms], "val": tokens[(ts >= val_ms) & (ts < test_ms)],
             "test": tokens[ts >= test_ms]}
    print("device %s  tokens: %s" % (device, {k: len(v) for k, v in split.items()}), flush=True)

    # reference predictors fitted on the training years
    counts = np.bincount(split["train"], minlength=VOCAB) + 1.0
    unigram = np.log(counts / counts.sum())
    pair = np.ones((VOCAB, VOCAB))
    np.add.at(pair, (split["train"][:-1], split["train"][1:]), 1.0)
    markov = np.log(pair / pair.sum(1, keepdims=True))

    model = CandleGPT(ctx=args.ctx, d=args.d, layers=args.layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    history, best, t0, running = [], {"ce": 1e9, "state": None, "step": 0}, time.time(), 0.0
    model.train()
    for step, (x, y) in enumerate(batches(split["train"], args.ctx, args.batch, args.steps, rng), 1):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            loss = F.cross_entropy(model(x).float().reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        running += float(loss.detach())
        if step % args.eval_every == 0 or step == args.steps:
            pos, lp = log_probs(model, split["val"], device, args.ctx)
            val_ce = float(-lp[np.arange(len(pos)), split["val"][pos]].mean())
            history.append({"step": step, "train_ce": round(running / args.eval_every, 4), "val_ce": round(val_ce, 4),
                            "seconds": round(time.time() - t0, 1)})
            print(history[-1], flush=True)
            running = 0.0
            if val_ce < best["ce"]:
                best = {"ce": val_ce, "step": step,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            model.train()
    model.load_state_dict(best["state"])

    report = {"vocab": VOCAB, "context": args.ctx, "parameters": int(n_params), "best_step": best["step"],
              "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "train_seconds": round(time.time() - t0, 1), "tokenizer": meta,
              "tokens": {k: int(len(v)) for k, v in split.items()}, "history": history, "results": {}}
    for name in ("val", "test"):
        tok = split[name]
        pos, lp = log_probs(model, tok, device, args.ctx)
        target = tok[pos]
        prev = tok[pos - 1]
        report["results"][name] = [
            describe(np.tile(unigram, (len(pos), 1)), target, "token frequencies (no context)"),
            describe(markov[prev], target, "Markov chain (previous candle)"),
            describe(lp, target, "CandleGPT (%d candles of context)" % (args.ctx - 1)),
        ]
        for row in report["results"][name]:
            print(name, row, flush=True)
    torch.save({"state": model.state_dict(), "args": vars(args), "tokenizer": meta}, os.path.join(out_dir, "candle_gpt.pt"))
    with open(os.path.join(out_dir, "candle_gpt.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    publish(out_dir, destination)


if __name__ == "__main__":
    main()
