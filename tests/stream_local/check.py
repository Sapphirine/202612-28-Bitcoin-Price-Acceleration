"""Compare the signals written by the local streaming run with the batch events for the same bars."""
import glob
import json
import sys

import pandas as pd

from btcx.config import MINUTE_MS, PRESETS
from btcx.features import build_events
from btcx.live import signal_id

raw_glob, work = sys.argv[1], sys.argv[2]
raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(raw_glob))[-2:]], ignore_index=True).sort_values("ts")
msgs = [json.loads(line) for line in open("%s/messages.jsonl" % work)]
first, last = msgs[0]["ts"], msgs[-1]["ts"]
load = lambda name: [json.loads(line) for line in open("%s/bq_%s.jsonl" % (work, name))]
signals, outcomes, notes = load("signals"), load("outcomes"), load("explanations")
got = {s["signal_id"] for s in signals}
ok = len(got) == len(signals)
for mode in ("stop", "trend"):
    ev, _ = build_events(raw, PRESETS[mode])
    lo = first - MINUTE_MS if mode == "stop" else first
    hi = last - MINUTE_MS if mode == "stop" else last
    want = {signal_id("BTC-USDT-SWAP", mode, r.ts, r.etype, r.dir) for r in ev[(ev.ts >= lo) & (ev.ts <= hi)].itertuples()}
    live = {s for s in got if "|%s|" % mode in s}
    print("%-5s batch events: %3d   live signals: %3d   identical: %s" % (mode, len(want), len(live), want == live))
    ok &= want == live
scored = [s for s in signals if s["prob"] is not None]
lat = sorted(s["detect_ms"] - s["exchange_ms"] for s in signals)
print("signals: %d (scored %d, in the model's top tenth %d)   outcomes: %d   explanations: %d   acked batches: %d" % (
    len(signals), len(scored), sum(1 for s in signals if s["take"]), len(outcomes), len(notes),
    sum(1 for _ in open("%s/acks.log" % work))))
taken = sum(1 for s in signals if s["take"])
print("RESULT:", "PASS" if ok and len(scored) == len(signals) and len(notes) == taken else "FAIL")
