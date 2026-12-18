#!/usr/bin/env python3
"""Live collector: OKX candle WebSocket -> Google Cloud Pub/Sub.

Subscribes to the 1-minute candle channel of one or more instruments. OKX
pushes the candle that is still forming about once a second and marks the last
push of every minute with confirm = 1. Every push is published unchanged (plus
the local receive time) so that downstream consumers can act on a move while
the minute is still open.

    python3 okx_stream.py --project MY_PROJECT --topic okx-candles --inst BTC-USDT-SWAP

With --stdout the messages are printed instead of published (no GCP needed).
"""
import argparse
import asyncio
import json
import logging
import signal
import time

import websockets

WS_URL = "wss://ws.okx.com:8443/ws/v5/business"
log = logging.getLogger("okx_stream")


def to_message(inst, row, recv_ms):
    """Map one OKX candle array to the message published downstream."""
    return {
        "inst": inst,
        "ts": int(row[0]),
        "open": float(row[1]),
        "high": float(row[2]),
        "low": float(row[3]),
        "close": float(row[4]),
        "vol": float(row[5]),
        "vol_ccy": float(row[6]),
        "vol_quote": float(row[7]),
        "confirm": int(row[8]),
        "recv_ms": recv_ms,
    }


class Sink:
    def __init__(self, project, topic, stdout):
        self.stdout = stdout
        self.count = 0
        if not stdout:
            from google.cloud import pubsub_v1
            self.publisher = pubsub_v1.PublisherClient(
                batch_settings=pubsub_v1.types.BatchSettings(max_latency=0.05, max_messages=50))
            self.path = self.publisher.topic_path(project, topic)

    def send(self, msg):
        self.count += 1
        data = json.dumps(msg, separators=(",", ":")).encode()
        if self.stdout:
            print(data.decode(), flush=True)
        else:
            self.publisher.publish(self.path, data, inst=msg["inst"], confirm=str(msg["confirm"]))


async def heartbeat(ws):
    while True:
        await asyncio.sleep(20)
        await ws.send("ping")


async def run(insts, sink, stop):
    backoff = 1
    while not stop.is_set():
        try:
            async with websockets.connect(WS_URL, ping_interval=None, close_timeout=5) as ws:
                await ws.send(json.dumps({"op": "subscribe", "args": [
                    {"channel": "candle1m", "instId": inst} for inst in insts]}))
                beat = asyncio.create_task(heartbeat(ws))
                log.info("connected, subscribed to %s", ",".join(insts))
                backoff = 1
                last_report = time.time()
                try:
                    while not stop.is_set():
                        raw = await asyncio.wait_for(ws.recv(), timeout=45)
                        recv_ms = int(time.time() * 1000)
                        if raw == "pong":
                            continue
                        msg = json.loads(raw)
                        if "data" not in msg:
                            if msg.get("event") == "error":
                                log.error("exchange error: %s", raw)
                            continue
                        inst = msg["arg"]["instId"]
                        for row in msg["data"]:
                            sink.send(to_message(inst, row, recv_ms))
                        if time.time() - last_report > 300:
                            log.info("published %d messages so far", sink.count)
                            last_report = time.time()
                finally:
                    beat.cancel()
        except Exception as exc:           # dropped connection, timeout, DNS failure
            log.warning("stream interrupted (%r), reconnecting in %ds", exc, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project")
    ap.add_argument("--topic", default="okx-candles")
    ap.add_argument("--inst", default="BTC-USDT-SWAP", help="comma-separated instrument ids")
    ap.add_argument("--stdout", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sink = Sink(args.project, args.topic, args.stdout)
    loop = asyncio.new_event_loop()
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    loop.run_until_complete(run(args.inst.split(","), sink, stop))


if __name__ == "__main__":
    main()
