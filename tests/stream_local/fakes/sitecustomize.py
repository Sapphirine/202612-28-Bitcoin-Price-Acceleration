"""Test doubles for a local run of spark/stream_score.py (no network, no GCP).

Activated by putting this directory on PYTHONPATH. Replaces the OKX REST warm-up,
the Pub/Sub subscriber, the BigQuery client and the Gemini client with file-backed fakes.
"""
import json
import os
import types

WORK = os.environ.get("BTCX_FAKE_DIR")

if WORK:
    import pandas as pd

    def _install():
        import btcx.okx as okx
        import btcx.live  # noqa: F401
        okx.fetch_recent = lambda inst, bars=3400, pause=0.0: pd.read_parquet(os.path.join(WORK, "history.parquet"))

        import google.cloud.pubsub_v1 as pubsub_v1

        class _Msg:
            def __init__(self, data, n):
                self.data = data
                self.message_id = str(n)
                self.publish_time = types.SimpleNamespace(timestamp=lambda: json.loads(data)["recv_ms"] / 1000)

        class FakeSubscriber:
            def __init__(self, *a, **k):
                self.lines = open(os.path.join(WORK, "messages.jsonl")).read().splitlines()
                self.pos = 0
                self.per_pull = int(os.environ.get("BTCX_FAKE_PER_PULL", "9"))

            def pull(self, subscription=None, max_messages=100, timeout=None, **k):
                chunk = self.lines[self.pos:self.pos + min(self.per_pull, max_messages)]
                msgs = [types.SimpleNamespace(message=_Msg(line.encode(), self.pos + i), ack_id="a%d" % (self.pos + i))
                        for i, line in enumerate(chunk)]
                self.pos += len(chunk)
                return types.SimpleNamespace(received_messages=msgs)

            def acknowledge(self, subscription=None, ack_ids=None, **k):
                with open(os.path.join(WORK, "acks.log"), "a") as fh:
                    fh.write("%d\n" % len(ack_ids))

        pubsub_v1.SubscriberClient = FakeSubscriber

        import google.cloud.bigquery as bigquery

        class FakeBigQuery:
            def __init__(self, *a, **k):
                pass

            def insert_rows_json(self, table, rows, **k):
                with open(os.path.join(WORK, "bq_%s.jsonl" % table.split(".")[-1]), "a") as fh:
                    for row in rows:
                        fh.write(json.dumps(row) + "\n")
                return []

        bigquery.Client = FakeBigQuery

        from google import genai

        class FakeGenAI:
            def __init__(self, *a, **k):
                self.models = self

            def generate_content(self, model=None, contents=None, **k):
                return types.SimpleNamespace(text="[fake llm] " + contents.splitlines()[-1][:80])

        genai.Client = FakeGenAI

    try:
        _install()
    except Exception as exc:      # keep unrelated Python processes working
        import sys
        print("sitecustomize fakes not installed: %r" % exc, file=sys.stderr)
