# Real-Time Detection of Bitcoin Price Acceleration

Final project for EECS E6893 Big Data Analytics (Columbia University, Fall 2026).
Yuqi Zhang (yz5072), project 202612-28.

A discretionary trading rule on 1-minute Bitcoin candles is turned into code, tested on
seven years of history with Spark, handed to machine-learning models that try to separate
real breakouts from fake ones, and run live on Google Cloud with sub-second detection.

**The rule.** After price has stayed on one side of its 20-minute moving average, enter
when it breaks through with a fast move (entry A), or when, after a clear break, it pulls
back, holds the average and thrusts again (entry B). Leave when the close crosses back
through the average.

**The question.** Which of these breakouts follow through, and is the answer good
enough to pay trading fees?

## System

```
                      history (REST)                              live (WebSocket)
OKX ── okx_history.py ──► Cloud Storage ──► Spark on Dataproc      OKX ── okx_stream.py (VM) ──► Pub/Sub
                                              │  build_events.py                                   │
                                              ▼                                    ┌───────────────┴──────────┐
                                        events + features                          ▼                          ▼
                                              │                          BigQuery subscription     Spark Structured Streaming
                         ┌────────────────────┼────────────────┐         (every candle update)     stream_score.py (Dataproc)
                         ▼                    ▼                ▼                    │                detect → score → explain
                  train_mllib.py        train_seq.py     candle_gpt.py              │                          │
                  LR / RF / GBT         Transformer      next-candle GPT            ▼                          ▼
                  (Spark MLlib)         (PyTorch, GPU)   (PyTorch, GPU)         BigQuery  ◄──── signals, outcomes, Gemini notes
                         │                                                          │
                         └──────────── model + threshold ──► streaming job          ▼
                                                                          Cloud Run dashboard (+ ask-a-question)
```

One function, `btcx.features.build_events`, turns candles into events, outcomes and
features. The Spark batch job applies it to month-sized chunks of history, and the
streaming job applies it to the live window, so training and serving cannot drift apart.
The unit tests check that a month processed alone, the whole history processed at once
and the live engine fed one update at a time produce the same events.

## What the studies found

| Study | Data | Result after the 10 bps taker fee |
|---|---|---|
| The one-minute rule and models on it | 3.65 M candles, 2020-2026 | Models reach AUC 0.60-0.64 by predicting the size of the next move; every policy loses about the fee |
| One-second resolution | 3.09 B fills, 889,475 fast moves in 5 years | Following a fast move is right 50.2% of the time, about 69% is needed; 0 of 108 model policies are positive |
| One playbook on bars of 1 minute to 4 hours | the same candles, plus 13.8 B fills of 11 instruments | Nothing below 15 minutes; a model's most confident 4-hour signals earn +64 bps per trade on all 11 instruments (t = 2.1); on 40 instruments it never saw the ranking holds but the top 5% earn +13 bps and only the top 1% keeps its level (+88 bps, t = 2.0) |
| Reversal after an extreme move | 7 years of BTC, 5 years of 11 instruments | Fading a 5-sd move of 2-8 hours earns +20.9 bps with the 30-day trend (t = 5.7) and -6.5 against it; it lost in 2025 |

`results/summary.json` holds every number; `python -m analysis.figures` draws the figures; the report and the slides are in
`report/` and `slides/`.

## Live monitor of the research lines

The two effects that survive the fee are followed in real time as paper trades (nothing is sent to the exchange).
`collector/okx_signals.py` runs on a small VM (`infra/signals.sh`), reads finished candles of eleven instruments from the
exchange's public REST interface and writes one state object to the bucket; the dashboard shows it at `/research`.

| Line | Checked | Rule |
|---|---|---|
| fade | every minute | the move of the last 2, 4 or 8 hours is at least 5 sd of such moves in the last 30 days; trade against it, only with the 30-day trend; hold half the length of the move |
| trend | every 4-hour close | the bar is in the model's top 5%; stop 2 units away, leave on a close 3 units below the best close |
| target | every 4-hour close | the same model's second score; target and stop 3 units away |

The logic is in `btcx/signals.py`, with no input or output, so it can be replayed: `tests/test_signals.py` feeds history
through it minute by minute and bar by bar and requires the trades of the back-tests (`analysis/reversal_risk.py`,
`analysis/playbook.py`). The features come from `btcx/setups.py`, the same function that builds the training matrices.
The model is fitted by `analysis/playbook_model.py --final` without taker-flow features (exchange candles do not carry
them); when the monitor starts it recomputes the latest research rows from exchange candles and reports the largest
difference in features and scores on the page.

## Repository layout

| Path | What it is |
|---|---|
| `btcx/` | Core library: indicators, event rules, features, backtest, live engine |
| `collector/okx_history.py` | Downloads 1-minute candles through the public REST API |
| `collector/okx_stream.py` | Publishes live candle updates to Pub/Sub |
| `spark/build_events.py` | Spark batch job: candles → events with features and outcomes |
| `spark/train_mllib.py` | Spark MLlib: logistic regression, random forest, gradient-boosted trees |
| `spark/stream_score.py` | Spark Structured Streaming: Pub/Sub → signals in BigQuery, with LLM notes |
| `models/train_seq.py` | PyTorch Transformer on the last 120 bars (with and without features) |
| `models/candle_gpt.py` | A small GPT that predicts the next candle token |
| `analysis/` | Evaluation tables and figures used in the report |
| `analysis/seconds_*.py` | Second-level study: features with order flow, cue counts, walk-forward models, exits |
| `analysis/playbook*.py` | The multi-scale playbook: scale-free setups, score card, walk-forward models; `playbook_new.py` and `playbook_wide.py` test the 4-hour signals on instruments (and years) the models never saw |
| `analysis/reversal*.py` | Reversal after extreme moves: profile, grid, risk, other instruments, order-flow filter |
| `analysis/portfolio.py` | The two lines that survive, sized at the level of an account |
| `btcx/setups.py`, `btcx/signals.py`, `collector/okx_signals.py` | Scale-free features, the live rules, and the monitor that paper-trades them |
| `collector/okx_ticks.py`, `spark/minute_bars_job.py` | The exchange's tick archive reduced to second and minute series |
| `spark/seconds_job.py`, `spark/playbook_job.py` | Launchers that run the studies on one large Dataproc node |
| `dashboard/` | Cloud Run web app (Flask + BigQuery + Gemini) |
| `infra/` | Scripts that create the cloud resources and submit the jobs |
| `tests/` | Unit tests and a local end-to-end test of the streaming job |

## Reproduce

Requirements: Python 3.12, Java 17 or 21, `pip install -r requirements.txt`.

```bash
# 1. data: about 3.6 million candles, roughly 70 minutes because of the exchange rate limit
python collector/okx_history.py --inst BTC-USDT-SWAP --start 2020-01 --out data/raw

# 2. events, features and outcomes (local Spark)
PYTHONPATH=. spark-submit spark/build_events.py --input 'data/raw/*.csv.gz' --output data/events

# 3. models
PYTHONPATH=. spark-submit spark/train_mllib.py --events data/events --mode stop --out results/mllib/stop
PYTHONPATH=. python models/train_seq.py --raw 'data/raw/*.csv.gz' --mode stop --out results/seq/stop
PYTHONPATH=. python models/candle_gpt.py --raw 'data/raw/*.csv.gz' --out results/candle_gpt

# 4. tables and figures
PYTHONPATH=. python analysis/evaluate.py --results results
PYTHONPATH=. python -m analysis.figures --results results

# tests
PYTHONPATH=. python -m pytest tests
```

On Google Cloud the same steps are `infra/setup_gcp.sh`, `infra/load_history.sh`,
`infra/dataproc.sh create-batch | build | train-stop | train-close | create-gpu | seq-stop |
seq-close | candle-gpt | create-stream | stream` and `infra/dashboard.sh`. Edit `infra/env.sh`
first (project id, region, bucket).

## Notes

* All market data comes from OKX public endpoints; no account or API key is needed.
* Returns are quoted on notional, without leverage. Fees assumed: 0.05% per side for
  taker orders and 0.02% for maker orders (OKX regular tier for perpetual swaps).
* This is a course project. Nothing here is investment advice.
