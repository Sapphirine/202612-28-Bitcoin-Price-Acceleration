"""Parameters of the breakout rule, the exit rule and the cost model.

The defaults encode the discretionary rule this project formalises:

* a 20-period moving average on 1-minute closes is the trend line;
* entry A: the close crosses the MA20 with a fast bar (body >= K_FAST x ATR);
* entry B: after a clear break of the MA20, price pulls back, holds the MA20
  and then prints a fast bar in the break direction;
* exit: the close crosses back through the MA20 (the new trend is broken).

Two ways of acting on a fast bar are supported (``entry``): wait for the bar
to close and buy the next open, or rest a stop order K x ATR away from the
open of every bar and get filled while the thrust is still happening.

The rule is one way of choosing when to act. ``all_crosses`` and ``ages`` turn
every decision point of the trend into a candidate instead (each cross of the
MA20, fast or not, and checkpoints while the new run holds), so that a model
rather than a hand-set threshold decides which turns are worth taking.
``PRESETS`` names the candidate sets used by the pipeline.
"""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Params:
    ma: int = 20            # trend line: simple moving average of closes
    atr_n: int = 14         # ATR window used to scale every distance
    k_fast: float = 1.0     # entry A: body of the crossing bar, in ATR
    min_prior: int = 5      # entry A: bars spent on the other side before the cross
    d_clear: float = 1.0    # entry B: close must first get this far (ATR) beyond the MA20
    p_pull: float = 0.5     # entry B: then retrace this much (ATR) from the extreme
    k_thrust: float = 1.0   # entry B: body of the thrust bar, in ATR
    max_hold: int = 240     # safety cap on the holding time, in bars
    warmup: int = 1700      # bars needed before features are valid (MA1440 and its 240-bar slope)
    fee_taker: float = 0.0005   # OKX perpetual swap, regular tier, per side
    fee_maker: float = 0.0002
    seq_len: int = 120      # bars fed to the sequence model
    entry: str = "close"    # "close": signal at the bar close, fill at the next open
                            # "stop":  resting stop order at open +/- K x ATR, filled inside the bar
    min_natr_bps: float = 1.0   # no rule entry when ATR is below this many bps of price (dead market)
    all_crosses: bool = False   # bar-close entries only: also report crosses that are not fast (type X)
    ages: tuple = ()            # bar-close entries only: report the run again this many bars after the cross (type H)
    bar_min: int = 1            # bar size in minutes; larger bars are built from the 1-minute candles

    def to_dict(self):
        return asdict(self)


DEFAULT = Params()

PRESETS = {
    # the discretionary rule, acted on while the thrust is happening
    "stop": Params(entry="stop"),
    # the discretionary rule, acted on at the bar close
    "close": Params(entry="close"),
    # every decision point of the 1-minute trend; the rule entries of "close" are the A and B rows of this set
    "trend": Params(entry="close", all_crosses=True, ages=(1, 2, 3, 5, 8, 13, 21, 34, 55, 89)),
}

RAW_COLUMNS = ["ts", "open", "high", "low", "close", "vol", "vol_ccy", "vol_quote"]
MINUTE_MS = 60_000
