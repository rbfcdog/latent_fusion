import json
from pathlib import Path

import pandas as pd

from src.fusion.b3_universe import NAMES_B3
from scripts.fetch_live_news import TICKERS as ORIGINAL_US

B3_SEEN = ["VALE3", "PETR4", "ITUB4", "BBAS3", "AXIA3", "BBDC4", "B3SA3", "ABEV3", "WEGE3", "PRIO3", "SBSP3", "BPAC11", "RENT3", "SUZB3", "ITSA4", "EQTL3"]
START, END = "2024-02-02", "2026-10-20"


def chunks(items, sizes):
    out, i = [], 0
    for size in sizes:
        out.append(items[i:i + size])
        i += size
    assert i == len(items)
    return out


def decision_dates(index):
    index = pd.DatetimeIndex(index)
    frame = pd.Series(index, index=index)
    last = frame.groupby([index.isocalendar().year.values, index.isocalendar().week.values]).max()
    dates = [d for d in last if d >= pd.Timestamp(START)]
    position = {d: i for i, d in enumerate(index)}
    return [str(d.date()) for d in dates if position[d] + 6 < len(index) and position[d] >= 41 and d <= pd.Timestamp(END)]


def main():
    us = pd.read_parquet("outputs/backtest_novos_ativos_20261211/prices.parquet")
    b3 = pd.read_parquet("outputs/backtest_b3_20261211/prices_all_candidates.parquet")
    us_tickers = sorted(us.columns)
    assert not set(us_tickers) & set(ORIGINAL_US)
    b3_tickers = sorted(t for t in NAMES_B3 if t not in B3_SEEN)
    panels = {}
    for i, group in enumerate(chunks(us_tickers, [16, 16, 16, 15, 15])):
        panels[f"US{i + 1}"] = {"market": "US", "universe": group}
    for i, group in enumerate(chunks(b3_tickers, [14, 14])):
        panels[f"B3_{i + 1}"] = {"market": "B3", "universe": group}
    config = {"version": "heldout-llama-v1", "start": START, "end": END, "top_k": 4, "cost_bps": 10.0, "horizon": 5,
              "panels": panels,
              "dates": {"US": decision_dates(us.index), "B3": decision_dates(b3.loc[b3[[t + ".SA" for t in b3_tickers]].notna().all(axis=1)].index)}}
    Path("config/heldout_llama_v1.json").write_text(json.dumps(config, indent=1, ensure_ascii=False))
    return {k: (v["market"], len(v["universe"])) for k, v in panels.items()}, {k: (len(v), v[0], v[-1]) for k, v in config["dates"].items()}


if __name__ == "__main__":
    print(main())
