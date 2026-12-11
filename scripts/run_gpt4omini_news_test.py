import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openai import OpenAI

os.environ["DEV_MODEL"] = "openai/gpt-4o-mini"
os.environ["DEV_PROVIDER"] = "openai"

from scripts.dev_llama_variants import env_key, run_scores
from src.fusion.architecture_bc_experiment import paired_inference
from src.fusion.backtest_metrics import daily_returns, portfolio_metrics
from src.fusion.paired_attention_experiment import make_contexts, news_records
from src.fusion.portfolio_execution import execute_portfolio

RUN = Path("outputs/paired_attention_llama_v3_20261211")
OUT = Path("outputs/gpt4omini_news_test_20261211")


def main():
    OUT.mkdir(parents=True)
    protocol = json.loads((RUN / "protocol.json").read_text())
    schedule = json.loads((RUN / "schedule.json").read_text())
    universe = protocol["universe"]
    prices = pd.read_parquet("data/llama_news_api/prices_2024_2026.parquet")[universe]
    dates = pd.DatetimeIndex(schedule["decision_dates"])
    news = news_records("data/live_news/capture.jsonl")
    contexts = make_contexts(prices, news, "retrospective_publication", dates)
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=env_key())
    scores = run_scores(client, "news", contexts)
    (OUT / "scores.json").write_text(json.dumps(dict(zip(schedule["decision_dates"], scores)), indent=1))
    ranks = {d: sorted(universe, key=lambda t: (-s[t], universe.index(t))) for d, s in zip(dates, scores)}

    def actions(date, held, known):
        chosen = ranks[date][:4]
        return {t: "BUY" if t in chosen else "SELL" for t in universe}
    window = prices.loc[:pd.Timestamp(schedule["evaluation_end"])]
    arm = execute_portfolio(window, universe, list(dates), actions, cost_bps=10.0, rebalance="on_change")
    bh = execute_portfolio(window, universe, list(dates[:1]), lambda d, h, k: dict.fromkeys(universe, "BUY"),
                           cost_bps=10.0, rebalance="on_change")
    equity = pd.read_csv(RUN / "equity.csv", index_col=0, parse_dates=True)
    curve = arm["series"]["net"]
    bh_curve = bh["series"]["net"]
    assert curve.index.equals(bh_curve.index) and curve.index.equals(equity.index)
    assert np.allclose(bh_curve.to_numpy(), equity["buy_hold"].to_numpy(), atol=1e-9)
    result = {"metrics": portfolio_metrics(curve, bh_curve), "total_return": float(curve.iloc[-1] / curve.iloc[0] - 1)}
    for name, other in (("buy_hold", bh_curve), ("llama", equity["llama"])):
        delta = daily_returns(curve) - daily_returns(other)
        result["vs_" + name] = {"hac5": paired_inference(delta.to_numpy()),
                                "hac20": paired_inference(delta.to_numpy(), lag=20),
                                "cum_diff": float(curve.iloc[-1] / curve.iloc[0] - other.iloc[-1] / other.iloc[0])}
    pd.DataFrame({"gpt4omini_news": curve, "llama": equity["llama"], "buy_hold": bh_curve}).to_csv(OUT / "equity.csv")
    (OUT / "result.json").write_text(json.dumps(result, indent=1, default=float))
    return result


if __name__ == "__main__":
    json.dump(main(), sys.stdout, indent=1, default=float)
