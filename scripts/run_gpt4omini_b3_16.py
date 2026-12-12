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

RUN = Path("outputs/paired_b3_colab_20261211/experiment")
REF = Path("outputs/paired_b3_colab_20261211/report_completo")
OUT = Path("outputs/paired_b3_colab_20261211/gpt4omini_16")


def main(permutations=2000, seed=20261211):
    OUT.mkdir(parents=True)
    protocol = json.loads((RUN / "protocol.json").read_text())
    schedule = json.loads((RUN / "schedule.json").read_text())
    universe = protocol["universe"]
    prices = pd.read_parquet(RUN / "prices.parquet")[universe]
    dates = pd.DatetimeIndex(schedule["decision_dates"])
    news = news_records(str(RUN / "news.jsonl"))
    contexts = make_contexts(prices, news, "retrospective_publication", dates)
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=env_key())
    scores = run_scores(client, "news", contexts)
    (OUT / "scores.json").write_text(json.dumps(dict(zip(schedule["decision_dates"], scores)), indent=1))
    ranks = {d: sorted(universe, key=lambda t: (-s[t], universe.index(t))) for d, s in zip(dates, scores)}
    window = prices.loc[:pd.Timestamp(schedule["evaluation_end"])]

    def simulate(targets):
        def actions(date, held, known):
            chosen = targets[date][:4]
            return {t: "BUY" if t in chosen else "SELL" for t in universe}
        return execute_portfolio(window, universe, list(dates), actions, cost_bps=10.0, rebalance="on_change")

    arm = simulate(ranks)
    curve = arm["series"]["net"]
    equity = pd.read_csv(REF / "equity.csv", index_col=0, parse_dates=True)
    assert curve.index.equals(equity.index)
    bh_curve = equity["buy_hold"]
    result = {"metrics": portfolio_metrics(curve, bh_curve), "total_return": float(curve.iloc[-1] / curve.iloc[0] - 1)}
    for name in ("buy_hold", "attention", "llama", "numeric", "momentum"):
        delta = daily_returns(curve) - daily_returns(equity[name])
        result["vs_" + name] = {"hac5": paired_inference(delta.to_numpy()), "hac20": paired_inference(delta.to_numpy(), lag=20),
                                "cum_diff": float(curve.iloc[-1] / curve.iloc[0] - equity[name].iloc[-1] / equity[name].iloc[0])}
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        c = simulate({d: list(rng.permutation(universe)) for d in dates})["series"]["net"]
        null.append(float(c.iloc[-1] / c.iloc[0] - 1))
    result["p_sorteio_ge"] = float((1 + (np.asarray(null) >= result["total_return"]).sum()) / (1 + permutations))
    pd.concat([curve.rename("gpt4omini_news"), equity], axis=1).to_csv(OUT / "equity.csv")
    (OUT / "result.json").write_text(json.dumps(result, indent=1, default=float))
    return result


if __name__ == "__main__":
    json.dump(main(), sys.stdout, indent=1, default=float)
