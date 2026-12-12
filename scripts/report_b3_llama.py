import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fusion.architecture_bc_experiment import paired_inference
from src.fusion.backtest_metrics import daily_returns
from src.fusion.paired_attention_experiment import load_protocol
from src.fusion.portfolio_execution import execute_portfolio
from scripts.advisor_benchmark import clean_json


def run(out, dest, permutations=2000, seed=20261211):
    out, dest = Path(out), Path(dest)
    rep = Path(sorted(glob.glob(str(out / "reports" / "*")))[-1])
    full = json.loads((rep / "report.json").read_text())
    metrics = pd.read_csv(rep / "metrics.csv", index_col=0)
    curves = pd.read_csv(rep / "equity.csv", index_col=0, parse_dates=True)
    protocol = load_protocol(out)
    universe = protocol["universe"]
    schedule = json.loads((out / "schedule.json").read_text())
    prices = pd.read_parquet(out / "prices.parquet")
    prices = prices.loc[:min(pd.Timestamp(schedule["evaluation_end"]), prices.index[-1])]
    dates = [pd.Timestamp(d) for d in schedule["decision_dates"]]
    rets = {arm: daily_returns(curves[arm]) for arm in curves.columns}
    paired = {}
    for a, b in (("llama", "buy_hold"), ("llama", "numeric"), ("llama", "momentum")):
        d = (rets[a] - rets[b]).to_numpy()
        paired[f"{a}_menos_{b}"] = {"hac5": paired_inference(d), "hac20": paired_inference(d, lag=20)}
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        targets = {d: list(rng.permutation(universe)) for d in dates}

        def actions(date, held, known):
            chosen = targets[date][:4]
            return {t: "BUY" if t in chosen else "SELL" for t in universe}

        c = execute_portfolio(prices, universe, dates, actions, cost_bps=10.0, rebalance="on_change")["series"]["net"]
        null.append(float(c.iloc[-1] / c.iloc[0] - 1))
    null = np.asarray(null)
    final = {arm: float(metrics.loc[arm, "total_return"]) for arm in metrics.index}
    placebo = {"n": permutations, "media": float(null.mean()), "dp": float(null.std()),
               "p_atencao_ge": float((1 + (null >= final["attention"]).sum()) / (1 + permutations)),
               "p_numerico_ge": float((1 + (null >= final["numeric"]).sum()) / (1 + permutations)),
               "p_momentum_ge": float((1 + (null >= final["momentum"]).sum()) / (1 + permutations)),
               "p_llama_ge": float((1 + (null >= final["llama"]).sum()) / (1 + permutations))}
    dest.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(dest / "metrics.csv")
    curves.to_csv(dest / "equity.csv")
    (dest / "report.json").write_text(json.dumps(clean_json({
        "painel": universe, "decisoes": len(dates), "retorno_final": final, "paired_llama": paired,
        "paired_llama_minus_attention": full["paired_llama_minus_attention"],
        "placebo_top4_aleatorio": placebo, "ledger_audits": full["ledger_audits"],
        "custo_llama_usd": full["api_usage_separate_from_equity"]["usage"]["cost_usd"],
        "protocol_sha256": full["protocol_sha256"], "fonte": str(rep)}), indent=2, ensure_ascii=False))
    return {"final": final, "placebo": placebo, "paired": {k: v["hac5"]["hac_p_two_sided"] for k, v in paired.items()}}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2]), indent=2))
