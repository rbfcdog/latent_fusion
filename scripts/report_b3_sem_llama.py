import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fusion.architecture_bc_experiment import paired_inference
from src.fusion.backtest_metrics import daily_returns, portfolio_metrics
from src.fusion.paired_attention_experiment import aggregate_rankings, load_forecast, load_protocol
from src.fusion.portfolio_execution import execute_portfolio
from scripts.advisor_benchmark import clean_json, verify_accounting


def run(out, dest, permutations=2000, seed=20261211):
    out, dest = Path(out), Path(dest)
    protocol = load_protocol(out)
    universe = protocol["universe"]
    schedule = json.loads((out / "schedule.json").read_text())
    prices = pd.read_parquet(out / "prices.parquet")
    end = min(pd.Timestamp(schedule["evaluation_end"]), prices.index[-1])
    prices = prices.loc[:end]
    dates = [pd.Timestamp(d) for d in schedule["decision_dates"]]
    rankings = {name: {} for name in ("attention", "numeric", "momentum")}
    for date in schedule["decision_dates"]:
        context, forecasted = load_forecast(out, date)
        ts = pd.Timestamp(date)
        for arm in ("attention", "numeric"):
            rankings[arm][ts] = aggregate_rankings(forecasted["rankings"][arm], universe)
        mom = {t: float(np.prod(1 + np.asarray(context["assets"][t]["daily_returns"][-20:])) - 1) for t in universe}
        rankings["momentum"][ts] = sorted(universe, key=lambda t: (-mom[t], universe.index(t)))

    def simulate(targets):
        def actions(date, held, known):
            chosen = targets[date][:4]
            return {t: "BUY" if t in chosen else "SELL" for t in universe}
        return execute_portfolio(prices, universe, dates, actions, cost_bps=10.0, rebalance="on_change")

    results = {arm: simulate(t) for arm, t in rankings.items()}
    results["buy_hold"] = execute_portfolio(prices, universe, dates[:1], lambda d, h, k: dict.fromkeys(universe, "BUY"), cost_bps=10.0, rebalance="on_change")
    curves = {arm: r["series"]["net"] for arm, r in results.items()}
    bh = curves["buy_hold"]
    metrics = {arm: portfolio_metrics(c, bh) for arm, c in curves.items()}
    audits = {arm: verify_accounting(r, prices, 10.0) for arm, r in results.items()}
    rets = {arm: daily_returns(c) for arm, c in curves.items()}
    paired = {}
    for a, b in (("attention", "buy_hold"), ("numeric", "buy_hold"), ("momentum", "buy_hold"), ("attention", "numeric"), ("attention", "momentum")):
        d = (rets[a] - rets[b]).to_numpy()
        paired[f"{a}_menos_{b}"] = {"hac5": paired_inference(d), "hac20": paired_inference(d, lag=20)}
    rng = np.random.default_rng(seed)
    final = {arm: float(metrics[arm]["total_return"]) for arm in curves}
    null = []
    for _ in range(permutations):
        targets = {d: list(rng.permutation(universe)) for d in dates}
        c = simulate(targets)["series"]["net"]
        null.append(float(c.iloc[-1] / c.iloc[0] - 1))
    null = np.asarray(null)
    placebo = {"n": permutations, "media": float(null.mean()), "dp": float(null.std()),
               "p_atencao_ge": float((1 + (null >= final["attention"]).sum()) / (1 + permutations)),
               "p_numerico_ge": float((1 + (null >= final["numeric"]).sum()) / (1 + permutations)),
               "p_momentum_ge": float((1 + (null >= final["momentum"]).sum()) / (1 + permutations))}
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curves).to_csv(dest / "equity.csv")
    pd.DataFrame(metrics).T.to_csv(dest / "metrics.csv")
    (dest / "report.json").write_text(json.dumps(clean_json({
        "painel": universe, "decisoes": len(dates), "retorno_final": final, "metrics": metrics,
        "paired": paired, "placebo_top4_aleatorio": placebo, "ledger_audits": audits,
        "llama": "nao executado; sem autorizacao da API", "protocol_sha256": protocol and (out / "protocol.sha256").read_text().strip()}),
        indent=2, ensure_ascii=False))
    return {"final": final, "placebo": placebo}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2]), indent=2))
