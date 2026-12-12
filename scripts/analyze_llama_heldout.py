import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.advisor_benchmark import clean_json
from scripts.run_llama_heldout import CONFIG, OUT, panel_prices
from src.fusion.architecture_bc_experiment import paired_inference
from src.fusion.backtest_metrics import daily_returns, portfolio_metrics
from src.fusion.paired_attention_experiment import aggregate_rankings
from src.fusion.portfolio_execution import execute_portfolio

SEED = 20261211


def run(permutations=2000):
    config = json.loads(CONFIG.read_text())
    rankings = json.loads((OUT / "rankings.json").read_text())
    curves = {}
    failures = {}
    series = {}
    for name, panel in config["panels"].items():
        universe = panel["universe"]
        prices = panel_prices(config, name)
        prices = prices.loc[:pd.Timestamp(config["end"])]
        dates = [pd.Timestamp(d) for d in config["dates"][panel["market"]]]
        targets, mom = {}, {}
        last = None
        failed = 0
        returns = prices.pct_change()
        for date in dates:
            roles = rankings[name][str(date.date())]
            if all(roles.get(r) for r in ("trend", "reversal", "risk")):
                last = aggregate_rankings([roles["trend"], roles["reversal"], roles["risk"]], universe)
            else:
                failed += 1
            targets[date] = last if last is not None else list(universe)
            m = (1 + returns.loc[:date].iloc[-20:]).prod() - 1
            mom[date] = sorted(universe, key=lambda t: (-m[t], universe.index(t)))
        failures[name] = failed

        def simulate(chosen, cost=10.0):
            def actions(date, held, known):
                top = chosen[date][:4]
                return {t: "BUY" if t in top else "SELL" for t in universe}
            return execute_portfolio(prices, universe, dates, actions, cost_bps=cost, rebalance="on_change")["series"]["net"]

        bh = execute_portfolio(prices, universe, dates[:1], lambda d, h, k: dict.fromkeys(universe, "BUY"), cost_bps=10.0, rebalance="on_change")["series"]["net"]
        rng = np.random.default_rng(SEED)
        null = []
        for _ in range(permutations):
            c = simulate({d: list(rng.permutation(universe)) for d in dates})
            null.append(float(c.iloc[-1] / c.iloc[0] - 1))
        llama, llama25, momentum = simulate(targets), simulate(targets, 25.0), simulate(mom)
        total = lambda c: float(c.iloc[-1] / c.iloc[0] - 1)
        series[name] = {"llama": daily_returns(llama), "llama25": daily_returns(llama25), "momentum": daily_returns(momentum), "bh": daily_returns(bh)}
        curves[name] = {"market": panel["market"], "llama": total(llama), "llama25": total(llama25), "momentum": total(momentum), "bh": total(bh),
                        "p_sorteio_ge": float((1 + (np.asarray(null) >= total(llama)).sum()) / (1 + permutations)),
                        "sharpe_llama": portfolio_metrics(llama, bh)["sharpe"], "sharpe_bh": portfolio_metrics(bh, bh)["sharpe"],
                        "max_dd_llama": portfolio_metrics(llama, bh)["max_drawdown"], "max_dd_bh": portfolio_metrics(bh, bh)["max_drawdown"]}

    def pooled(arm, panels, other="bh"):
        frame = pd.concat([series[p][arm] - series[p][other] for p in panels], axis=1).dropna()
        return frame.mean(axis=1)

    def inference(delta):
        d = delta.to_numpy()
        return {"hac5": paired_inference(d), "hac20": paired_inference(d, lag=20), "mean_daily": float(d.mean()),
                "cum_diff": float((1 + delta).prod() - 1), "n_days": len(d)}

    all_panels = list(config["panels"])
    result = {"falhas_por_painel": failures, "paineis": curves, "primario": inference(pooled("llama", all_panels))}
    result["us"] = inference(pooled("llama", [p for p in all_panels if p.startswith("US")]))
    result["b3"] = inference(pooled("llama", [p for p in all_panels if p.startswith("B3")]))
    result["custo_25bps"] = inference(pooled("llama25", all_panels))
    result["llama_menos_momentum"] = inference(pooled("llama", all_panels, "momentum"))
    result["momentum_menos_bh"] = inference(pooled("momentum", all_panels))
    primary = pooled("llama", all_panels)
    half = len(primary) // 2
    result["primeira_metade"] = inference(primary.iloc[:half])
    result["segunda_metade"] = inference(primary.iloc[half:])
    result["por_painel"] = {p: inference(series[p]["llama"] - series[p]["bh"])["hac5"]["hac_p_two_sided"] for p in all_panels}
    h = result["primario"]["hac5"]
    result["criterio_primario"] = {"cum_diff_positiva": result["primario"]["cum_diff"] > 0, "ic95_inferior_acima_de_zero": h["hac_ci95_low"] > 0}
    (OUT / "result.json").write_text(json.dumps(clean_json(result), indent=1, ensure_ascii=False))
    return result


if __name__ == "__main__":
    r = run(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
    print(json.dumps({k: r[k] for k in ("falhas_por_painel", "criterio_primario")}, indent=1))
