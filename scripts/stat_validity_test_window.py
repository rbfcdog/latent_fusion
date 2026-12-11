import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.dev_signal_scan import target
from src.fusion.portfolio_execution import execute_portfolio

RUN = Path("outputs/paired_attention_llama_v3_20261211")
OUT = Path("outputs/gpt4omini_news_test_20261211")
RNG = np.random.default_rng(20261211)


def baskets_from_fills(arm):
    fills = json.loads((RUN / f"{arm}_fills.json").read_text())
    return {pd.Timestamp(f["decision_date"]): list(f["held_after"]) for f in fills}


def main():
    protocol = json.loads((RUN / "protocol.json").read_text())
    universe = protocol["universe"]
    prices = pd.read_parquet("data/llama_news_api/prices_2024_2026.parquet")[universe]
    scores = json.loads((OUT / "scores.json").read_text())
    arms = {a: baskets_from_fills(a) for a in ("attention", "numeric", "momentum", "llama")}
    arms["gpt4omini_news"] = {pd.Timestamp(d): sorted(universe, key=lambda t: (-s[t], universe.index(t)))[:4]
                              for d, s in scores.items()}
    dates = [d for d in arms["llama"] if prices.index.get_loc(d) + 6 < len(prices)]
    js = [prices.index.get_loc(d) for d in dates]
    ys = [target(prices, j) for j in js]
    null = np.empty((20000, len(dates)))
    for k, y in enumerate(ys):
        v = y.to_numpy()
        idx = np.argsort(RNG.random((20000, len(v))), axis=1)[:, :4]
        null[:, k] = v[idx].mean(axis=1)
    null_mean = null.mean(axis=1)
    out = {"decisoes_com_janela_5d_completa": len(dates)}
    for arm, b in arms.items():
        obs = np.array([y[b[d]].mean() for d, y in zip(dates, ys)])
        out[arm] = {"excesso_top4_medio_pct_5d": round(float(obs.mean() * 100), 3),
                    "p_unilateral_permutacao": round(float((null_mean >= obs.mean()).mean()), 4),
                    "acerto_vs_mediana": round(float((obs > 0).mean()), 3)}
    out["nulo_sd_pct"] = round(float(null_mean.std() * 100), 3)
    out["efeito_minimo_detectavel_pct_5d_(p<0.05)"] = round(float(np.quantile(null_mean, 0.95) * 100), 3)
    window = prices.loc[:pd.Timestamp("2026-10-20")]
    bh = execute_portfolio(window, universe, dates[:1], lambda d, h, k: dict.fromkeys(universe, "BUY"),
                           cost_bps=10.0, rebalance="on_change")["series"]["net"]
    final = {}
    for arm, b in arms.items():
        r = execute_portfolio(window, universe, dates, lambda d, h, k, b=b: {t: "BUY" if t in b[d] else "SELL" for t in universe},
                              cost_bps=10.0, rebalance="on_change")["series"]["net"]
        final[arm] = float(r.iloc[-1] / bh.iloc[-1] - 1)
    sims = []
    for _ in range(1000):
        pick = {d: list(RNG.choice(universe, 4, replace=False)) for d in dates}
        r = execute_portfolio(window, universe, dates, lambda d, h, k: {t: "BUY" if t in pick[d] else "SELL" for t in universe},
                              cost_bps=10.0, rebalance="on_change")["series"]["net"]
        sims.append(float(r.iloc[-1] / bh.iloc[-1] - 1))
    sims = np.array(sims)
    out["cesta_aleatoria_vs_bh"] = {"media": round(float(sims.mean()), 4), "sd": round(float(sims.std()), 4),
                                    "p95": round(float(np.quantile(sims, 0.95)), 4)}
    out["retorno_relativo_ao_bh"] = {a: round(v, 4) for a, v in final.items()}
    out["p_retorno_vs_aleatorio"] = {a: round(float((sims >= v).mean()), 3) for a, v in final.items()}
    daily_sd = 0.0009916575
    out["potencia"] = {"se_anual_diferenca": round(daily_sd * 252, 3),
                       "sessoes_para_t2_com_efeito_observado": int(89 * (2 / (0.00037385766 / daily_sd)) ** 2),
                       "anos_equivalentes": round(89 * (2 / (0.00037385766 / daily_sd)) ** 2 / 252, 1)}
    (OUT / "validade_estatistica.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
