import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fusion import prospective_stats as st

US = Path("outputs/backtest_novos_ativos_20261211/per_decision.csv")
BR = Path("outputs/backtest_b3_20261211/per_decision.csv")
OUT = Path("outputs/backtest_b3_20261211/pooled_markets.json")


def week(frame):
    iso = pd.to_datetime(frame["date"]).dt.isocalendar()
    return frame.assign(week=iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2))


def summarize(series, label):
    values = series.to_numpy()
    nw = st.newey_west(values, 2)
    flip = st.sign_flip(values, repetitions=20000, seed=20261211)
    return {"label": label, "n": len(values), "mean_ic": nw["mean"], "se_nw": nw["se"], "t_nw": nw["t"],
            "p_sign_flip": flip["p_one_sided"], "ci95": [nw["mean"] - 1.96 * nw["se"], nw["mean"] + 1.96 * nw["se"]]}


def main():
    us, br = week(pd.read_csv(US)), week(pd.read_csv(BR))
    cols = ["week", "date", "ic_gpt", "ic_mom", "ic_placebo", "n_assets"]
    merged = us[cols].merge(br[cols], on="week", suffixes=("_us", "_br"))
    pooled = (merged["ic_gpt_us"] + merged["ic_gpt_br"]) / 2
    weighted = (merged["ic_gpt_us"] * merged["n_assets_us"] + merged["ic_gpt_br"] * merged["n_assets_br"]) / (merged["n_assets_us"] + merged["n_assets_br"])
    mom = (merged["ic_mom_us"] + merged["ic_mom_br"]) / 2
    plc = (merged["ic_placebo_us"] + merged["ic_placebo_br"]) / 2
    years = pd.to_datetime(merged["date_us"]).dt.year
    by_year = {str(y): {"mean_ic": float(pooled[years == y].mean()), "n": int((years == y).sum())} for y in sorted(years.unique())}
    diff = summarize(pooled - mom, "modelo menos momentum20")
    result = {"momentum20": summarize(mom, "momentum20 conjunto"), "placebo": summarize(plc, "placebo conjunto"),
              "model_minus_momentum": diff, "by_year": by_year, "weeks_matched": len(merged), "us78": summarize(merged["ic_gpt_us"], "78 ativos americanos novos"),
              "b3": summarize(merged["ic_gpt_br"], "44 ações da B3"),
              "pooled_equal_weight": summarize(pooled, "média simples dos dois mercados"),
              "pooled_by_assets": summarize(weighted, "ponderada pelo número de ativos"),
              "correlation_between_markets": float(np.corrcoef(merged["ic_gpt_us"], merged["ic_gpt_br"])[0, 1])}
    OUT.write_text(json.dumps(result, indent=1, default=float))
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=float))
