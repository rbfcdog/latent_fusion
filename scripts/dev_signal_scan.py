import numpy as np
import pandas as pd

VAL_END = pd.Timestamp("2026-06-11")


def load():
    prices = pd.read_parquet("data/llama_news_api/prices_2024_2026.parquet")
    prices.index = pd.to_datetime(prices.index)
    return prices


def dev_dates(prices, step):
    idx = prices.index
    out = []
    for j in range(41, len(idx) - 6, step):
        if idx[j + 6] <= VAL_END:
            out.append(j)
    return out


def factors(prices, j):
    ret = prices.pct_change()
    r = ret.iloc[j - 40:j + 1]
    f = pd.DataFrame(index=prices.columns)
    f["mom20"] = (1 + r.iloc[-20:]).prod() - 1
    f["mom5"] = (1 + r.iloc[-5:]).prod() - 1
    f["rev1"] = -r.iloc[-1]
    f["lowvol"] = -r.iloc[-20:].std()
    f["mom40"] = (1 + r).prod() - 1
    f["rev5"] = -f["mom5"]
    return f


def target(prices, j):
    fwd = prices.iloc[j + 6] / prices.iloc[j + 1] - 1
    return fwd - fwd.mean()


def evaluate(prices, step, top=4):
    rows = []
    for j in dev_dates(prices, step):
        f, y = factors(prices, j), target(prices, j)
        for name in f:
            ic = f[name].rank().corr(y.rank())
            sel = f[name].nlargest(top).index
            rows.append((prices.index[j], name, ic, y[sel].mean()))
    d = pd.DataFrame(rows, columns=["date", "factor", "ic", "top4_excess"])
    g = d.groupby("factor")
    res = pd.DataFrame({
        "n": g.size(),
        "ic_mean": g.ic.mean(),
        "ic_t": g.ic.mean() / (g.ic.std() / np.sqrt(g.size())),
        "top4_excess_pct": g.top4_excess.mean() * 100,
        "top4_t": g.top4_excess.mean() / (g.top4_excess.std() / np.sqrt(g.size())),
    })
    return res.round(3)


if __name__ == "__main__":
    p = load()
    print(evaluate(p, 5).to_string())
