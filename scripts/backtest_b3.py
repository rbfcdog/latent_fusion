import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.fusion import b3_calendar as cal
from src.fusion.b3_universe import NAMES_B3
from src.fusion import prospective_stats as st
from src.fusion.prospective_study import canon

PROTOCOL = json.loads(Path("config/prospective_study_v2.json").read_text())
OUT = Path("outputs/backtest_b3_20261211")
NEWS = Path("data/live_news/backfill_b3")
UNIVERSE = list(NAMES_B3)
SEED = PROTOCOL["analysis"]["seed"]
TOP_K = PROTOCOL["top_k"]
COST = PROTOCOL["cost_bps"]


def env_key():
    for line in Path(".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit(1)


def load_prices():
    raw = pd.read_parquet(OUT / "prices_all_candidates.parquet")
    prices = raw[[t + ".SA" for t in UNIVERSE]]
    prices.columns = UNIVERSE
    return prices.loc[prices.notna().sum(axis=1) >= 30]


def weekly_dates(first, count):
    monday = pd.Timestamp(first) - pd.Timedelta(days=pd.Timestamp(first).weekday())
    out = []
    for week in range(count):
        start = monday + pd.Timedelta(weeks=week)
        week_sessions = cal.sessions(start, start + pd.Timedelta(days=4))
        if len(week_sessions):
            out.append(week_sessions[-1])
    return pd.DatetimeIndex(out)


def load_news():
    rows = []
    for ticker in UNIVERSE:
        path = NEWS / f"{ticker}.jsonl"
        if path.exists():
            rows += [json.loads(line) for line in path.read_text().splitlines()]
    frame = pd.DataFrame(rows)
    frame["published"] = pd.to_datetime(frame["published_at"], utc=True)
    return frame.sort_values("published")


def headlines(news, index, date):
    cutoff = cal.close_at(date).tz_convert("UTC")
    lookback = PROTOCOL["news"]["lookback_days"]
    window = news[(news["published"] <= cutoff) & (news["published"] >= cutoff - pd.Timedelta(days=lookback))]
    result = {t: [] for t in UNIVERSE}
    for ticker, group in window.groupby("ticker"):
        for _, row in group.sort_values("published", ascending=False).head(PROTOCOL["news"]["max_headlines"]).iterrows():
            day = row["published"].tz_convert("America/Sao_Paulo").tz_localize(None).normalize()
            age = 0 if day >= date else int(index.searchsorted(date, side="right") - index.searchsorted(day, side="right"))
            result[ticker].append({"titulo": row["title"], "age_sessions": age})
    return result


def schema():
    props = {t: {"type": "number", "minimum": -2, "maximum": 2} for t in UNIVERSE}
    return {"type": "json_schema", "json_schema": {"name": "scores", "strict": True, "schema": {
        "type": "object", "properties": {"scores": {"type": "object", "properties": props, "required": UNIVERSE,
                                                   "additionalProperties": False}, "reason": {"type": "string"}},
        "required": ["scores", "reason"], "additionalProperties": False}}}


def request(context, temperature):
    arm = PROTOCOL["arms"][0]
    return {"model": arm["model"], "temperature": temperature, "max_tokens": PROTOCOL["prompt"]["max_tokens"], "n": 1,
            "stream": False, "extra_body": {"provider": arm["provider"]},
            "messages": [{"role": "system", "content": PROTOCOL["prompt"]["system"]},
                         {"role": "user", "content": json.dumps(context, ensure_ascii=False, sort_keys=True)}],
            "response_format": schema()}


def call(client, context, cache, lock_state):
    key = hashlib.sha256(canon(context).encode()).hexdigest()
    if key in cache:
        return cache[key]
    for temperature in PROTOCOL["prompt"]["retry_temperatures"]:
        response = client.chat.completions.create(**request(context, temperature))
        lock_state["tokens"] += response.usage.total_tokens if response.usage else 0
        try:
            parsed = json.loads(response.choices[0].message.content)["scores"]
            if set(parsed) != set(UNIVERSE) or not all(isinstance(v, (int, float)) and -2 <= v <= 2 for v in parsed.values()):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            lock_state["failures"] += 1
            continue
        with (OUT / "cache.jsonl").open("a") as stream:
            stream.write(json.dumps({"key": key, "scores": parsed}) + "\n")
        cache[key] = parsed
        return parsed
    return None


def main():
    from openai import OpenAI
    OUT.mkdir(parents=True, exist_ok=True)
    prices = load_prices()
    news = load_news()
    index = cal.sessions("2023-12-01", "2026-12-31")
    dates = [d for d in weekly_dates("2024-02-02", 140) if d in prices.index
             and prices.index.get_loc(d) + 6 < len(prices) and prices.index.get_loc(d) >= 21]
    cache = {}
    if (OUT / "cache.jsonl").exists():
        for line in (OUT / "cache.jsonl").read_text().splitlines():
            row = json.loads(line)
            cache[row["key"]] = row["scores"]
    contexts = [{"data_decisao": str(d.date()), "manchetes": headlines(news, index, d)} for d in dates]
    state = {"tokens": 0, "failures": 0}
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=env_key())
    with ThreadPoolExecutor(4) as pool:
        scores = list(pool.map(lambda c: call(client, c, cache, state), contexts))
    rows, y_rows, s_rows, momentum_rows, placebo_rows, valid_assets = [], [], [], [], [], []
    for d, ctx, s in zip(dates, contexts, scores):
        j = prices.index.get_loc(d)
        window = prices.iloc[[j - 20, j, j + 1, j + 6]]
        ok = [t for t in UNIVERSE if window[t].notna().all()]
        y = {t: float(prices[t].iloc[j + 6] / prices[t].iloc[j + 1] - 1) for t in ok}
        mom = {t: float(prices[t].iloc[j] / prices[t].iloc[j - 20] - 1) for t in ok}
        plc = {t: int(hashlib.sha256(f"{SEED}|{d.date()}|{t}|placebo".encode()).hexdigest(), 16) / 16 ** 64 for t in ok}
        llm = {t: (s[t] if s else 0.0) for t in ok}
        y_rows.append([y[t] for t in ok]); s_rows.append([llm[t] for t in ok])
        momentum_rows.append([mom[t] for t in ok]); placebo_rows.append([plc[t] for t in ok])
        valid_assets.append(ok)
        rows.append({"date": str(d.date()), "n_assets": len(ok), "valid_scores": s is not None,
                     "headlines": sum(len(v) for v in ctx["manchetes"].values()),
                     "assets_with_news": sum(1 for v in ctx["manchetes"].values() if v),
                     "nonzero": int(sum(1 for v in llm.values() if v != 0))})
    frame = pd.DataFrame(rows)
    ic = {name: [st.rank_ic(s, y) if np.ptp(s) > 0 else 0.0 for s, y in zip(r, y_rows)]
          for name, r in (("gpt4omini_news", s_rows), ("momentum20", momentum_rows), ("random_placebo", placebo_rows))}
    frame["ic_gpt"], frame["ic_mom"], frame["ic_placebo"] = ic["gpt4omini_news"], ic["momentum20"], ic["random_placebo"]
    frame.to_csv(OUT / "per_decision.csv", index=False)
    primary = st.permutation_ic(s_rows, y_rows, repetitions=PROTOCOL["analysis"]["permutations"], seed=SEED)
    diff = np.array(ic["gpt4omini_news"]) - np.array(ic["momentum20"])
    result = {"decisions": len(dates), "first": str(dates[0].date()), "last": str(dates[-1].date()),
              "assets": len(UNIVERSE), "failures_after_retries": int(sum(1 for s in scores if s is None)),
              "format_failures": state["failures"], "tokens_new_calls": state["tokens"],
              "mean_assets_with_news": float(frame["assets_with_news"].mean()),
              "mean_nonzero_scores": float(frame["nonzero"].mean()),
              "H1": {"mean_ic": primary["mean_ic"], "p_permutation": primary["p_one_sided"], "null_sd": primary["null_sd"],
                     "nw": st.newey_west(ic["gpt4omini_news"], 2), "alpha": 0.0125},
              "momentum20": {"mean_ic": float(np.mean(ic["momentum20"])), "nw": st.newey_west(ic["momentum20"], 2)},
              "random_placebo": {"mean_ic": float(np.mean(ic["random_placebo"])), "nw": st.newey_west(ic["random_placebo"], 2)},
              "H2_vs_momentum": st.sign_flip(diff, repetitions=PROTOCOL["analysis"]["permutations"], seed=SEED),
              "ic_by_year": {str(y): {"mean_ic": float(np.mean(g)), "n": int(len(g))}
                             for y, g in pd.Series(ic["gpt4omini_news"], index=pd.to_datetime(frame["date"]).dt.year).groupby(level=0)}}
    topk = {}
    for name, rows_s in (("gpt4omini_news", s_rows), ("momentum20", momentum_rows), ("random_placebo", placebo_rows)):
        baskets, outcomes = [], []
        for d, t_list, s, y in zip(dates, valid_assets, rows_s, y_rows):
            mean = float(np.mean(y))
            order = sorted(range(len(t_list)), key=lambda i: (-s[i], hashlib.sha256(f"{SEED}|{d.date()}|{t_list[i]}".encode()).hexdigest()))[:TOP_K]
            baskets.append([t_list[i] for i in order])
            outcomes.append({t_list[i]: y[i] - mean for i in range(len(t_list))})
        perf = st.topk_performance(baskets, outcomes, cost_bps=COST)
        topk[name] = {"gross_mean_pct_5d": float(np.mean(perf["gross"]) * 100), "net_mean_pct_5d": float(np.mean(perf["net"]) * 100),
                      "turnover_mean": float(np.mean(perf["turnover"])),
                      "net_nw": st.newey_west(perf["net"], 2)}
    result["topk_excess_vs_equal_weight"] = topk
    (OUT / "result.json").write_text(json.dumps(result, indent=1, default=float))
    (OUT / "permutation_null_sd.json").write_text(json.dumps({"null_sd": primary["null_sd"]}))
    np.save(OUT / "ic_gpt.npy", np.array(ic["gpt4omini_news"]))
    return result


if __name__ == "__main__":
    json.dump(main(), sys.stdout, indent=1, default=float)
