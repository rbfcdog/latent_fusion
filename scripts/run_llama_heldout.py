import hashlib
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from openai import OpenAI

from src.fusion.paired_attention_experiment import make_contexts
from src.fusion.paired_rank_llm import MODEL, PROVIDER, _requests

CONFIG = Path("config/heldout_llama_v1.json")
OUT = Path("outputs/llama_heldout_20261212")
MANIFEST = {"model": MODEL, "provider": PROVIDER, "temperature": 0, "max_tokens": 2048}
LOCK = threading.Lock()


def env_key():
    for line in Path(".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit(1)


def panel_prices(config, name):
    panel = config["panels"][name]
    if panel["market"] == "US":
        raw = pd.read_parquet("outputs/backtest_novos_ativos_20261211/prices.parquet")[panel["universe"]]
    else:
        raw = pd.read_parquet("outputs/backtest_b3_20261211/prices_all_candidates.parquet")[[t + ".SA" for t in panel["universe"]]]
        raw.columns = panel["universe"]
        raw = raw.dropna(how="any")
    return raw


def call(client, request, universe, cache_path, cache):
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    if key in cache:
        return cache[key]
    invalid = 0
    transport = 0
    while True:
        try:
            response = client.chat.completions.create(**request)
            content = response.choices[0].message.content
            ranked = json.loads(content)["ranked_assets"]
            if sorted(ranked) != sorted(universe):
                raise ValueError("permutação inválida")
            usage = response.usage
            row = {"key": key, "ranked": ranked, "id": response.id, "tokens": usage.total_tokens if usage else 0,
                   "cost": float(getattr(usage, "cost", 0) or 0) if usage else 0.0, "at": time.time()}
            with LOCK:
                with cache_path.open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                cache[key] = row
            return row
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            invalid += 1
            if invalid > 2:
                return {"key": key, "ranked": None}
        except Exception:
            transport += 1
            if transport > 8:
                return {"key": key, "ranked": None, "transport_failed": True}
            time.sleep(min(90, 2 ** transport + random.random() * 3))


def main(workers=6):
    config = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    client = OpenAI(api_key=env_key(), base_url="https://openrouter.ai/api/v1", max_retries=0, timeout=180)
    jobs = []
    caches = {}
    for name, panel in config["panels"].items():
        prices = panel_prices(config, name)
        dates = pd.DatetimeIndex(config["dates"][panel["market"]])
        contexts = make_contexts(prices, [], "retrospective_publication", dates)
        path = OUT / f"{name}.cache.jsonl"
        cache = {}
        if path.exists():
            cache = {r["key"]: r for r in map(json.loads, path.read_text().splitlines())}
        caches[name] = (path, cache)
        for context in contexts:
            for role, request in zip(("trend", "reversal", "risk"), _requests(MANIFEST, context)):
                jobs.append((name, context["decision_date"], role, request, panel["universe"]))
    done = [0]

    def run(job):
        name, date, role, request, universe = job
        path, cache = caches[name]
        row = call(client, request, universe, path, cache)
        done[0] += 1
        if done[0] % 50 == 0:
            print(done[0], len(jobs), flush=True)
        return name, date, role, row.get("ranked")

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(run, jobs))
    rankings = {}
    for name, date, role, ranked in results:
        rankings.setdefault(name, {}).setdefault(date, {})[role] = ranked
    (OUT / "rankings.json").write_text(json.dumps(rankings))
    failed = sum(1 for _, _, _, r in results if r is None)
    print("LLAMA_HELDOUT_DONE", len(results), "failed", failed)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
