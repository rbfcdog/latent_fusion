import json
import sys

import numpy as np

from src.fusion import prospective_stats as st


def simulate(rho, sims, n_dates=104, n_assets=94, reps=1000, alpha=0.0125, seed=0):
    rng = np.random.default_rng(seed)
    hits, sd = 0, []
    for i in range(sims):
        y = [rng.standard_t(4, n_assets) for _ in range(n_dates)]
        s = [rho * v + np.sqrt(1 - rho ** 2) * rng.standard_t(4, n_assets) for v in y]
        result = st.permutation_ic(s, y, repetitions=reps, seed=i)
        hits += result["p_one_sided"] <= alpha
        sd.append(np.std(result["per_date"]))
    return {"rho": rho, "taxa_de_rejeicao": hits / sims, "sd_ic_por_decisao": float(np.mean(sd)), "simulacoes": sims}


if __name__ == "__main__":
    sims = int(sys.argv[1])
    print(json.dumps([simulate(r, sims) for r in (0.0, 0.035, 0.05)], indent=1))
