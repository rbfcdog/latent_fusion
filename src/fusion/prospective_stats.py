from __future__ import annotations

import math

import numpy as np
from scipy import stats


def rank_vector(values):
    return stats.rankdata(np.asarray(values, dtype=float), method="average")


def centered_unit(ranks):
    centered = ranks - ranks.mean()
    norm = float(np.linalg.norm(centered))
    return centered / norm if norm > 0 else np.zeros_like(centered)


def rank_ic(scores, outcome):
    s = centered_unit(rank_vector(scores))
    y = centered_unit(rank_vector(outcome))
    return float(s @ y)


def newey_west(values, lag):
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 3 or lag < 0 or lag >= n:
        raise ValueError("série curta ou defasagem inválida")
    centered = x - x.mean()
    variance = float(centered @ centered / n)
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * float(centered[k:] @ centered[:-k] / n)
    se = math.sqrt(max(variance, 0.0) / n)
    mean = float(x.mean())
    t = mean / se if se > 0 else 0.0
    p = float(stats.t.sf(t, df=n - 1))
    return {"mean": mean, "se": se, "t": t, "p_one_sided": p, "lag": lag, "n": n}


def permutation_ic(score_rows, outcome_rows, *, repetitions, seed):
    rng = np.random.default_rng(seed)
    n_dates = len(score_rows)
    observed = np.empty(n_dates)
    null_sum = np.zeros(repetitions)
    for i, (s, y) in enumerate(zip(score_rows, outcome_rows)):
        unit_s = centered_unit(rank_vector(s))
        unit_y = centered_unit(rank_vector(y))
        observed[i] = float(unit_s @ unit_y)
        if not unit_s.any():
            continue
        shuffled = rng.permuted(np.tile(unit_s, (repetitions, 1)), axis=1)
        null_sum += shuffled @ unit_y
    null_mean = null_sum / n_dates
    mean = float(observed.mean())
    p = float((1 + np.sum(null_mean >= mean - 1e-15)) / (repetitions + 1))
    return {"mean_ic": mean, "p_one_sided": p, "null_sd": float(null_mean.std()), "per_date": observed.tolist(),
            "repetitions": repetitions}


def sign_flip(differences, *, repetitions, seed):
    d = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(repetitions, len(d)))
    null = (signs * d).mean(axis=1)
    mean = float(d.mean())
    p = float((1 + np.sum(null >= mean - 1e-15)) / (repetitions + 1))
    return {"mean_difference": mean, "p_one_sided": p, "repetitions": repetitions}


def topk_basket(scores, order_key, k):
    ranked = sorted(scores, key=lambda ticker: (-scores[ticker], order_key[ticker]))
    return ranked[:k]


def topk_performance(baskets, outcomes, *, cost_bps):
    gross, net, turnover = [], [], []
    previous = set()
    for basket, y in zip(baskets, outcomes):
        current = set(basket)
        k = len(current)
        traded = len(current ^ previous) / k
        mean = float(np.mean([y[t] for t in basket]))
        gross.append(mean)
        turnover.append(traded)
        net.append(mean - traded * cost_bps / 1e4)
        previous = current
    return {"gross": gross, "net": net, "turnover": turnover}


def required_decisions(effect, sd, *, alpha, power):
    z = stats.norm.isf(alpha) + stats.norm.ppf(power)
    return int(math.ceil((z * sd / effect) ** 2))


def minimum_detectable(n, sd, *, alpha, power):
    z = stats.norm.isf(alpha) + stats.norm.ppf(power)
    return float(z * sd / math.sqrt(n))


def power_at(effect, n, sd, *, alpha):
    z = stats.norm.isf(alpha)
    return float(stats.norm.sf(z - effect * math.sqrt(n) / sd))
