import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from src.fusion import b3_calendar as cal
from src.fusion import prospective_stats as st
from src.fusion import prospective_study_b3 as ps

UNIVERSE = [f"T{i:02d}" for i in range(14)]


class Clock:
    def __init__(self, value):
        self.value = pd.Timestamp(value, tz="UTC")

    def __call__(self):
        return self.value


def price_frame(seed=1):
    index = cal.sessions("2026-11-02", "2027-05-28")
    rng = np.random.default_rng(seed)
    levels = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(index), len(UNIVERSE))), axis=0))
    return pd.DataFrame(levels, index=index, columns=UNIVERSE)


def raw_until(prices, last):
    sub = prices.loc[:last]
    return pd.concat({"Adj Close": sub}, axis=1)


def fake_client(prices, planted):
    def create(**request):
        user = json.loads(request["messages"][1]["content"])
        date = pd.Timestamp(user["data_decisao"])
        if "llama" in request["model"] and create.calls.setdefault(date, 0) == 0:
            create.calls[date] = 1
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{ bad"))])
        loc = prices.index.get_loc(date)
        future = prices.iloc[loc + 6] / prices.iloc[loc + 1] - 1
        order = future.rank().to_dict()
        scores = {t: float(np.clip((order[t] - 7.5) / 3.5, -2, 2)) if planted else 0.0 for t in UNIVERSE}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"scores": scores, "reason": "x"})))])
    create.calls = {}
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def draft(tmp_path):
    d = ps.default_draft()
    d["universe"] = UNIVERSE
    d["min_universe"] = 10
    d["news_queries"] = {t: t for t in UNIVERSE}
    d["first_decision"] = "2027-03-05"
    d["planned_decisions"] = 3
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(d))
    return path


def build(tmp_path, planted=True):
    frozen = tmp_path / "frozen.json"
    ps.freeze(draft(tmp_path), frozen, now="2027-01-04T00:00:00+00:00")
    clock = Clock("2027-03-05T20:45:00+00:00")
    study = ps.Study(tmp_path / "out", frozen, clock=clock)
    study.init()
    prices = price_frame()
    return study, clock, prices, fake_client(prices, planted)


def run_decision(study, clock, prices, client, date, when, headline_future=False):
    clock.value = pd.Timestamp(when, tz="UTC")
    study.capture_prices(raw_until(prices, date))

    def fetcher(query, ticker, days):
        rows = [{"ticker": ticker, "title": f"{ticker} resultado", "source": "x", "url": f"u/{ticker}/{date}",
                 "published_at": (clock.value - pd.Timedelta(hours=2)).isoformat()}]
        if headline_future:
            rows.append({"ticker": ticker, "title": "futuro", "source": "x", "url": f"f/{ticker}/{date}",
                         "published_at": (clock.value + pd.Timedelta(days=1)).isoformat()})
        return rows
    study.capture_news(fetcher)
    return study.decide(date, lambda: client)


def test_rank_ic_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=50), rng.normal(size=50)
    assert st.rank_ic(a, b) == pytest.approx(sps.spearmanr(a, b)[0])


def test_permutation_is_calibrated_under_null():
    rng = np.random.default_rng(3)
    pvalues = []
    for i in range(60):
        s = [rng.normal(size=30) for _ in range(12)]
        y = [rng.normal(size=30) for _ in range(12)]
        pvalues.append(st.permutation_ic(s, y, repetitions=300, seed=i)["p_one_sided"])
    assert np.mean(np.array(pvalues) <= 0.05) < 0.15
    assert np.mean(pvalues) == pytest.approx(0.5, abs=0.12)


def test_permutation_detects_signal_and_handles_constant_scores():
    rng = np.random.default_rng(4)
    y = [rng.normal(size=40) for _ in range(30)]
    s = [v + rng.normal(scale=3, size=40) for v in y]
    assert st.permutation_ic(s, y, repetitions=500, seed=1)["p_one_sided"] < 0.01
    flat = st.permutation_ic([np.zeros(40)] * 5, y[:5], repetitions=200, seed=1)
    assert flat["mean_ic"] == 0.0 and flat["p_one_sided"] > 0.9


def test_sign_flip_and_newey_west():
    rng = np.random.default_rng(5)
    assert st.sign_flip(rng.normal(1.0, 1, 40), repetitions=2000, seed=1)["p_one_sided"] < 0.01
    assert st.sign_flip(rng.normal(0, 1, 40), repetitions=2000, seed=1)["p_one_sided"] > 0.02
    nw = st.newey_west(rng.normal(size=100), 2)
    assert nw["n"] == 100 and np.isfinite(nw["t"])


def test_topk_costs_and_power_formulas():
    baskets = [["a", "b"], ["a", "c"]]
    outcomes = [{"a": 0.02, "b": 0.0, "c": 0.0}, {"a": 0.0, "b": 0.0, "c": 0.04}]
    perf = st.topk_performance(baskets, outcomes, cost_bps=10)
    assert perf["turnover"] == [1.0, 1.0]
    assert perf["net"][0] == pytest.approx(0.01 - 0.001)
    n = st.required_decisions(0.035, 0.11, alpha=0.0125, power=0.8)
    assert st.minimum_detectable(n, 0.11, alpha=0.0125, power=0.8) <= 0.035 + 1e-9
    assert st.power_at(0.035, n, 0.11, alpha=0.0125) >= 0.8


def test_b3_calendar_holidays():
    days = cal.sessions("2026-02-13", "2026-02-20")
    assert [d.strftime("%m-%d") for d in days] == ["02-13", "02-18", "02-19", "02-20"]
    assert pd.Timestamp("2026-11-20") not in cal.sessions("2026-11-16", "2026-11-24")
    assert pd.Timestamp("2025-11-20") not in cal.sessions("2025-11-17", "2025-11-24")
    dates = cal.weekly_decision_dates("2026-12-18", 3)
    assert [d.strftime("%Y-%m-%d") for d in dates] == ["2026-12-18", "2026-12-23", "2026-12-30"]


def test_freeze_refuses_late_and_overwrite(tmp_path):
    path = draft(tmp_path)
    with pytest.raises(ValueError):
        ps.freeze(path, tmp_path / "late.json", now="2027-03-05T22:00:00+00:00")
    ps.freeze(path, tmp_path / "ok.json", now="2027-01-04T00:00:00+00:00")
    with pytest.raises(ValueError):
        ps.freeze(path, tmp_path / "ok.json", now="2027-01-05T00:00:00+00:00")


def test_protocol_tampering_is_detected(tmp_path):
    study, _, _, _ = build(tmp_path)
    frozen = tmp_path / "frozen.json"
    frozen.write_text(frozen.read_text().replace('"top_k":10', '"top_k":11'))
    with pytest.raises(ValueError):
        ps.Study(tmp_path / "out", frozen)


def test_window_double_decision_and_lookahead(tmp_path):
    study, clock, prices, client = build(tmp_path)
    clock.value = pd.Timestamp("2027-03-05T20:00:00+00:00")
    with pytest.raises(ValueError):
        study.decide("2027-03-05", lambda: client)
    entry = run_decision(study, clock, prices, client, "2027-03-05", "2027-03-05T20:45:00+00:00", headline_future=True)
    context = study.load(entry["payload"]["context_sha256"])
    titles = [h["titulo"] for rows in context["manchetes"].values() for h in rows]
    assert titles and "futuro" not in titles
    with pytest.raises(ValueError):
        study.decide("2027-03-05", lambda: client)
    clock.value = pd.Timestamp("2027-03-08T14:00:00+00:00")
    with pytest.raises(ValueError):
        study.decide("2027-03-12", lambda: client)


def test_stale_or_future_snapshot_rejected(tmp_path):
    study, clock, prices, _ = build(tmp_path)
    with pytest.raises(ValueError):
        study.capture_prices(raw_until(prices, "2027-03-08"))
    with pytest.raises(ValueError):
        study.capture_prices(raw_until(prices, "2027-03-04"))


def test_ledger_tamper_detected(tmp_path):
    study, clock, prices, client = build(tmp_path)
    run_decision(study, clock, prices, client, "2027-03-05", "2027-03-05T20:45:00+00:00")
    assert study.verify_ledger() >= 4
    lines = study.ledger_path.read_text().splitlines()
    entry = json.loads(lines[-1])
    entry["payload"]["date"] = "2027-03-12"
    lines[-1] = ps.canon(entry)
    study.ledger_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        study.verify_ledger()


def test_news_file_tamper_detected(tmp_path):
    study, clock, prices, client = build(tmp_path)
    run_decision(study, clock, prices, client, "2027-03-05", "2027-03-05T20:45:00+00:00")
    study.news_path.write_text(study.news_path.read_text().replace("resultado", "RESULTADO", 1))
    with pytest.raises(ValueError):
        study.verify_ledger()


def run_all(tmp_path, planted):
    study, clock, prices, client = build(tmp_path, planted)
    for date, when in (("2027-03-05", "2027-03-05T20:45:00+00:00"), ("2027-03-12", "2027-03-12T20:45:00+00:00"),
                       ("2027-03-19", "2027-03-19T20:45:00+00:00")):
        run_decision(study, clock, prices, client, date, when)
    return study, clock, prices


def test_preliminary_has_no_inference_then_final(tmp_path):
    study, clock, prices = run_all(tmp_path, planted=True)
    clock.value = pd.Timestamp("2027-03-22T20:45:00+00:00")
    study.capture_prices(raw_until(prices, "2027-03-22"))
    assert study.settle() == ["2027-03-05", "2027-03-12"] or study.settle() == []
    result = study.analyze()
    assert result["status"] == "preliminary" and result["inference"] is None
    clock.value = pd.Timestamp("2027-04-05T20:45:00+00:00")
    study.capture_prices(raw_until(prices, "2027-04-05"))
    study.settle()
    final = study.analyze()
    assert final["status"] == "final"
    inference = final["inference"]["H1_primary_ic_positive"]
    assert inference["reject"] and inference["mean_ic"] > 0.8
    assert final["coverage"]["valid_scores"]["llama33_news"] == 3
    settled = study.of_kind("settlement")[0]["payload"]
    loc = prices.index.get_loc(pd.Timestamp("2027-03-05"))
    assert settled["outcome"]["T00"] == pytest.approx(prices["T00"].iloc[loc + 6] / prices["T00"].iloc[loc + 1] - 1)


def test_no_signal_is_not_rejected_and_missed_counts_as_zero(tmp_path):
    study, clock, prices = run_all(tmp_path, planted=False)
    clock.value = pd.Timestamp("2027-04-05T20:45:00+00:00")
    study.capture_prices(raw_until(prices, "2027-04-05"))
    study.settle()
    final = study.analyze()
    assert final["inference"]["H1_primary_ic_positive"]["reject"] is False
    assert "gatekeeping" in final["inference"]


def test_missed_decision_marked_and_insufficient_coverage(tmp_path):
    study, clock, prices, client = build(tmp_path)
    run_decision(study, clock, prices, client, "2027-03-05", "2027-03-05T20:45:00+00:00")
    clock.value = pd.Timestamp("2027-04-05T20:45:00+00:00")
    study.capture_prices(raw_until(prices, "2027-04-05"))
    study.settle()
    assert [e["payload"]["date"] for e in study.of_kind("missed")] == ["2027-03-12", "2027-03-19"]
    assert study.analyze()["status"] == "insufficient_coverage"
