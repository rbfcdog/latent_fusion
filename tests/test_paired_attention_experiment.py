import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.fusion.paired_attention_experiment import aggregate_rankings, load_protocol, make_contexts, make_labels, prepare, prospective_window, report
from src.fusion.portfolio_execution import execute_portfolio


class PairedAttentionExperimentTest(unittest.TestCase):
    def test_borda_has_one_four_asset_portfolio_and_deterministic_ties(self):
        universe = list("ABCDEFGH")
        rankings = [list("ABCDEFGH"), list("HGFEDCBA"), list("BADCFEHG")]
        ranking = aggregate_rankings(rankings, universe)
        self.assertEqual(ranking, list("BADCFEHG"))
        sessions = pd.bdate_range("2025-01-02", periods=20)
        prices = pd.DataFrame({ticker: 100 * (1 + (i + 1) / 1000) ** np.arange(20)
                               for i, ticker in enumerate(universe)}, index=sessions)
        result = execute_portfolio(prices, universe, [sessions[4]],
                                   lambda date, held, known: {ticker: "BUY" if ticker in ranking[:4] else "SELL" for ticker in universe},
                                   cost_bps=10, rebalance="on_change")
        fill = result["ledger"][0]
        self.assertEqual(fill["held_after"], sorted(ranking[:4]))
        self.assertEqual(sum(weight > 0 for weight in fill["weights_after"].values()), 4)
        self.assertAlmostEqual(result["series"]["net"].iloc[0], 1 / 1.001)
        expected = (prices.loc[sessions[-1], ranking[:4]] / prices.loc[sessions[5], ranking[:4]]).mean() / 1.001
        self.assertAlmostEqual(result["series"]["net"].iloc[-1], expected)
        tied = aggregate_rankings([list("ABCDEFGH"), list("HGFEDCBA"), list("ABCDEFGH")], universe)
        self.assertEqual(tied, universe)

    def test_partial_duplicate_unknown_and_wrong_number_of_rankings_rejected(self):
        universe = list("ABCD")
        for invalid in ([universe] * 2, [universe, universe, list("ABCC")],
                        [universe, universe, list("ABCE")], [universe, universe, list("ABC")]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                aggregate_rankings(invalid, universe)

    def test_both_context_views_exclude_future_prices_and_late_seen_titles(self):
        sessions = pd.bdate_range("2025-01-02", periods=90)
        prices = pd.DataFrame({ticker: 100 * (1 + (i + 1) / 1000) ** np.arange(90)
                               for i, ticker in enumerate("ABCD")}, index=sessions)
        news = [{"ticker": "A", "title": "Resultado trimestral",
                 "published_at": sessions[45].tz_localize("UTC").isoformat(),
                 "first_seen_at": sessions[70].tz_localize("UTC").isoformat()}]
        strict = make_contexts(prices, news, "strict_first_seen", [sessions[50]])[0]
        retrospective = make_contexts(prices, news, "retrospective_publication", [sessions[50]])[0]
        self.assertEqual(strict["assets"]["A"]["headlines"], [])
        self.assertEqual(retrospective["assets"]["A"]["headlines"], [
            {"title": "Resultado trimestral", "available_on": str(sessions[47].date()), "age_sessions": 3}])
        changed = prices.copy()
        changed.loc[sessions[51]:] *= 99
        self.assertEqual(retrospective, make_contexts(changed, news, "retrospective_publication", [sessions[50]])[0])
        self.assertEqual(len(retrospective["assets"]["A"]["daily_returns"]), 41)
        self.assertEqual(set(retrospective), {"decision_date", "universe", "horizon", "return_dates", "assets"})

    def test_labels_purge_both_boundaries_and_never_export_test_targets(self):
        sessions = pd.bdate_range("2025-01-02", periods=130)
        prices = pd.DataFrame({ticker: 100 * (1 + (i + 1) / 1000) ** np.arange(130)
                               for i, ticker in enumerate("ABCD")}, index=sessions)
        labels = make_labels(prices, sessions[75], sessions[100])
        train_dates = pd.to_datetime(labels.loc[labels["split"] == "train", "date"])
        val_dates = pd.to_datetime(labels.loc[labels["split"] == "val", "date"])
        self.assertEqual(train_dates.max(), sessions[69])
        self.assertEqual(val_dates.min(), sessions[76])
        self.assertEqual(val_dates.max(), sessions[94])
        self.assertEqual(set(labels["split"]), {"train", "val"})
        value = labels.loc[(labels["date"] == str(sessions[69].date())) & (labels["ticker"] == "A"), "target"].iloc[0]
        expected = 1.001 ** 5 - np.mean([(1 + i / 1000) ** 5 for i in range(1, 5)])
        self.assertAlmostEqual(value, expected)
        changed = prices.copy()
        changed.loc[sessions[101]:] *= 100
        pd.testing.assert_frame_equal(labels, make_labels(changed, sessions[75], sessions[100]))

    def test_preparation_keeps_last_week_without_test_labels_and_blocks_incomplete_report(self):
        sessions = pd.bdate_range("2025-01-02", periods=130)
        prices = pd.DataFrame({ticker: 100 * (1 + (i + 1) / 1000) ** np.arange(130)
                               for i, ticker in enumerate("ABCD")}, index=sessions)
        articles = [{"ticker": ticker, "title": ticker + str(day.date()),
                     "published_at": day.tz_localize("UTC").isoformat(),
                     "first_seen_at": day.tz_localize("UTC").isoformat()}
                    for ticker in prices for day in sessions]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices.to_parquet(root / "prices.parquet")
            (root / "news.jsonl").write_text("".join(json.dumps(row) + "\n" for row in articles))
            out = root / "paired"
            prepare(root / "prices.parquet", root / "news.jsonl", out)
            protocol = load_protocol(out)
            schedule = json.loads((out / "schedule.json").read_text())
            self.assertGreater(pd.Timestamp(schedule["decision_dates"][-1]), sessions[-7])
            labels = pd.read_csv(out / "labels.csv")
            self.assertEqual(set(labels["split"]), {"train", "val"})
            self.assertLess(pd.Timestamp(labels["date"].max()), pd.Timestamp(schedule["decision_dates"][0]))
            self.assertEqual(protocol["evaluation_news_policy"], "strict_first_seen")
            with self.assertRaisesRegex(ValueError, "Histórico incompleto"):
                report(out)
            self.assertFalse((out / "llm").exists())

    def test_prospective_window_respects_dst_early_close_and_forbids_backfill(self):
        sessions = pd.to_datetime(["2026-10-30", "2026-11-02", "2026-11-27", "2026-11-30"])
        calendar = pd.DataFrame({
            "open_at": ["2026-10-30T09:30:00-04:00", "2026-11-02T09:30:00-05:00",
                        "2026-11-27T09:30:00-05:00", "2026-11-30T09:30:00-05:00"],
            "close_at": ["2026-10-30T16:00:00-04:00", "2026-11-02T16:00:00-05:00",
                         "2026-11-27T13:00:00-05:00", "2026-11-30T16:00:00-05:00"]}, index=sessions)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            calendar.to_csv(out / "calendar.csv", index_label="session")
            (out / "schedule.json").write_text(json.dumps({
                "decision_dates": ["2026-10-30", "2026-11-27"], "execution_dates": ["2026-11-02", "2026-11-30"]}))
            for stamp in ("2026-10-30T20:29:59Z", "2026-11-02T14:00:00Z", "2026-11-03T15:00:00Z"):
                with self.subTest(stamp=stamp), patch("src.fusion.paired_attention_experiment.now", return_value=pd.Timestamp(stamp).to_pydatetime()):
                    with self.assertRaises(ValueError):
                        prospective_window(out, {}, "2026-10-30")
            with patch("src.fusion.paired_attention_experiment.now", return_value=pd.Timestamp("2026-10-30T20:30:00Z").to_pydatetime()):
                self.assertEqual(prospective_window(out, {}, "2026-10-30"), pd.Timestamp("2026-11-02T14:00:00Z"))
            with patch("src.fusion.paired_attention_experiment.now", return_value=pd.Timestamp("2026-11-27T18:30:00Z").to_pydatetime()):
                self.assertEqual(prospective_window(out, {}, "2026-11-27"), pd.Timestamp("2026-11-30T14:00:00Z"))


if __name__ == "__main__":
    unittest.main()
