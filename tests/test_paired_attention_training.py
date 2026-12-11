from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from src.fusion import paired_attention_training as training


def _context():
    dates = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(41)]
    return {"decision_date": dates[-1], "universe": ["BBB", "AAA"], "horizon": 5, "return_dates": dates, "assets": {ticker: {"daily_returns": [i / 1000 for i in range(41)], "past_vol": 0.2, "headlines": [{"title": f"{ticker} antiga", "available_on": dates[-5], "age_sessions": 4}, {"title": f"{ticker} recente", "available_on": dates[-1], "age_sessions": 0}]} for ticker in ("BBB", "AAA")}}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _prepared(root):
    repo, out = root / "repo", root / "experiment"
    repo.mkdir()
    out.mkdir()
    sources = {}
    for name in training._SOURCES:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("pass\n", encoding="utf-8")
        sources[name] = _digest(path)
    inputs = {}
    for name in ("prices.parquet", "contexts.jsonl", "labels.csv", "schedule.json", "news.jsonl"):
        path = out / name
        path.write_bytes(name.encode())
        inputs[name] = _digest(path)
    protocol = {"seeds": [42, 43, 44], "window": 32, "seq_len": 10, "horizon": 5, "max_events": 8, "event_dim": 385, "epochs": 8, "patience": 2, "max_residual": 0.02, "moment_id": "AutonLab/MOMENT-1-small", "moment_revision": training._MOMENT_REVISION, "text_id": "sentence-transformers/all-MiniLM-L6-v2", "text_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "mode": "historical", "train_end": "2020-03-31", "val_end": "2020-06-30", "universe": ["BBB", "AAA"], "code_hashes": sources, "input_hashes": inputs}
    training._save_json(out / "protocol.json", protocol)
    (out / "protocol.sha256").write_text(_digest(out / "protocol.json") + "\n", encoding="ascii")
    return repo, out, protocol


def _completed(out, protocol):
    artifacts = out / "train_artifacts"
    artifacts.mkdir()
    names = [f"{arm}_{seed}{suffix}" for arm in ("numeric", "attention") for seed in (42, 43, 44) for suffix in (".pt", "_history.csv")]
    names.extend(("trainval_predictions.json", "training_contexts.json", "labels_purged.json", "encoders/moment/model.safetensors", "encoders/text/model.safetensors"))
    for name in names:
        path = artifacts / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    manifest = {"status": "completed", "protocol_sha256": _digest(out / "protocol.json"), "input_hashes": protocol["input_hashes"], "code_hashes": protocol["code_hashes"], "runtime_versions": {"python": "teste"}, "seeds": [42, 43, 44], "artifacts": {name: _digest(artifacts / name) for name in names}, "encoder_revisions": {name: {"model_id": protocol[f"{name}_id"], "revision": protocol[f"{name}_revision"], "path": f"encoders/{name}"} for name in ("moment", "text")}}
    manifest["runtime_sha256"] = training._content_hash(manifest["runtime_versions"])
    training._save_json(out / "training_manifest.json", manifest)
    (out / "training_manifest.sha256").write_text(_digest(out / "training_manifest.json") + "\n", encoding="ascii")
    return manifest


class PairedAttentionTrainingTests(unittest.TestCase):
    def test_ten_causal_windows_use_only_41_known_returns(self):
        known = [i / 1000 for i in range(41)]
        windows = training._window_values(known)
        self.assertEqual(len(windows), 10)
        self.assertTrue(all(len(window) == 32 for window in windows))
        self.assertEqual(windows[0], known[:32])
        self.assertEqual(windows[-1], known[9:41])
        extended = known + [999999.0] * 20
        self.assertEqual(training._window_values(extended[:41]), windows)
        with self.assertRaises(ValueError):
            training._window_values(extended)

    def test_overlapping_moment_windows_deduplicate_and_reject_conflicts(self):
        context = _context()
        following = copy.deepcopy(context)
        following["return_dates"] = [(date.fromisoformat(day) + timedelta(days=1)).isoformat() for day in context["return_dates"]]
        following["decision_date"] = following["return_dates"][-1]
        for asset in following["assets"].values():
            asset["daily_returns"] = asset["daily_returns"][1:] + [0.041]
            for headline in asset["headlines"]:
                headline["available_on"] = following["return_dates"][-1 - headline["age_sessions"]]
        windows, samples = training._moment_window_rows([context, following], context["universe"])
        self.assertEqual(len(windows), 22)
        self.assertEqual(len(samples), 4)
        self.assertEqual(samples[0][1:], samples[2][:-1])
        self.assertEqual(windows[samples[0][0]], context["assets"]["BBB"]["daily_returns"][:32])
        following["assets"]["AAA"]["daily_returns"][0] += 0.1
        with self.assertRaises(ValueError):
            training._moment_window_rows([context, following], context["universe"])

    def test_existing_moment_padding_matches_causal_windows_without_forward(self):
        import numpy as np
        from src.fusion.fast_demo_data import _moment_batch
        known = [i / 1000 for i in range(41)]
        values, masks = _moment_batch(np.asarray(known, dtype=np.float32), np.arange(31, 41), 32)
        self.assertEqual(values.shape, (10, 1, 512))
        np.testing.assert_array_equal(values[:, 0, :32], np.asarray(training._window_values(known), dtype=np.float32))
        self.assertTrue(masks[:, :32].all())
        self.assertFalse(masks[:, 32:].any())
        self.assertFalse(values[:, :, 32:].any())
        windows = np.asarray(training._window_values(known)[:3], dtype=np.float32)
        batched, _ = _moment_batch(windows.reshape(-1), np.arange(len(windows)) * 32 + 31, 32)
        np.testing.assert_array_equal(batched[:, 0, :32], windows)

    def test_headline_rows_preserve_exact_shared_subset_and_slots(self):
        context = _context()
        rows = training._headline_rows([context], context["universe"])
        self.assertEqual(rows, [(context["decision_date"], ticker, slot, headline["title"], headline["age_sessions"]) for ticker in context["universe"] for slot, headline in enumerate(context["assets"][ticker]["headlines"])])
        self.assertEqual([row[4] / 5 for row in rows], [0.8, 0.0, 0.8, 0.0])
        self.assertEqual(context, _context())

    def test_context_rejects_future_headlines_and_misaligned_age(self):
        context = _context()
        self.assertIs(training._validate_context(context, context["universe"]), context)
        context["assets"]["AAA"]["headlines"][0]["available_on"] = "2099-01-01"
        with self.assertRaises(ValueError):
            training._validate_context(context, context["universe"])
        context = _context()
        context["assets"]["AAA"]["headlines"][0]["age_sessions"] = 3
        with self.assertRaises(ValueError):
            training._validate_context(context, context["universe"])

    def test_context_rejects_extra_llm_fields_and_more_than_eight_titles(self):
        context = _context()
        context["assets"]["AAA"]["headlines"][0]["url"] = "https://example.invalid"
        with self.assertRaises(ValueError):
            training._validate_context(context, context["universe"])
        context = _context()
        context["assets"]["AAA"]["headlines"] *= 5
        with self.assertRaises(ValueError):
            training._validate_context(context, context["universe"])

    def test_full_ranking_ties_follow_original_universe_order(self):
        universe = ["CCC", "AAA", "BBB", "DDD"]
        scores = {"AAA": 1.0, "DDD": -2.0, "BBB": 3.0, "CCC": 1.0}
        ranking = training._ranking(scores, universe)
        self.assertEqual(ranking, ["BBB", "CCC", "AAA", "DDD"])
        self.assertEqual(set(ranking), set(universe))
        self.assertEqual(training._ranking(dict.fromkeys(universe, 0.0), universe), universe)
        with self.assertRaises(ValueError):
            training._ranking({"AAA": 0.0}, universe)
        scores["AAA"] = float("nan")
        with self.assertRaises(ValueError):
            training._ranking(scores, universe)

    def test_source_and_input_mutations_fail_before_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo, out, protocol = _prepared(Path(temporary))
            with patch.object(training, "_REPO", repo), patch.object(training, "_cuda") as cuda:
                self.assertEqual(training._protocol(out), protocol)
                (repo / "src" / "unrelated.py").write_text("pass\n", encoding="utf-8")
                self.assertEqual(training._source_hashes(protocol), protocol["code_hashes"])
                source = repo / training._SOURCES[0]
                source.write_text("raise RuntimeError\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    training._protocol(out)
                source.write_text("pass\n", encoding="utf-8")
                (out / "news.jsonl").write_text("alterado", encoding="utf-8")
                with self.assertRaises(ValueError):
                    training._protocol(out)
                cuda.assert_not_called()

    def test_completed_artifacts_are_checked_without_gpu_forward(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo, out, protocol = _prepared(Path(temporary))
            manifest = _completed(out, protocol)
            with patch.object(training, "_REPO", repo), patch.object(training, "_runtime_versions", return_value=manifest["runtime_versions"]), patch.object(training, "_cuda") as cuda:
                self.assertEqual(training._verify_training(out), (protocol, manifest))
                (out / "train_artifacts" / "attention_42.pt").write_bytes(b"alterado")
                with self.assertRaises(ValueError):
                    training._verify_training(out)
                cuda.assert_not_called()

    def test_protocol_and_manifest_mutations_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo, out, protocol = _prepared(Path(temporary))
            manifest = _completed(out, protocol)
            with patch.object(training, "_REPO", repo), patch.object(training, "_runtime_versions", return_value=manifest["runtime_versions"]):
                changed = copy.deepcopy(protocol)
                changed["train_end"] = "2020-04-01"
                training._save_json(out / "protocol.json", changed)
                with self.assertRaises(ValueError):
                    training._verify_training(out)
                training._save_json(out / "protocol.json", protocol)
                changed_manifest = copy.deepcopy(manifest)
                changed_manifest["status"] = "failed"
                training._save_json(out / "training_manifest.json", changed_manifest)
                with self.assertRaises(ValueError):
                    training._verify_training(out)

    def test_failed_attempt_is_preserved_and_cannot_restart(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            with patch.object(training, "_protocol", side_effect=ValueError("entrada inválida")), patch.object(training, "_cuda") as cuda:
                with self.assertRaises(ValueError):
                    training.fit_models(out)
                manifest = json.loads((out / "training_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["status"], "failed")
                self.assertEqual(manifest["error"]["message"], "entrada inválida")
                self.assertTrue((out / "train_artifacts").is_dir())
                with self.assertRaises(FileExistsError):
                    training.fit_models(out)
                cuda.assert_not_called()

    def test_prospective_deadline_rejects_expired_attempt(self):
        with self.assertRaises(RuntimeError):
            training._deadline({"mode": "prospective", "first_decision_cutoff_utc": "2000-01-01T00:00:00+00:00"})
        with self.assertRaises(ValueError):
            training._deadline({"mode": "prospective", "first_decision_cutoff_utc": "2099-01-01T00:00:00"})


if __name__ == "__main__":
    unittest.main()
