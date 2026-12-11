from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import tempfile
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path


_SEEDS = (42, 43, 44)
_MOMENT_REVISION = "411e288267f82cce86296dbe4d6c8bc533cc162f"
_PACKAGES = ("numpy", "pandas", "torch", "momentfm", "sentence-transformers", "transformers", "huggingface-hub", "safetensors")
_REPO = Path(__file__).resolve().parents[2]
_SOURCES = ("src/fusion/paired_attention_training.py", "src/fusion/fast_demo_data.py", "src/fusion/fast_residual_experiment.py", "src/fusion/event_experiment.py", "src/fusion/event_model.py", "src/fusion/models.py", "src/fusion/llama_agent_harness.py")


def _content_hash(value):
    from src.fusion.llama_agent_harness import content_hash
    return content_hash(value)


def _file_hash(path):
    from src.fusion.llama_agent_harness import file_hash
    return file_hash(path)


def _load_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Chave JSON duplicada")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError(f"Número JSON não finito: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=invalid)


def _save_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _iso_date(value):
    try:
        if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
            raise ValueError
    except ValueError as exc:
        raise ValueError("Data deve usar YYYY-MM-DD") from exc
    return value


def _finite(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _validate_context(context, universe):
    if not isinstance(universe, list) or not universe or any(not isinstance(t, str) or not t for t in universe) or len(set(universe)) != len(universe):
        raise ValueError("Universo inválido")
    expected = {"decision_date", "universe", "horizon", "return_dates", "assets"}
    if not isinstance(context, dict) or set(context) != expected or context["universe"] != universe or type(context["horizon"]) is not int or context["horizon"] != 5:
        raise ValueError("Contexto fora do contrato pareado")
    decision = _iso_date(context["decision_date"])
    dates = context["return_dates"]
    if not isinstance(dates, list) or len(dates) != 41 or any(_iso_date(d) > decision for d in dates) or any(a >= b for a, b in zip(dates, dates[1:])) or dates[-1] != decision:
        raise ValueError("Contexto exige 41 retornos conhecidos em pregões crescentes")
    assets = context["assets"]
    if not isinstance(assets, dict) or set(assets) != set(universe):
        raise ValueError("Ativos do contexto diferem do universo")
    for ticker in universe:
        asset = assets[ticker]
        if not isinstance(asset, dict) or set(asset) != {"daily_returns", "past_vol", "headlines"}:
            raise ValueError("Campos de ativo fora do contrato")
        returns = asset["daily_returns"]
        if not isinstance(returns, list) or len(returns) != 41 or not all(_finite(v) for v in returns) or not _finite(asset["past_vol"]) or asset["past_vol"] < 0:
            raise ValueError("Retornos ou volatilidade inválidos")
        headlines = asset["headlines"]
        if not isinstance(headlines, list) or len(headlines) > 8:
            raise ValueError("São permitidas no máximo oito manchetes por ativo")
        for headline in headlines:
            if not isinstance(headline, dict) or set(headline) != {"title", "available_on", "age_sessions"} or not isinstance(headline["title"], str) or not headline["title"].strip():
                raise ValueError("Manchete fora do subconjunto compartilhado")
            age = headline["age_sessions"]
            if type(age) is not int or not 0 <= age <= 4 or _iso_date(headline["available_on"]) != dates[-1 - age]:
                raise ValueError("Idade da manchete desalinhada dos pregões disponíveis")
    return context


def _window_values(known_returns):
    if not isinstance(known_returns, list) or len(known_returns) != 41 or not all(_finite(v) for v in known_returns):
        raise ValueError("MOMENT exige exatamente 41 retornos conhecidos")
    return [known_returns[start:start + 32] for start in range(10)]


def _headline_rows(contexts, universe):
    rows = []
    for context in contexts:
        _validate_context(context, universe)
        for ticker in universe:
            for slot, headline in enumerate(context["assets"][ticker]["headlines"]):
                rows.append((context["decision_date"], ticker, slot, headline["title"], headline["age_sessions"]))
    return rows


def _ranking(scores, universe):
    if not isinstance(scores, dict) or set(scores) != set(universe) or not all(_finite(v) for v in scores.values()):
        raise ValueError("Ranking exige escores finitos de todo o universo")
    return sorted(universe, key=lambda ticker: -scores[ticker])


def _relative_file(root, name):
    path = Path(name)
    if not isinstance(name, str) or path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Caminho de artefato inválido")
    result = Path(root) / path
    if result.is_symlink() or not result.is_file() or not result.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f"Artefato ausente ou externo: {name}")
    return result


def _check_hashes(root, hashes):
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Manifesto sem hashes congelados")
    for name, expected in hashes.items():
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected) or _file_hash(_relative_file(root, name)) != expected:
            raise ValueError(f"Artefato ou fonte alterado: {name}")


def _source_hashes(protocol):
    names = set(_SOURCES) | set(protocol["code_hashes"])
    return {name: _file_hash(_relative_file(_REPO, name)) for name in sorted(names)}


def _runtime_versions():
    return {"python": platform.python_version(), **{package: importlib.metadata.version(package) for package in _PACKAGES}}


def _protocol(out):
    seal = _relative_file(out, "protocol.sha256").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", seal) or _file_hash(out / "protocol.json") != seal:
        raise ValueError("Manifesto do protocolo alterado")
    protocol = _load_json(out / "protocol.json")
    fixed = {"seeds": list(_SEEDS), "window": 32, "seq_len": 10, "horizon": 5, "max_events": 8, "event_dim": 385, "epochs": 8, "patience": 2, "max_residual": 0.02, "moment_id": "AutonLab/MOMENT-1-small", "moment_revision": _MOMENT_REVISION, "text_id": "sentence-transformers/all-MiniLM-L6-v2"}
    if not isinstance(protocol, dict) or any(protocol.get(k) != v for k, v in fixed.items()) or not isinstance(protocol.get("text_revision"), str) or not re.fullmatch(r"[0-9a-f]{40}", protocol["text_revision"]):
        raise ValueError("Protocolo ou revisões dos encoders incompatíveis")
    if protocol.get("mode") not in ("historical", "prospective") or _iso_date(protocol["train_end"]) >= _iso_date(protocol["val_end"]):
        raise ValueError("Partições ou modo inválidos")
    required = {"prices.parquet", "contexts.jsonl", "labels.csv", "schedule.json", "news.jsonl"}
    if not required.issubset(protocol.get("input_hashes", {})) or not set(_SOURCES).issubset(protocol.get("code_hashes", {})):
        raise ValueError("Protocolo não vincula todas as entradas e fontes do treinamento")
    _check_hashes(out, protocol["input_hashes"])
    _check_hashes(_REPO, protocol["code_hashes"])
    return protocol


def _deadline(protocol):
    if protocol["mode"] == "prospective":
        value = protocol.get("first_decision_cutoff_utc")
        if not isinstance(value, str):
            raise ValueError("Protocolo prospectivo sem prazo de treinamento")
        cutoff = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if cutoff.tzinfo is None or cutoff.utcoffset().total_seconds() != 0:
            raise ValueError("Prazo prospectivo deve ter fuso UTC")
        if datetime.now(timezone.utc) >= cutoff:
            raise RuntimeError("Treinamento não concluído antes do primeiro corte prospectivo")


def _cuda():
    try:
        import google.colab
    except ImportError as exc:
        raise RuntimeError("Execute exclusivamente no Google Colab com GPU CUDA") from exc
    if not any(os.environ.get(key) for key in ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION", "COLAB_GPU")):
        raise RuntimeError("Ambiente Google Colab não confirmado")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Ative CUDA no Colab; CPU e GPU local não são permitidas")
    return torch


@contextmanager
def _offline():
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
    previous = {key: os.environ.get(key) for key in keys}
    os.environ.update({key: "1" for key in keys})
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _snapshots(artifacts, protocol, allow_downloads):
    from huggingface_hub import snapshot_download
    result = {}
    for name in ("moment", "text"):
        revision = protocol[f"{name}_revision"]
        source = Path(snapshot_download(repo_id=protocol[f"{name}_id"], revision=revision, local_files_only=not allow_downloads))
        if source.name != revision:
            raise ValueError("Snapshot não resolve para o commit congelado")
        target = artifacts / "encoders" / name
        shutil.copytree(source, target, symlinks=False)
        result[name] = {"model_id": protocol[f"{name}_id"], "revision": source.name, "path": str(target.relative_to(artifacts))}
    return result


def _contexts(out, universe):
    contexts = []
    with (out / "contexts.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                raise ValueError("Contexto vazio no arquivo preparado")
            context = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Contexto não finito")))
            _validate_context(context, universe)
            contexts.append(context)
    if not contexts or any(a["decision_date"] >= b["decision_date"] for a, b in zip(contexts, contexts[1:])):
        raise ValueError("Contextos duplicados, vazios ou fora de ordem")
    return contexts


def _training_rows(out, protocol, contexts):
    import pandas as pd
    calendar = pd.read_parquet(out / "prices.parquet", columns=[]).index
    if not isinstance(calendar, pd.DatetimeIndex) or calendar.tz is not None or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError("Calendário de preços inválido")
    sessions = [day.date().isoformat() for day in calendar]
    positions = {day: i for i, day in enumerate(sessions)}
    if len(positions) != len(calendar):
        raise ValueError("Mais de uma observação por pregão")
    by_date = {context["decision_date"]: context for context in contexts}
    schedule = _load_json(out / "schedule.json")
    decisions = schedule.get("decision_dates")
    if not isinstance(decisions, list) or not decisions or protocol["val_end"] >= min(decisions):
        raise ValueError("Validação deve terminar antes das decisões do experimento")
    rows, seen = [], set()
    with (out / "labels.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["date", "ticker", "target", "split"]:
            raise ValueError("Rótulos devem conter somente date,ticker,target,split")
        for row in reader:
            day, ticker, split = row["date"], row["ticker"], row["split"]
            target = float(row["target"])
            if day not in by_date or ticker not in protocol["universe"] or split not in ("train", "val") or not math.isfinite(target) or (day, ticker) in seen:
                raise ValueError("Rótulo duplicado, de teste ou incompatível com os contextos")
            index = positions.get(day, -1)
            boundary = protocol["train_end"] if split == "train" else protocol["val_end"]
            valid_split = day <= protocol["train_end"] if split == "train" else protocol["train_end"] < day <= protocol["val_end"]
            if index < 41 or index + 6 >= len(sessions) or sessions[index + 6] > boundary or not valid_split or by_date[day]["return_dates"] != sessions[index - 40:index + 1]:
                raise ValueError("Rótulo não purgado ou contexto fora do calendário causal")
            seen.add((day, ticker))
            rows.append({"date": day, "ticker": ticker, "target": target, "split": split, "label_end": sessions[index + 6]})
    if not rows or any(not any(row["split"] == split for row in rows) for split in ("train", "val")):
        raise ValueError("Treino e validação devem conter rótulos purgados")
    for day in {row["date"] for row in rows}:
        if {ticker for candidate, ticker in seen if candidate == day} != set(protocol["universe"]):
            raise ValueError("Rótulos exigem o universo completo por data")
    selected = [context for context in contexts if any((context["decision_date"], ticker) in seen for ticker in protocol["universe"])]
    for split in ("train", "val"):
        if not any(by_date[row["date"]]["assets"][row["ticker"]]["headlines"] for row in rows if row["split"] == split):
            raise ValueError("Treino e validação precisam de notícias; fallback numérico é proibido")
    return rows, selected


def _moment_window_rows(contexts, universe):
    unique, samples = {}, []
    for context in contexts:
        _validate_context(context, universe)
        for ticker in universe:
            keys = []
            for offset, window in enumerate(_window_values(context["assets"][ticker]["daily_returns"])):
                key = (ticker, context["return_dates"][31 + offset])
                if key in unique and unique[key] != window:
                    raise ValueError("Janelas MOMENT sobrepostas discordam nos retornos conhecidos")
                unique[key] = window
                keys.append(key)
            samples.append(keys)
    return unique, samples


def _encode(contexts, universe, artifacts, torch):
    import numpy as np
    from momentfm import MOMENTPipeline
    from sentence_transformers import SentenceTransformer
    from src.fusion.fast_demo_data import _moment_batch
    keys = [(context["decision_date"], ticker) for context in contexts for ticker in universe]
    unique_windows, sample_keys = _moment_window_rows(contexts, universe)
    window_keys = list(unique_windows)
    window_offsets = {key: index for index, key in enumerate(window_keys)}
    sample_indices = np.asarray([[window_offsets[key] for key in sample] for sample in sample_keys])
    moment_values = None
    with _offline():
        moment = MOMENTPipeline.from_pretrained(str(artifacts / "encoders" / "moment"), model_kwargs={"task_name": "embedding"}, local_files_only=True)
        moment.init()
        moment.to("cuda").eval()
        for parameter in moment.parameters():
            parameter.requires_grad_(False)
        with torch.inference_mode():
            for start in range(0, len(window_keys), 32):
                batch = window_keys[start:start + 32]
                returns = np.asarray([unique_windows[key] for key in batch], dtype=np.float32).reshape(-1)
                if not np.isfinite(returns).all():
                    raise ValueError("Retornos MOMENT não representáveis em float32")
                values, mask = _moment_batch(returns, np.arange(len(batch)) * 32 + 31, 32)
                output = moment(x_enc=torch.from_numpy(values).to("cuda"), input_mask=torch.from_numpy(mask).to("cuda")).embeddings
                encoded = output.detach().cpu().numpy().astype(np.float32, copy=False)
                if encoded.ndim != 2 or encoded.shape[0] != len(batch) or not np.isfinite(encoded).all():
                    raise ValueError("Embeddings MOMENT inválidos")
                if moment_values is None:
                    moment_values = np.empty((len(window_keys), encoded.shape[1]), dtype=np.float32)
                if encoded.shape[1] != moment_values.shape[1]:
                    raise ValueError("Dimensão MOMENT mudou entre lotes")
                moment_values[start:start + len(batch)] = encoded
        del moment
        torch.cuda.empty_cache()
        headline_rows = _headline_rows(contexts, universe)
        tokens = np.zeros((len(keys), 8, 385), dtype=np.float32)
        masks = np.zeros((len(keys), 8), dtype=bool)
        offsets = {key: i for i, key in enumerate(keys)}
        titles = list(dict.fromkeys(row[3] for row in headline_rows))
        title_offsets = {title: index for index, title in enumerate(titles)}
        title_embeddings = np.empty((len(titles), 384), dtype=np.float32)
        if titles:
            text = SentenceTransformer(str(artifacts / "encoders" / "text"), device="cuda")
            text.eval()
            for parameter in text.parameters():
                parameter.requires_grad_(False)
            with torch.inference_mode():
                for start in range(0, len(titles), 32):
                    batch = titles[start:start + 32]
                    encoded = np.asarray(text.encode(batch, batch_size=32, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
                    if encoded.shape != (len(batch), 384) or not np.isfinite(encoded).all():
                        raise ValueError("Embeddings MiniLM inválidos")
                    title_embeddings[start:start + len(batch)] = encoded
            del text
        for day, ticker, slot, title, age in headline_rows:
            index = offsets[(day, ticker)]
            tokens[index, slot, :384] = title_embeddings[title_offsets[title]]
            tokens[index, slot, 384] = age / 5
            masks[index, slot] = True
        torch.cuda.empty_cache()
    values = moment_values[sample_indices]
    vol = np.asarray([context["assets"][ticker]["past_vol"] for context in contexts for ticker in universe], dtype=np.float32)
    known = np.asarray([context["assets"][ticker]["daily_returns"][-1] for context in contexts for ticker in universe], dtype=np.float32)
    if not np.isfinite(values).all() or not np.isfinite(vol).all() or not np.isfinite(known).all():
        raise ValueError("Características não finitas após conversão numérica")
    return {"keys": keys, "mom": values, "vol": vol, "known": known, "events": tokens, "mask": masks}


def _dataset(features, rows, torch, *, empty_news=False):
    import numpy as np
    offsets = {key: i for i, key in enumerate(features["keys"])}
    indices = [offsets[(row["date"], row["ticker"])] for row in rows]
    events = features["events"][indices]
    mask = features["mask"][indices]
    if empty_news:
        events, mask = np.zeros_like(events), np.zeros_like(mask)
    return torch.utils.data.TensorDataset(torch.from_numpy(features["mom"][indices]), torch.from_numpy(features["vol"][indices]), torch.from_numpy(features["known"][indices]), torch.from_numpy(events), torch.from_numpy(mask), torch.tensor([row.get("target", 0.0) for row in rows], dtype=torch.float32))


def _same_baseline(attention, numeric, torch):
    expected, actual = numeric.state_dict(), attention.baseline.predictor.state_dict()
    if set(expected) != set(actual) or any(not torch.equal(expected[name], actual[name]) for name in expected):
        raise ValueError("A atenção alterou o checkpoint numérico congelado")
    if any(parameter.requires_grad for parameter in attention.baseline.parameters()):
        raise ValueError("Baseline da atenção não está congelado")


def _artifact_hashes(artifacts):
    return {str(path.relative_to(artifacts)): _file_hash(path) for path in sorted(artifacts.rglob("*")) if path.is_file()}


def _verify_training(out):
    seal = _relative_file(out, "training_manifest.sha256").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", seal) or _file_hash(out / "training_manifest.json") != seal:
        raise ValueError("Manifesto de treinamento alterado após o congelamento")
    protocol = _protocol(out)
    manifest = _load_json(out / "training_manifest.json")
    if not isinstance(manifest, dict) or manifest.get("status") != "completed" or manifest.get("protocol_sha256") != _file_hash(out / "protocol.json") or manifest.get("input_hashes") != protocol["input_hashes"] or manifest.get("code_hashes") != _source_hashes(protocol):
        raise ValueError("Treinamento incompleto ou protocolo/fontes alterados")
    artifacts = out / "train_artifacts"
    hashes = manifest.get("artifacts")
    _check_hashes(artifacts, hashes)
    if _artifact_hashes(artifacts) != hashes:
        raise ValueError("Arquivos do treinamento congelado foram adicionados ou alterados")
    required = {f"{arm}_{seed}.pt" for arm in ("numeric", "attention") for seed in _SEEDS} | {f"{arm}_{seed}_history.csv" for arm in ("numeric", "attention") for seed in _SEEDS} | {"trainval_predictions.json", "training_contexts.json", "labels_purged.json"}
    if not required.issubset(hashes) or manifest.get("seeds") != list(_SEEDS):
        raise ValueError("Artefatos de treinamento incompletos")
    expected = {name: {"model_id": protocol[f"{name}_id"], "revision": protocol[f"{name}_revision"], "path": f"encoders/{name}"} for name in ("moment", "text")}
    if manifest.get("encoder_revisions") != expected:
        raise ValueError("Revisões dos encoders foram alteradas")
    if manifest.get("runtime_versions") != _runtime_versions() or manifest.get("runtime_sha256") != _content_hash(manifest["runtime_versions"]):
        raise ValueError("Versões de execução diferem do treinamento congelado")
    if protocol["mode"] == "prospective":
        completed = datetime.fromisoformat(manifest["completed_at_utc"])
        cutoff = datetime.fromisoformat(protocol["first_decision_cutoff_utc"].replace("Z", "+00:00"))
        if completed.tzinfo is None or completed >= cutoff:
            raise ValueError("Treinamento prospectivo concluído após o prazo")
    return protocol, manifest


def fit_models(out_dir: Path, *, allow_downloads=False) -> dict:
    if type(allow_downloads) is not bool:
        raise ValueError("allow_downloads deve ser booleano")
    out = Path(out_dir)
    artifacts = out / "train_artifacts"
    if (out / "training_manifest.json").exists() or (out / "training_manifest.sha256").exists():
        raise FileExistsError("Tentativa de treinamento já registrada; repetição é proibida")
    artifacts.mkdir(mode=0o700)
    manifest = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(), "seeds": list(_SEEDS), "allow_downloads": allow_downloads, "artifacts": {}}
    try:
        _save_json(out / "training_manifest.json", manifest)
        protocol = _protocol(out)
        manifest.update(protocol_sha256=_file_hash(out / "protocol.json"), input_hashes=protocol["input_hashes"], code_hashes=_source_hashes(protocol))
        _save_json(out / "training_manifest.json", manifest)
        _deadline(protocol)
        contexts = _contexts(out, protocol["universe"])
        rows, selected = _training_rows(out, protocol, contexts)
        torch = _cuda()
        import numpy as np
        from src.fusion.event_experiment import _scores, _train
        from src.fusion.event_model import EventResidual
        from src.fusion.fast_residual_experiment import _SavedNumericBaseline
        from src.fusion.models import TSOnlyPredictor
        manifest["runtime_versions"] = _runtime_versions()
        manifest["runtime_sha256"] = _content_hash(manifest["runtime_versions"])
        manifest["cuda"] = {"torch_cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0))}
        manifest["encoder_revisions"] = _snapshots(artifacts, protocol, allow_downloads)
        _save_json(out / "training_manifest.json", manifest)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        features = _encode(selected, protocol["universe"], artifacts, torch)
        manifest["moment_dim"] = int(features["mom"].shape[2])
        manifest["feature_hashes"] = {name: hashlib.sha256(memoryview(np.ascontiguousarray(features[name])).cast("B")).hexdigest() for name in ("mom", "vol", "known", "events", "mask")}
        _save_json(artifacts / "training_contexts.json", [{"decision_date": context["decision_date"], "context_sha256": _content_hash(context)} for context in selected])
        _save_json(artifacts / "labels_purged.json", rows)
        splits = {split: [row for row in rows if row["split"] == split] for split in ("train", "val")}
        datasets = {split: _dataset(features, current, torch) for split, current in splits.items()}
        combined = _dataset(features, rows, torch)
        empty = _dataset(features, rows, torch, empty_news=True)
        predictions = {"rows": rows, "context_hashes": {context["decision_date"]: _content_hash(context) for context in selected}, "scores": {"numeric": {}, "attention": {}}}
        device = torch.device("cuda")
        for seed in _SEEDS:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            numeric = TSOnlyPredictor(d_ts=manifest["moment_dim"]).to(device)
            wrapped = _SavedNumericBaseline(numeric)
            history = _train(wrapped, datasets["train"], datasets["val"], device, epochs=8, patience=2)
            history.to_csv(artifacts / f"numeric_{seed}_history.csv", index=False)
            numeric_scores, masks = _scores(wrapped, combined, device)
            torch.save({"arm": "numeric", "seed": seed, "d_ts": manifest["moment_dim"], "protocol_sha256": manifest["protocol_sha256"], "state_dict": numeric.state_dict()}, artifacts / f"numeric_{seed}.pt")
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            attention = EventResidual(_SavedNumericBaseline(copy.deepcopy(numeric)), event_dim=385, max_residual=0.02).to(device)
            torch.nn.init.zeros_(attention.residual[-1].weight)
            torch.nn.init.zeros_(attention.residual[-1].bias)
            history = _train(attention, datasets["train"], datasets["val"], device, residual=True, epochs=8, patience=2)
            history.to_csv(artifacts / f"attention_{seed}_history.csv", index=False)
            _same_baseline(attention, numeric, torch)
            scores, current_mask = _scores(attention, combined, device, residual=True)
            fallback, _ = _scores(attention, empty, device, residual=True)
            if not np.array_equal(masks, current_mask) or not np.array_equal(numeric_scores, fallback) or not np.isfinite(scores).all() or not np.isfinite(numeric_scores).all():
                raise ValueError("Falha de alinhamento, escores ou fallback numérico exato")
            torch.save({"arm": "attention", "seed": seed, "d_ts": manifest["moment_dim"], "protocol_sha256": manifest["protocol_sha256"], "state_dict": attention.state_dict()}, artifacts / f"attention_{seed}.pt")
            predictions["scores"]["numeric"][str(seed)] = numeric_scores.tolist()
            predictions["scores"]["attention"][str(seed)] = scores.tolist()
            predictions["has_news"] = masks.tolist()
            del attention, wrapped, numeric
            torch.cuda.empty_cache()
        _save_json(artifacts / "trainval_predictions.json", predictions)
        _deadline(protocol)
        if _protocol(out) != protocol or _source_hashes(protocol) != manifest["code_hashes"] or _file_hash(out / "protocol.json") != manifest["protocol_sha256"] or _runtime_versions() != manifest["runtime_versions"]:
            raise ValueError("Protocolo, entradas, fontes ou ambiente mudaram durante o treinamento")
        manifest["artifacts"] = _artifact_hashes(artifacts)
        _deadline(protocol)
        manifest.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat(), manifest_path="training_manifest.json", artifacts_path="train_artifacts")
        _save_json(out / "training_manifest.json", manifest)
        with (out / "training_manifest.sha256").open("x", encoding="ascii") as stream:
            stream.write(_file_hash(out / "training_manifest.json") + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        _deadline(protocol)
        return manifest
    except BaseException as exc:
        manifest.update(status="failed", failed_at_utc=datetime.now(timezone.utc).isoformat(), error={"type": type(exc).__name__, "message": str(exc)}, artifacts=_artifact_hashes(artifacts))
        _save_json(out / "training_manifest.json", manifest)
        raise


def predict_rankings(out_dir: Path, contexts: list[dict], *, allow_downloads=False) -> list[dict]:
    if type(allow_downloads) is not bool or not isinstance(contexts, list) or not contexts:
        raise ValueError("Previsão exige contextos e opt-in booleano")
    out = Path(out_dir)
    protocol, manifest = _verify_training(out)
    universe = protocol["universe"]
    for context in contexts:
        _validate_context(context, universe)
    if len({context["decision_date"] for context in contexts}) != len(contexts):
        raise ValueError("Datas duplicadas na previsão pareada")
    initial_hashes = [_content_hash(context) for context in contexts]
    manifest_hash = _file_hash(out / "training_manifest.json")
    torch = _cuda()
    import numpy as np
    from src.fusion.event_experiment import _scores
    from src.fusion.event_model import EventResidual
    from src.fusion.fast_residual_experiment import _SavedNumericBaseline
    from src.fusion.models import TSOnlyPredictor
    artifacts = out / "train_artifacts"
    features = _encode(contexts, universe, artifacts, torch)
    if features["mom"].shape[2] != manifest["moment_dim"]:
        raise ValueError("Dimensão MOMENT difere do treinamento congelado")
    rows = [{"date": context["decision_date"], "ticker": ticker} for context in contexts for ticker in universe]
    dataset = _dataset(features, rows, torch)
    empty = _dataset(features, rows, torch, empty_news=True)
    results = [{"decision_date": context["decision_date"], "context_sha256": digest, "rankings": {"numeric": [], "attention": []}, "scores": {"numeric": {}, "attention": {}}} for context, digest in zip(contexts, initial_hashes)]
    device = torch.device("cuda")
    for seed in _SEEDS:
        checkpoints = {}
        for arm in ("numeric", "attention"):
            checkpoint = torch.load(artifacts / f"{arm}_{seed}.pt", map_location="cpu", weights_only=True)
            if checkpoint.get("arm") != arm or checkpoint.get("seed") != seed or checkpoint.get("d_ts") != manifest["moment_dim"] or checkpoint.get("protocol_sha256") != manifest["protocol_sha256"]:
                raise ValueError("Checkpoint não pertence ao treinamento congelado")
            checkpoints[arm] = checkpoint
        numeric = TSOnlyPredictor(d_ts=manifest["moment_dim"]).to(device)
        numeric.load_state_dict(checkpoints["numeric"]["state_dict"], strict=True)
        wrapped = _SavedNumericBaseline(numeric)
        attention = EventResidual(_SavedNumericBaseline(copy.deepcopy(numeric)), event_dim=385, max_residual=0.02).to(device)
        attention.load_state_dict(checkpoints["attention"]["state_dict"], strict=True)
        _same_baseline(attention, numeric, torch)
        numeric_scores, numeric_masks = _scores(wrapped, dataset, device)
        attention_scores, attention_masks = _scores(attention, dataset, device, residual=True)
        fallback, _ = _scores(attention, empty, device, residual=True)
        if not np.array_equal(numeric_masks, attention_masks) or not np.array_equal(numeric_scores, fallback) or not np.array_equal(attention_scores[~numeric_masks], numeric_scores[~numeric_masks]):
            raise ValueError("Baseline alterado ou fallback sem notícia não é exato")
        for index, result in enumerate(results):
            start = index * len(universe)
            for arm, values in (("numeric", numeric_scores), ("attention", attention_scores)):
                scores = {ticker: float(value) for ticker, value in zip(universe, values[start:start + len(universe)])}
                result["scores"][arm][str(seed)] = scores
                result["rankings"][arm].append(_ranking(scores, universe))
        del attention, wrapped, numeric
        torch.cuda.empty_cache()
    _verify_training(out)
    if _file_hash(out / "training_manifest.json") != manifest_hash or [_content_hash(context) for context in contexts] != initial_hashes:
        raise ValueError("Manifesto ou contextos mudaram durante a previsão")
    return results
