import fcntl
import importlib.metadata
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.fusion.backtest_metrics import daily_returns, portfolio_metrics
from src.fusion.llama_advanced_agent import weekly_decision_dates
from src.fusion.llama_agent_harness import canonical_json, content_hash, file_hash
from src.fusion.portfolio_execution import execute_portfolio, validate_prices


ROOT = Path(__file__).resolve().parents[2]
MODEL = "meta-llama/llama-3.3-70b-instruct"
PROVIDER = {"only": ["deepinfra"], "allow_fallbacks": False, "require_parameters": True}
SEEDS = [42, 43, 44]


def now():
    return datetime.now(timezone.utc)


def save_json(path, value):
    payload = (canonical_json(value) + "\n").encode()
    with Path(path).open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def experiment_lock(out):
    with (Path(out) / ".lock").open("a+") as stream:
        os.chmod(stream.name, 0o600)
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Outro processo está usando este experimento") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def load_protocol(out):
    out = Path(out)
    if file_hash(out / "protocol.json") != (out / "protocol.sha256").read_text().strip():
        raise ValueError("Manifesto do protocolo alterado")
    protocol = json.loads((out / "protocol.json").read_text())
    for relative, digest in protocol["input_hashes"].items():
        if file_hash(out / relative) != digest:
            raise ValueError("Entrada congelada alterada: " + relative)
    for relative, digest in protocol["code_hashes"].items():
        if file_hash(ROOT / relative) != digest:
            raise ValueError("Código congelado alterado: " + relative)
    return protocol


def aggregate_rankings(rankings, universe):
    if len(rankings) != 3 or len(universe) != len(set(universe)) or len(universe) < 4:
        raise ValueError("São necessários três rankings e ao menos quatro ativos únicos")
    points = dict.fromkeys(universe, 0)
    for ranking in rankings:
        if not isinstance(ranking, list) or any(not isinstance(value, str) for value in ranking) or len(ranking) != len(universe) or set(ranking) != set(universe):
            raise ValueError("Ranking deve ser uma permutação completa do universo")
        for position, ticker in enumerate(ranking):
            points[ticker] += len(universe) - position - 1
    return sorted(universe, key=lambda ticker: (-points[ticker], universe.index(ticker)))


def calendar_frame(path):
    frame = pd.read_csv(path, index_col="session", parse_dates=["session"])
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Calendário duplicado ou fora de ordem")
    for session, row in frame.iterrows():
        opened, closed = pd.Timestamp(row["open_at"]), pd.Timestamp(row["close_at"])
        if opened.tzinfo is None or closed.tzinfo is None or opened >= closed or closed.tz_convert("America/New_York").date() != session.date():
            raise ValueError("Sessão de bolsa com horários inválidos")
    return frame


def close_at(date, calendar=None):
    date = pd.Timestamp(date)
    if calendar is not None and date in calendar.index:
        return pd.Timestamp(calendar.loc[date, "close_at"]).tz_convert("UTC")
    return (date.tz_localize("America/New_York") + pd.Timedelta(hours=16)).tz_convert("UTC")


def news_records(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row.get("title"), str) or not row["title"].strip():
                raise ValueError("Título de notícia ausente")
            published = pd.Timestamp(row.get("published_at"))
            if pd.isna(published) or published.tzinfo is None:
                raise ValueError("published_at deve ter data e fuso")
            rows.append(row)
    return rows


def make_contexts(prices, news, policy, dates, calendar=None):
    if policy not in ("strict_first_seen", "retrospective_publication"):
        raise ValueError("Política de notícias inválida")
    tickers, sessions = list(prices), prices.index
    returns = prices.div(prices.shift()).sub(1.0)
    vol = np.sqrt(252 * np.log(prices).diff().pow(2).rolling(5, min_periods=5).mean())
    events = {ticker: [] for ticker in tickers}
    for row in news:
        if row.get("ticker") not in events:
            continue
        published = pd.Timestamp(row["published_at"]).tz_convert("UTC")
        effective = published
        if policy == "strict_first_seen":
            seen = pd.Timestamp(row.get("first_seen_at"))
            if pd.isna(seen) or seen.tzinfo is None:
                raise ValueError("first_seen_at verificável com fuso é obrigatório")
            effective = max(published, seen.tz_convert("UTC"))
        day = effective.tz_localize(None).normalize()
        position = int(sessions.searchsorted(day, side="right")) + 1
        if position < len(sessions):
            events[row["ticker"]].append((position, effective, row["title"].strip()))
    contexts = []
    for date in pd.DatetimeIndex(dates):
        j = sessions.get_loc(date)
        if not isinstance(j, (int, np.integer)) or j < 41:
            raise ValueError("Contexto exige 42 fechamentos conhecidos")
        assets = {}
        cutoff = close_at(date, calendar)
        for ticker in tickers:
            selected = sorted({(position, stamp, title) for position, stamp, title in events[ticker]
                               if j - 4 <= position <= j and stamp <= cutoff}, key=lambda item: (item[0], item[1], item[2]))[-8:]
            assets[ticker] = {"daily_returns": returns[ticker].iloc[j - 40:j + 1].tolist(),
                              "past_vol": float(vol.loc[date, ticker]),
                              "headlines": [{"title": title, "available_on": str(sessions[position].date()),
                                             "age_sessions": int(j - position)} for position, _, title in selected]}
        context = {"decision_date": str(date.date()), "universe": tickers, "horizon": 5,
                   "return_dates": [str(value.date()) for value in sessions[j - 40:j + 1]], "assets": assets}
        from src.fusion.paired_attention_training import _validate_context
        _validate_context(context, tickers)
        contexts.append(context)
    return contexts


def make_labels(prices, train_end, val_end):
    forward = prices.shift(-6).div(prices.shift(-1)).sub(1)
    excess = forward.sub(forward.mean(axis=1, skipna=False), axis=0)
    rows = []
    for j in range(41, len(prices) - 6):
        date = prices.index[j]
        split = "train" if date <= train_end else "val" if date <= val_end else None
        if split is None or prices.index[j + 6] > (train_end if split == "train" else val_end):
            continue
        for ticker in prices:
            rows.append({"date": str(date.date()), "ticker": ticker, "target": float(excess.loc[date, ticker]), "split": split})
    result = pd.DataFrame(rows, columns=["date", "ticker", "target", "split"])
    if result.empty or set(result["split"]) != {"train", "val"} or not np.isfinite(result["target"]).all():
        raise ValueError("Treino/validação insuficientes após a purga")
    return result


def prepare(prices_path, news_path, out_dir, *, mode="historical", news_policy="strict_first_seen",
            calendar_path=None, first_decision=None, decision_weeks=52, train_end=None, val_end=None,
            evaluation_end=None):
    prices = pd.read_parquet(prices_path)
    validate_prices(prices, list(prices))
    if len(prices) < 100 or len(prices.columns) < 4 or any(not isinstance(ticker, str) for ticker in prices):
        raise ValueError("Exige ao menos 100 sessões e quatro ativos")
    if mode not in ("historical", "prospective"):
        raise ValueError("Modo inválido")
    calendar = calendar_frame(calendar_path) if calendar_path else None
    news = news_records(news_path)
    train_end = pd.Timestamp(train_end or prices.index[int(len(prices) * .70) - 1])
    default_val_end = prices.index[int(len(prices) * .85) - 1] if mode == "historical" else prices.index[-1]
    val_end = pd.Timestamp(val_end or default_val_end)
    if train_end not in prices.index or val_end not in prices.index or not prices.index[41] < train_end < val_end:
        raise ValueError("Fronteiras de treino/validação inválidas")
    if mode == "historical":
        test_start = prices.index[prices.index.get_loc(val_end) + 1] if val_end < prices.index[-1] else None
        if test_start is None:
            raise ValueError("Sem teste posterior à validação")
        end = pd.Timestamp(evaluation_end or prices.index[-1])
        if end not in prices.index or end <= test_start:
            raise ValueError("Fim da avaliação inválido")
        decisions = weekly_decision_dates(prices.loc[:end], test_start, end)
        fills = [prices.index[prices.index.get_loc(date) + 1] for date in decisions]
        if prices.index.get_loc(end) - prices.index.get_loc(fills[0]) < 1:
            raise ValueError("Avaliação exige ao menos duas sessões após o primeiro preenchimento")
        evaluation_policy = news_policy
    else:
        if calendar is None or first_decision is None or isinstance(decision_weeks, bool) or decision_weeks < 2:
            raise ValueError("Prospectivo exige calendário, primeira decisão e ao menos duas semanas")
        if prices.index[-1] not in calendar.index:
            raise ValueError("Calendário deve incluir a última sessão de treino e toda a continuação")
        first = pd.Timestamp(first_decision)
        if first not in calendar.index or first <= prices.index[-1] or now() >= close_at(first, calendar).to_pydatetime():
            raise ValueError("A primeira decisão deve estar no futuro e após o treino")
        if close_at(prices.index[-1], calendar).to_pydatetime() > now():
            raise ValueError("O painel de treino contém fechamento ainda não observado")
        last = first + pd.Timedelta(weeks=decision_weeks - 1)
        decisions = weekly_decision_dates(pd.DataFrame(index=calendar.index), first, last)
        if len(decisions) != decision_weeks or decisions[0] != first:
            raise ValueError("Calendário não cobre exatamente as semanas solicitadas")
        fills = [calendar.index[calendar.index.get_loc(date) + 1] for date in decisions]
        final_week = decisions[-1].to_period("W-FRI") + 1
        candidates = calendar.index[calendar.index.to_period("W-FRI") == final_week]
        if not len(candidates):
            raise ValueError("Calendário sem semana final de avaliação")
        end = pd.Timestamp(evaluation_end or candidates[-1])
        if end not in calendar.index or end < fills[-1]:
            raise ValueError("Fim prospectivo não cobre a última execução")
        evaluation_policy = "strict_first_seen"
    contexts = make_contexts(prices, news, news_policy, prices.index[41:], calendar)
    labels = make_labels(prices, train_end, val_end)
    lookup = {row["decision_date"]: row for row in contexts}
    for split in ("train", "val"):
        sample_dates = labels.loc[labels["split"] == split, "date"].unique()
        if not any(asset["headlines"] for date in sample_dates for asset in lookup[date]["assets"].values()):
            raise ValueError("Sem notícia elegível em " + split + "; não haverá fallback. Para diagnóstico histórico, autorize explicitamente retrospective_publication.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    prices.to_parquet(out / "prices.parquet")
    labels.to_csv(out / "labels.csv", index=False)
    (out / "contexts.jsonl").write_text("".join(canonical_json(row) + "\n" for row in contexts), encoding="utf-8")
    (out / "news.jsonl").write_text("".join(canonical_json(row) + "\n" for row in news), encoding="utf-8")
    if calendar is not None:
        calendar.to_csv(out / "calendar.csv", index_label="session")
    schedule = {"decision_dates": [str(date.date()) for date in decisions],
                "execution_dates": [str(date.date()) for date in fills], "evaluation_end": str(end.date())}
    save_json(out / "schedule.json", schedule)
    source_files = ["src/fusion/paired_attention_experiment.py", "src/fusion/paired_attention_training.py",
                    "src/fusion/paired_rank_llm.py", "scripts/run_paired_attention.py",
                    "src/fusion/fast_demo_data.py", "src/fusion/fast_residual_experiment.py", "src/fusion/models.py",
                    "src/fusion/event_model.py", "src/fusion/event_experiment.py", "src/fusion/architecture_bc_experiment.py",
                    "src/fusion/portfolio_execution.py", "src/fusion/backtest_metrics.py", "src/fusion/llama_agent_harness.py",
                    "src/fusion/llama_tool_agent.py", "src/fusion/llama_advanced_agent.py", "scripts/advisor_benchmark.py"]
    source_files = sorted(set(source_files) | {str(path.relative_to(ROOT)) for path in (ROOT / "src/fusion").glob("*.py")} | {"src/backtest/visualization.py"})
    protocol = {"version": "paired-rank-v1", "mode": mode, "frozen_at_utc": now().isoformat(),
                "universe": list(prices), "seeds": SEEDS, "window": 32, "seq_len": 10, "horizon": 5,
                "max_events": 8, "event_dim": 385, "epochs": 8, "patience": 2, "max_residual": .02,
                "moment_id": "AutonLab/MOMENT-1-small", "moment_revision": "411e288267f82cce86296dbe4d6c8bc533cc162f",
                "text_id": "sentence-transformers/all-MiniLM-L6-v2", "text_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                "model": MODEL, "provider": PROVIDER, "temperature": 0, "max_tokens": 2048,
                "train_end": str(train_end.date()), "val_end": str(val_end.date()),
                "first_decision_cutoff_utc": close_at(decisions[0], calendar).isoformat(),
                "training_news_policy": news_policy, "evaluation_news_policy": evaluation_policy,
                "cost_bps": 10.0, "allocation": "Borda3 -> Top4 equal-weight; basket-change only; no cash veto; initial cash=1",
                "decision_information": "41 known returns per asset + same latest 8 titles/ages; no portfolio state or future targets",
                "primary_contrast": "llama minus attention net daily mean; HAC5 two-sided 95%; positive cumulative difference and lower bound >0",
                "secondary": "numeric ensemble, momentum20 Top4, buy_hold; HAC20/bootstrap20 descriptive; no historical selection correction",
                "confirmation_requires": "prospective mode, all scheduled paired decisions, fixed evaluation end; no extension or retrospective backfill",
                "sources": {"prices": file_hash(prices_path), "news": file_hash(news_path)},
                "input_hashes": {path.name: file_hash(path) for path in out.iterdir() if path.is_file()},
                "code_hashes": {relative: file_hash(ROOT / relative) for relative in source_files},
                "runtime": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "torch", "momentfm", "sentence-transformers", "transformers", "openai")},
                "limitations": ["Historical data/universe previously inspected; historical mode never confirmatory",
                                "Historical text availability assumptions and pretrained model memory not certified",
                                "Equal source information does not equal identical representations, pretrained knowledge or compute",
                                "New Llama ranking committee, not unchanged original consensus; frozen prospective protocol untouched"]}
    save_json(out / "protocol.json", protocol)
    (out / "protocol.sha256").write_text(file_hash(out / "protocol.json") + "\n")
    return {"status": "prepared_not_executed", "mode": mode, "decisions": len(decisions), "directory": str(out), "protocol_sha256": file_hash(out / "protocol.json")}


def prospective_window(out, protocol, date):
    calendar = calendar_frame(Path(out) / "calendar.csv")
    schedule = json.loads((Path(out) / "schedule.json").read_text())
    position = schedule["decision_dates"].index(date)
    opened = close_at(date, calendar) + pd.Timedelta(minutes=30)
    fill = pd.Timestamp(schedule["execution_dates"][position])
    deadline = fill.tz_localize("America/New_York") + pd.Timedelta(hours=9)
    stamp = pd.Timestamp(now())
    if not opened <= stamp < deadline:
        raise ValueError("Fora da janela prospectiva: fechamento+30min até 09:00 NY da próxima sessão; sem backfill")
    return deadline


def evaluation_prices(out, protocol, prices_path=None):
    original = pd.read_parquet(Path(out) / "prices.parquet")
    if protocol["mode"] == "historical":
        if prices_path is not None:
            raise ValueError("Histórico usa somente o painel congelado")
        return original
    if prices_path is None:
        raise ValueError("Prospectivo exige snapshot local de preços completo até a sessão observada")
    prices = pd.read_parquet(prices_path)
    validate_prices(prices, protocol["universe"])
    if list(prices) != protocol["universe"] or not prices.index[:len(original)].equals(original.index):
        raise ValueError("Snapshot não preserva o prefixo congelado")
    if not np.array_equal(prices.iloc[:len(original)].to_numpy(), original.to_numpy()):
        raise ValueError("Snapshot revisou preços congelados; interrompa e documente emenda")
    calendar = calendar_frame(Path(out) / "calendar.csv")
    expected = calendar.index[(calendar.index > original.index[-1]) & (calendar.index <= prices.index[-1])]
    if not prices.index[len(original):].equals(expected):
        raise ValueError("Snapshot com sessões adicionais, ausentes ou fora do calendário")
    if close_at(prices.index[-1], calendar).to_pydatetime() > now():
        raise ValueError("Snapshot contém fechamento futuro")
    for previous in sorted((Path(out) / "forecasts").glob("*/prices.parquet")) if (Path(out) / "forecasts").exists() else []:
        observed = pd.read_parquet(previous)
        if not prices.reindex(observed.index).equals(observed):
            raise ValueError("Snapshot revisou preços já usados em decisão")
    return prices


def llm_manifest(out, protocol):
    training = Path(out) / "training_manifest.json"
    if not training.exists() or json.loads(training.read_text())["status"] != "completed":
        raise ValueError("Treino completo e congelado é obrigatório")
    if file_hash(training) != (Path(out) / "training_manifest.sha256").read_text().strip():
        raise ValueError("Manifesto de treino alterado")
    return {"protocol_sha256": file_hash(Path(out) / "protocol.json"), "training_manifest_sha256": file_hash(training),
            "model": protocol["model"], "provider": protocol["provider"], "temperature": 0, "max_tokens": 2048}


def load_forecast(out, date):
    out = Path(out)
    destination = out / "forecasts" / date
    context = json.loads((destination / "context.json").read_text())
    result = json.loads((destination / "result.json").read_text())
    receipt = json.loads((destination / "receipt.json").read_text())
    expected = {"context.json": file_hash(destination / "context.json"), "result.json": file_hash(destination / "result.json"),
                "prices.parquet": file_hash(destination / "prices.parquet"),
                "protocol.json": file_hash(out / "protocol.json"), "training_manifest.json": file_hash(out / "training_manifest.json")}
    if receipt["hashes"] != expected or result["decision_date"] != date or result["context_sha256"] != content_hash(context):
        raise ValueError("Previsões ou contexto alterados após a inferência")
    protocol = json.loads((out / "protocol.json").read_text())
    from src.fusion.paired_attention_training import _ranking, _validate_context
    _validate_context(context, protocol["universe"])
    for arm in ("attention", "numeric"):
        scores = result["scores"][arm]
        if set(scores) != {str(seed) for seed in SEEDS}:
            raise ValueError("Previsões não preservam as três sementes fixadas")
        if result["rankings"][arm] != [_ranking(scores[str(seed)], protocol["universe"]) for seed in SEEDS]:
            raise ValueError("Rankings divergem dos scores por ativo/semente")
    return context, result


def forecast(out_dir, *, date=None, prices_path=None, news_path=None, allow_downloads=False):
    out = Path(out_dir)
    with experiment_lock(out):
        protocol = load_protocol(out)
        schedule = json.loads((out / "schedule.json").read_text())
        dates = [date] if date else schedule["decision_dates"]
        if protocol["mode"] == "prospective" and (date is None or news_path is None):
            raise ValueError("Prospectivo exige --date e snapshot --news; sem previsão retroativa")
        if any(value not in schedule["decision_dates"] for value in dates):
            raise ValueError("Data fora do calendário congelado")
        prices = evaluation_prices(out, protocol, prices_path)
        if protocol["mode"] == "historical":
            if news_path is not None:
                raise ValueError("Notícias históricas são as congeladas")
            contexts = {row["decision_date"]: row for row in map(json.loads, (out / "contexts.jsonl").read_text().splitlines())}
        else:
            prospective_window(out, protocol, date)
            if pd.Timestamp(date) != prices.index[-1]:
                raise ValueError("Snapshot deve terminar exatamente no fechamento da decisão")
            contexts = {row["decision_date"]: row for row in make_contexts(prices, news_records(news_path), "strict_first_seen", dates, calendar_frame(out / "calendar.csv"))}
        llm_manifest(out, protocol)
        from src.fusion.paired_attention_training import predict_rankings
        pending = []
        for value in dates:
            destination = out / "forecasts" / value
            if destination.exists():
                if not (destination / "receipt.json").exists():
                    raise ValueError("Previsão anterior incompleta; revisão manual necessária")
                context, saved = load_forecast(out, value)
                if saved["context_sha256"] != content_hash(contexts[value]):
                    raise ValueError("Contexto diverge da previsão salva")
                continue
            destination.mkdir(parents=True, mode=0o700)
            save_json(destination / "context.json", contexts[value])
            prices.loc[:value].to_parquet(destination / "prices.parquet")
            pending.append(value)
        predictions = predict_rankings(out, [contexts[value] for value in pending], allow_downloads=allow_downloads) if pending else []
        if len(predictions) != len(pending) or [row["decision_date"] for row in predictions] != pending:
            raise ValueError("Previsões não cobrem exatamente as datas solicitadas")
        for value, prediction in zip(pending, predictions):
            destination = out / "forecasts" / value
            if prediction["context_sha256"] != content_hash(contexts[value]):
                raise ValueError("Previsão não corresponde ao contexto")
            for name in ("numeric", "attention"):
                aggregate_rankings(prediction["rankings"][name], protocol["universe"])
            if protocol["mode"] == "prospective":
                prospective_window(out, protocol, value)
            save_json(destination / "result.json", prediction)
            save_json(destination / "receipt.json", {"created_at_utc": now().isoformat(),
                      "hashes": {"context.json": file_hash(destination / "context.json"), "result.json": file_hash(destination / "result.json"),
                                 "prices.parquet": file_hash(destination / "prices.parquet"), "protocol.json": file_hash(out / "protocol.json"),
                                 "training_manifest.json": file_hash(out / "training_manifest.json")}})
        return {"status": "forecasted", "dates": dates, "hosted_calls": 0}


def llm_rankings(out_dir, *, date=None, allow_api=False, max_new_calls=0):
    out = Path(out_dir)
    with experiment_lock(out):
        protocol = load_protocol(out)
        schedule = json.loads((out / "schedule.json").read_text())
        dates = [date] if date else schedule["decision_dates"]
        if any(value not in schedule["decision_dates"] for value in dates):
            raise ValueError("Data fora do calendário congelado")
        if protocol["mode"] == "prospective" and date is None:
            raise ValueError("Prospectivo exige uma --date explícita")
        from src.fusion.paired_rank_llm import PairedRankHarness
        manifest = llm_manifest(out, protocol)
        with PairedRankHarness(out / "llm", manifest, allow_api=allow_api, max_new_calls=max_new_calls) as harness:
            for value in dates:
                destination = out / "forecasts" / value
                context, prediction = load_forecast(out, value)
                complete = destination / "llm_completion.json"
                if complete.exists():
                    saved = json.loads(complete.read_text())
                    result = harness.rank(context)
                    if saved["result"] != result:
                        raise ValueError("Resultado LLM salvo diverge do cache auditado")
                    continue
                if protocol["mode"] == "prospective":
                    prospective_window(out, protocol, value)
                result = harness.rank(context)
                aggregate_rankings(result["rankings"], protocol["universe"])
                stamp = now().isoformat()
                if protocol["mode"] == "prospective":
                    prospective_window(out, protocol, value)
                save_json(complete, {"completed_at_utc": stamp, "result": result})
            return harness.receipt()


def report(out_dir, *, prices_path=None):
    out = Path(out_dir)
    with experiment_lock(out):
        protocol = load_protocol(out)
        prices = evaluation_prices(out, protocol, prices_path)
        schedule = json.loads((out / "schedule.json").read_text())
        end = min(pd.Timestamp(schedule["evaluation_end"]), prices.index[-1])
        observed_end = end
        states, accepted = [], []
        prefix = True
        for date, fill in zip(schedule["decision_dates"], schedule["execution_dates"]):
            destination = out / "forecasts" / date
            done = (destination / "receipt.json").exists() and (destination / "llm_completion.json").exists()
            status = "accepted" if done else "pending" if pd.Timestamp(date) > observed_end else "incomplete"
            states.append({"date": date, "execution_date": fill, "status": status})
            if status == "accepted" and prefix and pd.Timestamp(fill) <= end:
                accepted.append(date)
            elif status != "accepted":
                if prefix and status == "incomplete":
                    end = min(end, pd.Timestamp(date))
                prefix = False
        if protocol["mode"] == "historical" and len(accepted) != len(schedule["decision_dates"]):
            raise ValueError("Histórico incompleto: não serão descartadas semanas falhas nem publicados resultados parciais como teste completo")
        if not accepted:
            return {"status": "not_started_or_incomplete", "coverage": states, "metrics": None}
        prices = prices.loc[:end]
        first_fill = prices.index[prices.index.get_loc(pd.Timestamp(accepted[0])) + 1]
        if len(prices.loc[first_fill:]) < 2:
            return {"status": "awaiting_marks", "coverage": states, "metrics": None}
        rankings = {name: {} for name in ("attention", "llama", "numeric", "momentum")}
        from src.fusion.paired_rank_llm import PairedRankHarness
        with PairedRankHarness(out / "llm", llm_manifest(out, protocol)) as harness:
            for date in accepted:
                context, forecasted = load_forecast(out, date)
                completion = json.loads((out / "forecasts" / date / "llm_completion.json").read_text())
                if harness.rank(context) != completion["result"]:
                    raise ValueError("Resposta LLM diverge da auditoria bruta")
            api_receipt = harness.receipt()
        for date in accepted:
            destination = out / "forecasts" / date
            context, forecasted = load_forecast(out, date)
            completion = json.loads((destination / "llm_completion.json").read_text())
            expected = content_hash(context)
            if forecasted["context_sha256"] != expected or completion["result"]["context_sha256"] != expected:
                raise ValueError("Braços não usaram o mesmo contexto")
            for arm in ("attention", "numeric"):
                rankings[arm][pd.Timestamp(date)] = aggregate_rankings(forecasted["rankings"][arm], protocol["universe"])
            rankings["llama"][pd.Timestamp(date)] = aggregate_rankings(completion["result"]["rankings"], protocol["universe"])
            momentum = {ticker: float(np.prod(1 + np.asarray(context["assets"][ticker]["daily_returns"][-20:])) - 1)
                        for ticker in protocol["universe"]}
            rankings["momentum"][pd.Timestamp(date)] = sorted(protocol["universe"], key=lambda ticker: (-momentum[ticker], protocol["universe"].index(ticker)))
        from scripts.advisor_benchmark import clean_json, plot_curves, verify_accounting
        curves, metrics, audits = {}, {}, {}
        results = {}
        dates = list(pd.DatetimeIndex(accepted))
        for arm, targets in rankings.items():
            def actions(date, held, known, targets=targets):
                chosen = targets[date][:4]
                return {ticker: "BUY" if ticker in chosen else "SELL" for ticker in protocol["universe"]}
            results[arm] = execute_portfolio(prices, protocol["universe"], dates, actions, cost_bps=10.0, rebalance="on_change")
        results["buy_hold"] = execute_portfolio(prices, protocol["universe"], dates[:1],
                                                lambda date, held, known: dict.fromkeys(protocol["universe"], "BUY"), cost_bps=10.0, rebalance="on_change")
        for arm, result in results.items():
            curves[arm] = result["series"]["net"]
            if not curves[arm].index.equals(results["buy_hold"]["series"].index) or not np.isclose(curves[arm].iloc[0], 1 / 1.001, atol=1e-12):
                raise ValueError("Braços com calendário ou capital inicial divergentes")
            metrics[arm] = portfolio_metrics(curves[arm], results["buy_hold"]["series"]["net"])
            audits[arm] = verify_accounting(result, prices, 10.0)
        from src.fusion.architecture_bc_experiment import paired_inference
        delta = daily_returns(curves["llama"]) - daily_returns(curves["attention"])
        if len(delta) < 21:
            inference = None
        else:
            inference = {"primary_hac5": paired_inference(delta.to_numpy()), "sensitivity_hac20": paired_inference(delta.to_numpy(), lag=20)}
        completed = len(accepted) == len(schedule["decision_dates"]) and end == pd.Timestamp(schedule["evaluation_end"])
        status = "completed_exploratory" if completed and protocol["mode"] == "historical" else "completed_prospective" if completed else "incomplete" if any(row["status"] == "incomplete" for row in states) else "in_progress"
        verdict = None
        if completed and inference is not None:
            verdict = bool(curves["llama"].iloc[-1] > curves["attention"].iloc[-1] and inference["primary_hac5"]["hac_ci95_low"] > 0)
        receipt = {"status": status, "coverage": states, "accepted_decisions": len(accepted), "planned_decisions": len(states),
                   "first_valuation": str(delta.index[0].date()), "last_valuation": str(delta.index[-1].date()),
                   "metrics": metrics, "paired_llama_minus_attention": inference,
                   "positive_primary_criterion": verdict,
                   "interpretation": "Historical results exploratory; no significance claim from point estimates; no selection correction",
                   "protocol_sha256": file_hash(out / "protocol.json"), "ledger_audits": audits,
                   "api_usage_separate_from_equity": api_receipt}
        destination = out / "reports" / now().strftime("%Y%m%dT%H%M%S%fZ")
        destination.mkdir(parents=True)
        for arm, result in results.items():
            result["series"].to_csv(destination / f"{arm}_daily.csv")
            save_json(destination / f"{arm}_fills.json", clean_json(result["ledger"]))
        pd.DataFrame(curves).to_csv(destination / "equity.csv")
        pd.DataFrame(metrics).T.to_csv(destination / "metrics.csv")
        save_json(destination / "report.json", clean_json(receipt))
        plot_curves(destination / "equity.png", curves, "Atenção versus Llama · entradas, rankings e execução pareados")
        return {"status": status, "report": str(destination), "positive_primary_criterion": verdict}
