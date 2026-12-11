import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fusion.paired_attention_experiment import experiment_lock, forecast, llm_rankings, load_protocol, prepare, report


def main():
    parser = argparse.ArgumentParser(description="Atenção versus Llama: entradas, rankings e execução pareados")
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("prepare")
    freeze.add_argument("--prices", required=True, type=Path)
    freeze.add_argument("--news", required=True, type=Path)
    freeze.add_argument("--out-dir", required=True, type=Path)
    freeze.add_argument("--mode", choices=("historical", "prospective"), default="historical")
    freeze.add_argument("--news-policy", choices=("strict_first_seen", "retrospective_publication"), default="strict_first_seen")
    freeze.add_argument("--calendar", type=Path)
    freeze.add_argument("--first-decision")
    freeze.add_argument("--decision-weeks", type=int, default=52)
    freeze.add_argument("--train-end")
    freeze.add_argument("--val-end")
    freeze.add_argument("--evaluation-end")
    train = sub.add_parser("train")
    train.add_argument("--out-dir", required=True, type=Path)
    train.add_argument("--allow-downloads", action="store_true")
    predict = sub.add_parser("forecast")
    predict.add_argument("--out-dir", required=True, type=Path)
    predict.add_argument("--date")
    predict.add_argument("--prices", type=Path)
    predict.add_argument("--news", type=Path)
    predict.add_argument("--allow-downloads", action="store_true")
    hosted = sub.add_parser("llm")
    hosted.add_argument("--out-dir", required=True, type=Path)
    hosted.add_argument("--date")
    hosted.add_argument("--allow-api", action="store_true")
    hosted.add_argument("--max-new-calls", type=int, default=0)
    evaluate = sub.add_parser("report")
    evaluate.add_argument("--out-dir", required=True, type=Path)
    evaluate.add_argument("--prices", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.prices, args.news, args.out_dir, mode=args.mode, news_policy=args.news_policy,
                         calendar_path=args.calendar, first_decision=args.first_decision,
                         decision_weeks=args.decision_weeks, train_end=args.train_end, val_end=args.val_end,
                         evaluation_end=args.evaluation_end)
    elif args.command == "train":
        from src.fusion.paired_attention_training import fit_models
        with experiment_lock(args.out_dir):
            load_protocol(args.out_dir)
            result = fit_models(args.out_dir, allow_downloads=args.allow_downloads)
    elif args.command == "forecast":
        result = forecast(args.out_dir, date=args.date, prices_path=args.prices, news_path=args.news,
                          allow_downloads=args.allow_downloads)
    elif args.command == "llm":
        result = llm_rankings(args.out_dir, date=args.date, allow_api=args.allow_api, max_new_calls=args.max_new_calls)
    else:
        result = report(args.out_dir, prices_path=args.prices)
    sys.stdout.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
