from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fusion import prospective_stats as st
from src.fusion import prospective_study_b3 as ps

DRAFT = ROOT / "config/prospective_study_b3.draft.json"
FROZEN = ROOT / "config/prospective_study_b3.json"
OUT = ROOT / "outputs/prospective_study_b3"


def api_key():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("OPENROUTER_API_KEY ausente")


def main():
    parser = argparse.ArgumentParser(description="Estudo prospectivo B3: notícias com LLM, IC por decisão, execução manual")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("draft", "freeze", "init", "capture-prices", "capture-news", "settle", "analyze", "power"):
        commands.add_parser(name)
    decide = commands.add_parser("decide")
    decide.add_argument("--date", required=True)
    args = parser.parse_args()
    if args.command == "draft":
        draft = ps.default_draft()
        DRAFT.write_text(json.dumps(draft, indent=1, ensure_ascii=False))
        result = {"draft": str(DRAFT), "universe": len(draft["universe"])}
    elif args.command == "freeze":
        frozen = ps.freeze(DRAFT, FROZEN, now=pd.Timestamp.now(tz="UTC"))
        result = {"frozen": str(FROZEN), "first_decision": frozen["decision_dates"][0], "decisions": len(frozen["decision_dates"])}
    elif args.command == "power":
        a = ps.default_draft()["analysis"]
        n = 104
        result = {"minimum_detectable_ic": st.minimum_detectable(n, a["assumed_ic_sd"], alpha=a["alpha_one_sided"], power=a["power"]),
                  "decisions_for_ic": {str(ic): st.required_decisions(ic, a["assumed_ic_sd"], alpha=a["alpha_one_sided"], power=a["power"])
                                       for ic in (0.02, 0.035, 0.05, 0.08)},
                  "power_at_planned": {str(ic): st.power_at(ic, n, a["assumed_ic_sd"], alpha=a["alpha_one_sided"]) for ic in (0.0175, 0.035, 0.05)}}
    else:
        study = ps.Study(OUT, FROZEN)
        if args.command == "init":
            result = study.init()
        elif args.command == "capture-prices":
            start = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=150)
            raw = ps.download_prices(study.universe, start, pd.Timestamp.now(tz="UTC").tz_localize(None))
            result = study.capture_prices(raw)
        elif args.command == "capture-news":
            result = study.capture_news(ps.fetch_google_news)
        elif args.command == "decide":
            from openai import OpenAI
            result = study.decide(args.date, lambda: OpenAI(base_url=ps.ENDPOINT, api_key=api_key()))
            result = {k: v for k, v in result.items() if k != "payload"} | {"arms": result["payload"]["arms"]}
        elif args.command == "settle":
            result = {"settled": study.settle()}
        else:
            result = study.analyze()
            (OUT / "analysis.json").write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps(result, ensure_ascii=False, default=float, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
