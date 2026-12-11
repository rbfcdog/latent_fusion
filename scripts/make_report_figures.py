import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.fusion import prospective_stats as st

BG, PANEL = "#0d0d1a", "#1a1a2e"
GOLD, GREEN, RED, CYAN, WHITE, PURPLE, ORANGE, BLUE = "#D4A843", "#00E676", "#FF1744", "#18FFFF", "#AAAAAA", "#CE93D8", "#FF9800", "#42A5F5"
IMAGES = Path("latex/images")
V3 = Path("outputs/paired_attention_llama_v3_20261211")
GPT = Path("outputs/gpt4omini_news_test_20261211")
BT = Path("outputs/backtest_novos_ativos_20261211")


def canvas(title, xlabel, ylabel, size=(11, 6.5)):
    fig, ax = plt.subplots(figsize=size, facecolor=BG)
    ax.set_facecolor(PANEL)
    ax.set_title(title, color="white", fontsize=16)
    ax.set_xlabel(xlabel, color="white", fontsize=14)
    ax.set_ylabel(ylabel, color="white", fontsize=14)
    ax.tick_params(colors="white", labelsize=12)
    ax.grid(alpha=0.12)
    for spine in ax.spines.values():
        spine.set_color(WHITE)
    return fig, ax


def legend(ax, **kw):
    leg = ax.legend(fontsize=14, facecolor=PANEL, edgecolor=WHITE, **kw)
    for text in leg.get_texts():
        text.set_color("white")


def save(fig, name):
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(IMAGES / name, dpi=300, facecolor=BG, edgecolor="none")
    plt.close(fig)


def equity():
    eq = pd.read_csv(V3 / "equity.csv", index_col=0, parse_dates=True)
    gpt = pd.read_csv(GPT / "equity.csv", index_col=0, parse_dates=True)
    fig, ax = canvas("Curvas de equity líquidas (15/06 a 20/10/2026)", "Sessão", "Patrimônio (base 1)")
    for col, color, label in (("buy_hold", WHITE, "Comprar e manter"), ("llama", GOLD, "Llama 3.3"),
                              ("attention", RED, "Atenção"), ("numeric", CYAN, "Numérico"), ("momentum", PURPLE, "Momentum 20")):
        ax.plot(eq.index, eq[col], color=color, lw=2.2 if col == "buy_hold" else 1.6, ls="--" if col == "buy_hold" else "-", label=label)
    ax.plot(gpt.index, gpt["gpt4omini_news"], color=GREEN, lw=2.2, label="gpt-4o-mini (news)")
    ax.axhline(1.0, color=WHITE, ls="--", alpha=0.2)
    legend(ax, loc="upper left")
    save(fig, "equity_v3_gpt.png")


def excess_bars():
    data = json.loads((GPT / "validade_estatistica.json").read_text())
    arms = ["gpt4omini_news", "llama", "momentum", "numeric", "attention"]
    labels = ["gpt-4o-mini (news)", "Llama 3.3", "Momentum 20", "Numérico", "Atenção"]
    values = [data[a]["excesso_top4_medio_pct_5d"] for a in arms]
    fig, ax = canvas("Excesso Top-4 médio por semana versus sorteio", "Excesso médio (% em 5 pregões)", "")
    ax.barh(labels[::-1], values[::-1], color=[GREEN if v > 0 else RED for v in values[::-1]])
    ax.axvline(data["efeito_minimo_detectavel_pct_5d_(p<0.05)"], color=ORANGE, ls="--", label="Menor efeito detectável (p<0,05)")
    ax.axvline(0, color=WHITE, alpha=0.4)
    for i, a in enumerate(arms[::-1]):
        ax.text(max(values[::-1][i], 0) + 0.02, i, f"p={data[a]['p_unilateral_permutacao']:.2f}", color="white", va="center", fontsize=12)
    legend(ax, loc="lower right")
    save(fig, "excesso_top4_permutacao.png")


def power():
    sd, alpha, n = 0.11, 0.0125, 104
    grid = np.linspace(0.0, 0.08, 200)
    fig, ax = canvas("Poder do teste primário com 104 decisões", "IC verdadeiro", "Poder (nível unilateral 0,0125)")
    ax.plot(grid, [st.power_at(e, n, sd, alpha=alpha) for e in grid], color=GOLD, lw=2.5, label="104 decisões (2 anos)")
    ax.plot(grid, [st.power_at(e, 52, sd, alpha=alpha) for e in grid], color=CYAN, lw=2.0, label="52 decisões (1 ano)")
    ax.axhline(0.8, color=WHITE, ls="--", alpha=0.3)
    ax.axvline(0.035, color=GREEN, ls="--", alpha=0.6, label="IC do desenvolvimento (0,035)")
    ax.axvline(0.0175, color=RED, ls="--", alpha=0.6, label="Metade (0,0175)")
    legend(ax, loc="lower right")
    save(fig, "poder_prospectivo.png")


def backtest():
    if not (BT / "result.json").exists():
        return
    frame = pd.read_csv(BT / "per_decision.csv", parse_dates=["date"])
    n = np.arange(1, len(frame) + 1)
    fig, ax = canvas("IC médio acumulado nos 78 ativos novos", "Data da decisão", "IC de Spearman médio")
    for col, color, label in (("ic_gpt", GREEN, "gpt-4o-mini (news)"), ("ic_mom", PURPLE, "Momentum 20"), ("ic_placebo", WHITE, "Placebo aleatório")):
        ax.plot(frame["date"], frame[col].cumsum().values / n, color=color, lw=2.2, label=label)
    band = 2 * 0.11 / np.sqrt(n)
    ax.fill_between(frame["date"], -band, band, color=WHITE, alpha=0.12, label="±2 erros-padrão sob H0")
    ax.axhline(0, color=WHITE, ls="--", alpha=0.3)
    ax.set_ylim(-0.1, 0.1)
    legend(ax, loc="upper right")
    save(fig, "ic_acumulado_78.png")
    result = json.loads((BT / "result.json").read_text())
    years = result["ic_by_year"]
    fig, ax = canvas("IC médio por ano nos 78 ativos novos", "Ano", "IC de Spearman médio")
    ax.bar(list(years), [v["mean_ic"] for v in years.values()], color=[GREEN if v["mean_ic"] > 0 else RED for v in years.values()])
    ax.axhline(0, color=WHITE, alpha=0.4)
    for i, v in enumerate(years.values()):
        ax.text(i, v["mean_ic"], f"n={v['n']}", color="white", ha="center", va="bottom", fontsize=12)
    save(fig, "ic_por_ano_78.png")


def replication():
    if not (BT / "result.json").exists():
        return
    result = json.loads((BT / "result.json").read_text())
    pooled = json.loads(Path("outputs/backtest_b3_20261211/pooled_markets.json").read_text())
    new = result["H1"]
    rows = [("16 ativos (desenv.)\ngpt-4o-mini\nselecionado", 0.035, 0.035 / 1.34, GOLD),
            ("16 ativos (desenv.)\nLlama 3.3", -0.015, 0.015 / 0.52, WHITE),
            ("78 ações dos EUA\nnovas\ngpt-4o-mini", new["mean_ic"], new["nw"]["se"], CYAN),
            ("44 ações da B3\ngpt-4o-mini", pooled["b3"]["mean_ic"], pooled["b3"]["se_nw"], GREEN),
            ("EUA novas e B3\njuntas", pooled["pooled_equal_weight"]["mean_ic"], pooled["pooled_equal_weight"]["se_nw"], PURPLE)]
    fig, ax = canvas("O sinal do desenvolvimento não replicou em ativos novos nem na B3", "", "IC de Spearman médio (IC95%)", size=(12, 6.5))
    for i, (label, mean, se, color) in enumerate(rows):
        ax.bar(i, mean, color=color, width=0.55, yerr=1.96 * se, ecolor="white", capsize=8)
        ax.text(i, mean + (1.96 * se + 0.004) * (1 if mean >= 0 else -1), f"{mean:+.3f}".replace(".", ","), color="white", ha="center",
                va="bottom" if mean >= 0 else "top", fontsize=14)
    ax.set_ylim(-0.1, 0.11)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], color="white", fontsize=12)
    ax.axhline(0, color=WHITE, ls="--", alpha=0.4)
    save(fig, "replicacao_ic.png")


if __name__ == "__main__":
    equity()
    excess_bars()
    power()
    backtest()
    replication()
