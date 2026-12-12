import json
import re
from pathlib import Path

BT = json.loads(Path("outputs/backtest_novos_ativos_20261211/result.json").read_text())
B3 = json.loads(Path("outputs/backtest_b3_20261211/result.json").read_text())
POOL = json.loads(Path("outputs/backtest_b3_20261211/pooled_markets.json").read_text())


def ci(pair):
    return f"[{num(pair[0])}; {num(pair[1])}]"


def num(x, nd=3, plus=False):
    text = f"{abs(x):.{nd}f}".replace(".", "{,}")
    if x < 0:
        return f"$-{text}$"
    return f"${'+' if plus else ''}{text}$" if plus else text.replace("{,}", ",")


def all_table():
    import pandas as pd
    from scipy import stats
    m = pd.read_csv("outputs/paired_attention_llama_v3_20261211/metrics.csv", index_col=0)
    gpt = json.loads(Path("outputs/gpt4omini_news_test_20261211/result.json").read_text())
    perm = json.loads(Path("outputs/gpt4omini_news_test_20261211/validade_estatistica.json").read_text())
    rows = [("Comprar e manter", m.loc["buy_hold", "total_return"], m.loc["buy_hold", "sharpe"], None, None)]
    names = {"llama": ("Llama 3.3 (comitê)", "llama"), "attention": ("Atenção (Borda)", "attention"),
             "numeric": ("Numérico (Borda)", "numeric"), "momentum": ("Momentum Top 4", "momentum")}
    for key, (label, pk) in names.items():
        z = m.loc[key, "paired_mean_daily"] / m.loc[key, "paired_se_hac"]
        rows.append((label, m.loc[key, "total_return"], m.loc[key, "sharpe"], 2 * stats.norm.sf(abs(z)), perm[pk]["p_unilateral_permutacao"]))
    rows.append(("gpt-4o-mini (news)", gpt["metrics"]["total_return"], gpt["metrics"]["sharpe"],
                 gpt["vs_buy_hold"]["hac5"]["hac_p_two_sided"], perm["gpt4omini_news"]["p_unilateral_permutacao"]))
    order = sorted(rows[1:], key=lambda r: -r[1])
    lines = []
    for label, ret, sharpe, p_bh, p_perm in [rows[0]] + order:
        lines.append(f"{label} & {num(ret * 100, 2).replace('$', '$')}\\% & {num(sharpe, 2)} & "
                     f"{'n.a.' if p_bh is None else num(p_bh, 2)} & {'n.a.' if p_perm is None else num(p_perm, 2)} \\\\")
    return "\n".join(lines)


def b3_table():
    import pandas as pd
    base = Path("outputs/paired_b3_colab_20261211/report_sem_llama")
    m = pd.read_csv(base / "metrics.csv", index_col=0)
    r = json.loads((base / "report.json").read_text())
    pl = r["placebo_top4_aleatorio"]
    pperm = {"attention": pl["p_atencao_ge"], "numeric": pl["p_numerico_ge"], "momentum": pl["p_momentum_ge"]}
    lines = [f"Comprar e manter & {num(m.loc['buy_hold', 'total_return'] * 100, 2)}\\% & {num(m.loc['buy_hold', 'sharpe'], 2)} & n.a. & n.a. \\\\"]
    for key, label in (("momentum", "Momentum Top 4"), ("attention", "Atenção (Borda)"), ("numeric", "Numérico (Borda)")):
        p_bh = r["paired"][f"{key}_menos_buy_hold"]["hac5"]["hac_p_two_sided"]
        lines.append(f"{label} & {num(m.loc[key, 'total_return'] * 100, 2)}\\% & {num(m.loc[key, 'sharpe'], 2)} & {num(p_bh, 2)} & {num(pperm[key], 2)} \\\\")
    full = json.loads(Path("outputs/paired_b3_colab_20261211/report_completo/report.json").read_text())
    mf = pd.read_csv(Path("outputs/paired_b3_colab_20261211/report_completo/metrics.csv"), index_col=0)
    p_llama = full["paired_llama"]["llama_menos_buy_hold"]["hac5"]["hac_p_two_sided"]
    lines.append(f"Llama 3.3 (comitê) & {num(mf.loc['llama', 'total_return'] * 100, 2)}\\% & {num(mf.loc['llama', 'sharpe'], 2)} & {num(p_llama, 2)} & {num(full['placebo_top4_aleatorio']['p_llama_ge'], 2)} \\\\")
    g = json.loads(Path("outputs/paired_b3_colab_20261211/gpt4omini_16/result.json").read_text())
    lines.append(f"gpt-4o-mini (news) & {num(g['total_return'] * 100, 2)}\\% & {num(g['metrics']['sharpe'], 2)} & {num(g['vs_buy_hold']['hac5']['hac_p_two_sided'], 2)} & {num(g['p_sorteio_ge'], 2)} \\\\")
    r["completo"] = full
    r["gpt"] = g
    return "\n".join(lines), r


def main():
    h1 = BT["H1"]
    lo, hi = h1["mean_ic"] - 1.96 * h1["nw"]["se"], h1["mean_ic"] + 1.96 * h1["nw"]["se"]
    topk = BT["topk_excess_vs_equal_weight"]
    if h1["p_permutation"] <= 0.0125:
        verdict = (f"O IC médio de {num(h1['mean_ic'])} rejeita $H_0$ ao nível pré-registrado, mas o resultado é exploratório e depende "
                   "de notícias retrospectivas; só o estudo prospectivo confirma.")
        conclusion = "Nos 78 ativos novos o IC foi positivo e significativo ao nível pré-registrado; é evidência exploratória a ser confirmada."
    elif h1["mean_ic"] > 0 and h1["p_permutation"] <= 0.05:
        verdict = (f"O IC médio de {num(h1['mean_ic'])} é sugestivo, mas não passa o nível pré-registrado de 0,0125.")
        conclusion = "Nos 78 ativos novos o IC foi positivo, mas abaixo do nível pré-registrado."
    else:
        verdict = (f"Nas 78 ações americanas, o IC médio de {num(h1['mean_ic'])} (IC95\\% de Newey-West {ci([lo, hi])}) não se distingue de zero nem do placebo aleatório "
                   f"({num(BT['random_placebo']['mean_ic'])}). O limite superior, {num(hi)}, está bem abaixo dos 0,035 vistos no desenvolvimento nos 16 ativos. "
                   "O $t$ de cerca de 1,3 que apareceu lá não replicou em ativos novos, e ruído e seleção explicam isso sem esforço. "
                   "Nelas, o momentum de 20 sessões também ficou em zero, e o Top-10 do modelo, líquido de custo, ficou abaixo do equal-weight.")
        conclusion = ("Em 78 ativos que não participaram da escolha, o IC do gpt-4o-mini foi "
                      f"{num(h1['mean_ic'])} ($p={h1['p_permutation']:.2f}$): o sinal do desenvolvimento não replicou. "
                      "Isso reduz a expectativa de que o estudo prospectivo rejeite $H_1$; ele continua válido e informativo, inclusive para um resultado nulo.")
    values = {
        "bt_decisions": str(BT["decisions"]), "bt_first": BT["first"][8:] + "/" + BT["first"][5:7] + "/" + BT["first"][:4],
        "bt_last": BT["last"][8:] + "/" + BT["last"][5:7] + "/" + BT["last"][:4],
        "bt_news": num(BT["mean_assets_with_news"], 1), "bt_nonzero": num(BT["mean_nonzero_scores"], 1),
        "bt_fail": str(BT["failures_after_retries"]),
        "bt_ic": num(h1["mean_ic"]), "bt_t": num(h1["nw"]["t"], 2), "bt_p": num(h1["p_permutation"], 3),
        "bt_mom_ic": num(BT["momentum20"]["mean_ic"]), "bt_mom_t": num(BT["momentum20"]["nw"]["t"], 2),
        "bt_placebo_ic": num(BT["random_placebo"]["mean_ic"]), "bt_placebo_t": num(BT["random_placebo"]["nw"]["t"], 2),
        "bt_h2_p": num(BT["H2_vs_momentum"]["p_one_sided"], 2),
        "bt_topk_gross": num(topk["gpt4omini_news"]["gross_mean_pct_5d"], 2), "bt_topk_net": num(topk["gpt4omini_news"]["net_mean_pct_5d"], 2),
        "bt_mom_topk_net": num(topk["momentum20"]["net_mean_pct_5d"], 2),
        "bt_headline": f"IC de {num(h1['mean_ic'])}, $p={h1['p_permutation']:.2f}$, sem replicação" if h1["p_permutation"] > 0.05 else f"IC de {num(h1['mean_ic'])}, $p={h1['p_permutation']:.3f}$",
        "b3_decisions": str(B3["decisions"]), "b3_assets": str(B3["assets"]), "b3_ic": num(B3["H1"]["mean_ic"]), "b3_t": num(B3["H1"]["nw"]["t"], 2),
        "b3_p": num(B3["H1"]["p_permutation"], 2), "b3_ci": ci(POOL["b3"]["ci95"]), "b3_news": num(B3["mean_assets_with_news"], 1),
        "b3_nonzero": num(B3["mean_nonzero_scores"], 1), "b3_mom_ic": num(B3["momentum20"]["mean_ic"]), "b3_mom_t": num(B3["momentum20"]["nw"]["t"], 2),
        "b3_placebo_ic": num(B3["random_placebo"]["mean_ic"]), "b3_topk_net": num(B3["topk_excess_vs_equal_weight"]["gpt4omini_news"]["net_mean_pct_5d"], 2),
        "us_ci": ci(POOL["us78"]["ci95"]), "us_p": num(BT["H1"]["p_permutation"], 2), "pool_ic": num(POOL["pooled_equal_weight"]["mean_ic"]),
        "pool_t": num(POOL["pooled_equal_weight"]["t_nw"], 2), "pool_p": num(POOL["pooled_equal_weight"]["p_sign_flip"], 2),
        "pool_ci": ci(POOL["pooled_equal_weight"]["ci95"]), "pool_corr": num(POOL["correlation_between_markets"], 2),
        "pool_mom": num(POOL["momentum20"]["mean_ic"]), "pool_mom_t": num(POOL["momentum20"]["t_nw"], 2), "pool_plc": num(POOL["placebo"]["mean_ic"]),
        "pool_diff": num(abs(POOL["model_minus_momentum"]["mean_ic"])), "pool_diff_p": num(POOL["model_minus_momentum"]["p_sign_flip"], 2),
        "pool_y24": num(POOL["by_year"]["2024"]["mean_ic"]), "pool_y25": num(POOL["by_year"]["2025"]["mean_ic"]), "pool_y26": num(POOL["by_year"]["2026"]["mean_ic"]),
        "us_t": num(POOL["us78"]["t_nw"], 2), "tab_all": all_table(), "tab_b3": b3_table()[0],
        "b3p_att_num": num(b3_table()[1]["paired"]["attention_menos_numeric"]["hac5"]["hac_p_two_sided"], 2), "b3p_llama_att": num(b3_table()[1]["completo"]["paired_llama_minus_attention"]["primary_hac5"]["hac_p_two_sided"], 2), "b3p_llama_bh": num(b3_table()[1]["completo"]["paired_llama"]["llama_menos_buy_hold"]["hac5"]["hac_p_two_sided"], 2), "b3p_gpt_bh": num(b3_table()[1]["gpt"]["vs_buy_hold"]["hac5"]["hac_p_two_sided"], 2), "b3p_gpt_att": num(b3_table()[1]["gpt"]["vs_attention"]["hac5"]["hac_p_two_sided"], 2), "b3p_plc": num(b3_table()[1]["placebo_top4_aleatorio"]["media"] * 100, 1), "bt_verdict": verdict, "bt_conclusion": conclusion,
    }
    short = Path("latex/relatorio_resumido.tex.tmpl").read_text()
    for key, value in values.items():
        short = short.replace(f"@@{key}@@", value)
    assert "@@" not in short
    short = re.sub(r"([pt])=(\d),(\d+)\$", r"\1=\2{,}\3$", short)
    Path("latex/relatorio_resumido.tex").write_text(short)
    text = Path("latex/relatorio_final.tex.tmpl").read_text()
    for key, value in values.items():
        text = text.replace(f"@@{key}@@", value)
    assert "@@" not in text
    head, tail = text.split("\\appendix")
    tail = re.sub(r"\\texttt\{([^{}]*)\}", lambda m: "\\texttt{" + re.sub(r"[0-9a-f]{64}", lambda h: "\\allowbreak ".join(h.group()[i:i + 8] for i in range(0, 64, 8)),
                  m.group(1).replace("\\_", "\\_\\allowbreak ").replace("/", "/\\allowbreak ")) + "}", tail)
    text = head + "\\appendix" + tail
    text = re.sub(r"([pt])=(\d),(\d+)\$", r"\1=\2{,}\3$", text)
    Path("latex/relatorio_final.tex").write_text(text)


if __name__ == "__main__":
    main()
