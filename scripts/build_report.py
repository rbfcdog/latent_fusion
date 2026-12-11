import json
import re
from pathlib import Path

BT = json.loads(Path("outputs/backtest_novos_ativos_20261211/result.json").read_text())


def num(x, nd=3, plus=False):
    text = f"{abs(x):.{nd}f}".replace(".", "{,}")
    if x < 0:
        return f"$-{text}$"
    return f"${'+' if plus else ''}{text}$" if plus else text.replace("{,}", ",")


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
        verdict = (f"O IC médio de {num(h1['mean_ic'])} (IC95\\% Newey-West $[{lo:.3f};\\,{hi:.3f}]$) é indistinguível de zero e do placebo aleatório "
                   f"({num(BT['random_placebo']['mean_ic'])}). O limite superior ({hi:.3f}) fica muito abaixo do IC de 0,035 observado no desenvolvimento nos 16 ativos: "
                   "o sinal de $t\\approx1{,}3$ visto lá \\textbf{não replicou} em ativos novos e é compatível com ruído e seleção. "
                   "O momentum de 20 sessões também ficou em zero, e o Top-10 do modelo, líquido de custo, ficou abaixo do equal-weight.").replace(".", "{,}") if False else (
                   f"O IC médio de {num(h1['mean_ic'])} (IC95\\% Newey-West $[{lo:.3f};\\,{hi:.3f}]$) é indistinguível de zero e do placebo aleatório "
                   f"({num(BT['random_placebo']['mean_ic'])}). O limite superior ({hi:.3f}) fica muito abaixo do IC de 0,035 observado no desenvolvimento nos 16 ativos: "
                   "o sinal de $t\\approx1{,}3$ visto lá \\textbf{não replicou} em ativos novos e é compatível com ruído e seleção. "
                   "O momentum de 20 sessões também ficou em zero, e o Top-10 do modelo, líquido de custo, ficou abaixo do equal-weight.")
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
        "bt_verdict": verdict, "bt_conclusion": conclusion,
    }
    text = Path("latex/relatorio_final.tex.tmpl").read_text()
    for key, value in values.items():
        text = text.replace(f"@@{key}@@", value)
    assert "@@" not in text
    head, tail = text.split("\\appendix")
    tail = re.sub(r"\\texttt\{([^{}]*)\}", lambda m: "\\texttt{" + re.sub(r"[0-9a-f]{64}", lambda h: "\\allowbreak ".join(h.group()[i:i + 8] for i in range(0, 64, 8)),
                  m.group(1).replace("\\_", "\\_\\allowbreak ").replace("/", "/\\allowbreak ")) + "}", tail)
    text = head + "\\appendix" + tail
    Path("latex/relatorio_final.tex").write_text(text)


if __name__ == "__main__":
    main()
