# Pré-registro: estudo prospectivo v2 (notícias com LLM, IC por decisão)

Estado: **implementado, ainda não congelado**. O congelamento (`freeze`) é o ato de compromisso e deve ser feito antes de 18/12/2026 16:30 (Nova York). Depois dele, nada abaixo muda sem abrir um estudo novo.

## O que o estudo responde

Uma única pergunta primária: as notas de um LLM limpo (corte de treino anterior a 2024) lendo só manchetes têm correlação de postos positiva com o retorno relativo dos 5 pregões seguintes, num universo de 94 ações grandes dos EUA, em decisões tomadas inteiramente depois do congelamento?

## Como cada ponto da lista de validade foi atendido

| # | Exigência | Implementação |
|---|---|---|
| 1 | Braço prospectivo pré-registrado | `freeze` grava protocolo, prompt, braços, universo, datas e hashes do código em `config/prospective_study_v2.json` (+ `.sha256`), recusa congelar depois da janela da primeira decisão e recusa sobrescrever. Todo comando recalcula hashes do protocolo, do prompt e do código. |
| 2 | Universo maior | 94 tickers (os 16 anteriores mais ações grandes do S&P 100), todos com preço no yfinance em 10/12/2026. O desvio padrão do IC por decisão cai de ~0,26 (16 ativos) para ~0,10. |
| 3 | IC por decisão com erro padrão robusto e permutação | Estatística primária: média do IC de Spearman por decisão. Teste primário: permutação das notas dentro de cada data (20.000 sorteios, unilateral). Newey-West (defasagem 2) é reportado como verificação. Top-10 contra equal-weight, com custo de 10 bps sobre o giro, é secundário e descritivo. |
| 4 | Correção de seleção | O modelo e a variante foram escolhidos entre 4 comparações no desenvolvimento. Nível unilateral do teste primário: 0,05 / 4 = **0,0125**. Cadeia hierárquica (gatekeeping): H2 e H3 só são testadas se H1 for rejeitada, então não consomem alfa. Sem inferência intermediária: uma única análise final. |
| 5 | Janelas passadas só para estimar efeito | Usadas apenas para fixar a hipótese de efeito e o desvio do IC no cálculo de poder. Nenhuma decisão passada entra na inferência. |
| 6 | Sem misturar desenvolvimento e teste | `decision_dates` só contém datas depois do congelamento. `decide` recusa qualquer data fora da janela (fechamento + 30 min até 09:00 do próximo pregão), sem backfill. |

## Desenho

- **Decisões:** 104 semanais, na última sessão de cada semana (18/12/2026 a 08/12/2028), calendário NYSE gerado por regras e validado contra `config/nyse_sessions_2026_2027.csv`.
- **Entrada e alvo:** fechamento do pregão seguinte à decisão, saída 5 pregões depois. Alvo relativo ao cross-section.
- **Braço primário:** `openai/gpt-4o-mini`, variante `news`, temperatura 0, JSON estrito, até 3 tentativas (0, 0,2 e 0,4).
- **Secundários:** `llama-3.3-70b-instruct` (mesmo prompt), momentum de 20 sessões e placebo aleatório com semente fixa.
- **Dados:** preços yfinance `Adj Close`, razões calculadas dentro de um único snapshot salvo por hash. Notícias do Google News com `first_seen_at` registrado na captura. Só entram manchetes com `first_seen_at` e `published_at` anteriores ao instante da decisão.
- **Auditoria:** livro-razão encadeado por hash (`ledger.jsonl`), objetos imutáveis (contexto, requisição, resposta bruta), prefixo do arquivo de notícias selado por hash a cada captura.
- **Decisões perdidas ou falhas:** contam como IC = 0 (intenção de tratar), nunca são descartadas. Se menos de 80% das decisões tiverem nota válida do braço primário, o estudo é declarado `insufficient_coverage` e não há inferência.

## Hipóteses

- **H1 (primária):** IC médio do `gpt4omini_news` > 0. Rejeita se p da permutação ≤ 0,0125.
- **H2:** IC do `gpt4omini_news` > IC do momentum de 20 sessões (inversão de sinais, p ≤ 0,0125). Só se H1 for rejeitada.
- **H3:** IC do `gpt4omini_news` > IC do `llama33_news`. Só se H1 for rejeitada.

## Poder (desvio assumido do IC por decisão: 0,11)

| IC verdadeiro | Poder com 104 decisões (alfa 0,0125) | Decisões para 80% de poder |
|---|---|---|
| 0,0175 (metade do estimado no desenvolvimento) | 27% | — (~370) |
| 0,02 | — | 288 |
| 0,035 (estimativa do desenvolvimento) | 84% | 94 |
| 0,05 | 99% | 47 |

Menor IC detectável com 80% de poder em 104 decisões: **0,033**. A estimativa de 0,035 veio do melhor de 4 comparações, então está inflada. Se o efeito real for menor que ~0,03, o estudo provavelmente não rejeita, e isso é um resultado válido, não uma falha.

Validação por simulação (`scripts/prospective_power_simulation.py`, 150 simulações, 104 datas × 94 ativos, caudas pesadas): taxa de rejeição sob H0 de 1,3% para nível nominal de 1,25%, e desvio simulado do IC por decisão de 0,102 (abaixo dos 0,11 assumidos). O poder simulado não é comparável ao analítico, porque a simulação fixa a correlação de Pearson e não o IC de postos.

## Como operar (manual, sem ordens)

1. `uv run python -m scripts.prospective_study freeze` (antes de 18/12/2026 16:30 NY), depois `init`.
2. Em cada data de decisão, entre fechamento + 30 min e 09:00 do pregão seguinte: `capture-prices`, `capture-news`, `decide --date AAAA-MM-DD`.
3. Uma semana depois ou mais: `capture-prices` e `settle`. `analyze` mostra só números descritivos até todas as 104 decisões estarem liquidadas.
4. Custo estimado de API: poucos centavos por semana (cerca de US$ 2 a 4 no total), a conferir pelo painel do OpenRouter.

## Limitações declaradas

- Notícias vêm de uma RSS do Google News, sem garantia de cobertura completa nem de `published_at` correto.
- Se o `gpt-4o-mini` for retirado do OpenRouter, as decisões seguintes contam como perdidas e a mudança exige um estudo novo.
- O pós-treino do modelo pode conter informação posterior ao corte de treino, mas isso não afeta decisões futuras, que ainda não existiam.
- 94 ações grandes numa só amostra; o IC de ações grandes costuma ser pequeno.
- Os resultados não se estendem a outros horizontes, universos ou modelos.
