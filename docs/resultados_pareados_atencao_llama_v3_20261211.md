# Atenção versus Llama pareados: execução `paired_v3` — 11/12/2026

## 1. Conclusão

**Nesta execução, o Llama (8,49% líquido) empatou com o comprar e manter (8,50%), e a atenção terminou negativa (−1,46%).** Todos os intervalos de 95% das diferenças pareadas contra o comprar e manter incluem zero. Não há evidência estatística de que qualquer braço supere o mercado. O critério primário do protocolo não foi atingido (`positive_primary_criterion: false`).

**Esta execução não reproduz a anterior.** Na execução `historical_v1` (27/10/2026) a atenção obteve 13,81%, com os mesmos dados, universo, sementes (42, 43, 44) e janela. Aqui obteve −1,46%. A diferença de cerca de 15 pontos percentuais vem só do retreino. Mudaram o ambiente (Python 3.13, transformers 4.46.3, huggingface-hub 0.26.5, sentence-transformers 3.3.1) e a GPU/driver. Isso mostra que o retorno da atenção neste painel depende fortemente da execução, e que o número de 13,81% não deve ser citado como resultado estável.

## 2. Resultados (19 decisões, 89 sessões, 15/06 a 20/10/2026)

| Braço | Retorno líquido | Máx. drawdown | Sharpe | Beta | Alpha anual | IC95% anual da diferença vs. BH |
|---|---:|---:|---:|---:|---:|---|
| Buy and hold | 8,50% | −6,49% | 1,64 | 1,00 | 0,0% | — |
| **Llama (comitê de 3 analistas, com notícias)** | **8,49%** | −8,79% | 1,16 | 1,08 | −0,6% | [−57,1%; +59,7%] |
| Momentum Top 4 | 3,40% | −8,25% | 0,51 | 1,11 | −14,3% | [−66,6%; +43,1%] |
| Numérico (Borda) | 2,10% | −6,99% | 0,42 | 0,75 | −10,7% | [−65,8%; +32,3%] |
| Atenção (Borda) | −1,46% | −7,22% | −0,13 | 0,83 | −22,5% | [−69,1%; +15,9%] |

Todas as curvas são líquidas dos custos do protocolo, com o BH plotado junto (`equity.png`). A contabilidade independente de cotas confere em todos os braços (erro máximo da ordem de 1e-15).

Pontos de leitura:
- O Llama acompanhou o mercado com beta de 1,08 e alpha estimado perto de zero. Teve mais volatilidade e maior drawdown que o BH, portanto Sharpe menor (1,16 contra 1,64).
- A atenção, com giro de 26,6 (contra 18,2 do Llama), perdeu para o numérico, o que não sustenta valor incremental do texto neste painel.
- Com 19 decisões e erro-padrão HAC amplo, os intervalos de cerca de ±60 pontos anuais não permitem distinguir os braços.

## 3. Execução e custo do Llama

- 57 requisições (3 por data × 19 datas), 57 respostas, 0 falhas, 0 datas incompletas.
- Modelo Llama 3.3 70B via OpenRouter. Tokens: 660.095 de prompt e 7.704 de resposta. **Custo: US$ 0,0685**, com custo completo registrado.
- Tempo total das chamadas: 490 s. Relatório gerado a partir do cache auditado (`new_requests: 0` na etapa de relatório).

## 4. Ressalvas metodológicas (leia antes de citar)

1. **Os prompts do Llama foram alterados depois de ver resultados.** Na sessão de 10/12, os prompts por papel (trend, reversal, risk) foram reescritos com sinais computados explicitamente, motivados pelo desempenho anterior do Llama abaixo do BH. Esta versão dos prompts foi congelada antes desta execução e não foi ajustada depois de ver seus resultados. Ainda assim, há graus de liberdade do pesquisador: o resultado não deve ser tratado como um teste confirmatório.
2. **Não há correção para seleção.** Foram avaliadas várias configurações em sequência (v1, v2 interrompido, v3). Esta é a única com o Llama pareado, mas o conjunto de execuções não foi corrigido para múltiplas comparações.
3. **Histórico exploratório.** A disponibilidade das notícias históricas (`retrospective_publication`) não é certificada como disponível na data de decisão.
4. **Variância entre execuções.** A diferença entre v1 e v3 na atenção (§1) indica que seria necessário repetir o treino várias vezes, ou ao menos reportar a dispersão por semente, antes de qualquer afirmação sobre a atenção.
5. **Janela curta**: 89 sessões e 19 decisões.

## 5. Procedência e reprodutibilidade

- Protocolo congelado `paired_v3`, SHA-256 `2a8fa354cd02bb65662bc4b37f837e0ea9f5be3f4658e107fe6dc2a3d617f8d9`.
- Artefatos: `outputs/paired_attention_llama_v3_20261211/` (`metrics.csv`, `equity.csv`, `equity.png`, `report.json`, carteiras diárias e execuções por braço, `protocol.json`, `schedule.json`, `training_manifest.json`).
- Correção de código: `src/fusion/paired_rank_llm.py::_requests` tinha perdido o bloco `return` numa edição de prompts e foi restaurada. As execuções `paired_v2` (interrompida, sem nenhuma chamada paga) e a primeira tentativa do `paired_v3` (resposta 401 por chave inválida, sem custo) foram descartadas. A comparação deste documento vem somente da execução completa e auditada do `paired_v3`.
- Ambiente: Colab T4, Python 3.13. Os pins originais do notebook (transformers 4.33.3 etc.) não instalaram neste runtime.
- Nenhuma ordem real foi enviada.

## 6. Braço adicional: gpt-4o-mini com notícias (fora do protocolo congelado)

Motivação: o Llama 3.3 falhou o formato JSON em 23 de 186 chamadas no desenvolvimento, e modelos lançados depois de 2023 podem ter memorizado a janela 2024-2026. O `openai/gpt-4o-mini` (corte de treino por volta de out/2023, anterior à janela; corte vindo da documentação do fabricante, conferir antes de citar) foi testado como braço separado. Critério e variante foram registrados antes da execução em `docs/pre_registro_gpt4omini_news_teste.md`.

**Desenvolvimento** (93 decisões, saída até 11/06/2026, mesmo harness):

| Variante | Modelo | IC médio | t do IC | Top-4 excess (t) | Falhas de formato |
|---|---|---|---|---|---|
| news | Llama 3.3 | −0,015 | −0,52 | −0,27% (−1,48) | 23 (total das duas variantes) |
| news | gpt-4o-mini | +0,035 | +1,34 | +0,25% (+1,41) | 0 |
| quant | Llama 3.3 | −0,028 | −0,94 | −0,12% (−0,65) | |
| quant | gpt-4o-mini | −0,004 | −0,15 | +0,12% (+0,64) | |

Só a variante `news` do gpt-4o-mini foi levada ao teste, por ter sido a melhor no desenvolvimento (escolha com seleção).

**Teste** (19 decisões, 89 sessões, Top-4 de pesos iguais, 10 bps, mesma função de execução do v3, execução única):

| Braço | Retorno líquido | Sharpe | Max drawdown | Beta | Alfa anual |
|---|---|---|---|---|---|
| gpt-4o-mini (news) | 11,53% | 1,44 | −8,3% | 1,18 | 5,1% |
| Llama 3.3 | 8,49% | 1,16 | −8,8% | 1,08 | −0,6% |
| Buy and hold | 8,50% | 1,64 | −6,5% | 1,00 | 0 |

- Contra o buy and hold: +3,0 p.p. acumulados, diferença diária média +0,037%, IC95% HAC5 [−0,157%; +0,232%], p = 0,71 (HAC20 e bootstrap em bloco concordam). **O critério primário não foi atingido.**
- Contra o Llama: +3,0 p.p., p = 0,77.
- O buy and hold tem Sharpe maior (1,64) e menor volatilidade (14,8% contra 23,4%). Parte do ganho do braço é exposição maior ao mercado (beta 1,18).

## 7. Validade estatística da comparação

Arquivo: `outputs/gpt4omini_news_test_20261211/validade_estatistica.json`, gerado por `scripts/stat_validity_test_window.py`.

**Teste de permutação (a hipótese nula é que as cestas não carregam informação).** Em cada decisão sorteamos 4 dos 16 ativos ao acaso (20.000 sorteios) e comparamos o excesso médio de 5 pregões sobre o equal-weight. Só 18 das 19 decisões têm a janela de 5 pregões completa até 20/10.

| Braço | Excesso Top-4 médio (5 pregões) | p unilateral |
|---|---|---|
| gpt-4o-mini (news) | +0,44% | 0,19 |
| Llama 3.3 | +0,24% | 0,32 |
| Momentum | −0,12% | 0,60 |
| Numérico | −0,09% | 0,58 |
| Atenção | −0,25% | 0,70 |

O desvio do nulo é 0,49%, e o menor efeito detectável com p < 0,05 é 0,81% por semana. O melhor braço (0,44%) fica bem abaixo disso. Em retorno final, 1.000 cestas aleatórias com o mesmo custo dão média −2,5% contra o buy and hold (sd 8,4%). O gpt-4o-mini fica no percentil 74 (p = 0,26) e o Llama no 64 (p = 0,36).

**Conclusão estatística:** nenhum braço se distingue de escolher 4 ativos ao acaso. A janela de teste não tem poder para a pergunta feita.

**Poder.** O erro padrão anualizado da diferença diária contra o buy and hold é de 25%. Com o efeito observado (+0,037% por dia), seriam necessárias cerca de 2.500 sessões (~10 anos) para t = 2. Pelo desvio por decisão (~2,1%), o efeito de 0,44% por semana exigiria cerca de 90 decisões semanais independentes para t = 2 e cerca de 175 para 80% de poder.

**Caminhos para uma comparação válida:**
1. **Braço prospectivo pré-registrado.** Congelar modelo, variante, prompt, universo, regra de alocação, custo e critério (IC por decisão com erro padrão robusto, e excesso contra buy and hold com HAC), e acumular decisões semanais a partir de dez/2026, sem ajuste. Para detectar 0,44% por semana são necessárias cerca de 90 semanas (~1,7 ano); para 80% de poder, cerca de 175 (~3,4 anos). Só dados posteriores à decisão de congelar valem, porque o desenvolvimento e o teste atuais já foram vistos.
2. **Mais amplitude.** Ampliar o universo de 16 para 100 ativos aumenta o número de observações por decisão, e o IC médio fica mais preciso na proporção da raiz da amplitude. Reduz o tempo necessário sem exigir mais calendário, ao custo de mais chamadas (mais manchetes por decisão).
3. **Estatística com mais poder que o retorno da carteira.** Usar o IC de postos por decisão (Fama-MacBeth, erro padrão HAC) e o excesso Top-4 contra permutação, em vez do retorno acumulado, que mistura timing, beta e custos.
4. **Correção de seleção.** Cada comparação testada (2 modelos × 2 variantes no desenvolvimento, mais o teste) deve entrar na contagem. Com Bonferroni sobre 4 comparações, o limiar de t = 2 vira cerca de 2,5.
5. **Janela maior no passado, com cuidado.** Modelos com corte anterior a 2024 (Llama 3.3, gpt-4o-mini) podem ser avaliados desde o início dos dados de preço, mas o desenvolvimento e o teste atuais já foram usados na escolha. Qualquer janela adicional serve para estimar o efeito, não para confirmar.
6. **Não combinar desenvolvimento e teste como se fossem independentes.** Combinar t = 1,41 (desenvolvimento, selecionado) e t ≈ 0,9 (teste) daria cerca de 1,6, mas o desenvolvimento participou da escolha do braço.

**Veredito.** Nem o gpt-4o-mini nem o Llama demonstram vantagem sobre o buy and hold com validade estatística. O resultado do gpt-4o-mini é compatível com sorte (p = 0,19 a 0,26 contra escolha aleatória). A confirmação exige o braço prospectivo do item 1.

## 8. Backtest exploratório em 78 ativos não vistos (11/12/2026)

Registro: `docs/pre_registro_backtest_78_ativos.md` (antes da primeira chamada). Dados: `outputs/backtest_novos_ativos_20261211/`. Scripts: `scripts/backfill_news_v2.py`, `scripts/backtest_new_assets.py`.

Mesmo modelo, prompt, esquema e regras do estudo prospectivo (`gpt-4o-mini`, variante `news`), aplicados aos 78 ativos do universo v2 fora dos 16 originais, em 140 decisões semanais (02/02/2024 a 02/10/2026). Notícias retrospectivas (96.285 manchetes, 2 janelas de coleta falharam em 2.652), média de 74 de 78 ativos com alguma manchete por decisão, 17 notas não nulas por decisão, 0 falhas de formato.

| Sinal | IC médio | t (Newey-West, lag 2) | p (permutação) |
|---|---:|---:|---:|
| gpt-4o-mini (news) | −0,013 | −1,28 | 0,92 |
| Momentum 20 sessões | −0,010 | −0,57 | — |
| Placebo aleatório | +0,004 | +0,37 | — |

- IC95% Newey-West do gpt-4o-mini: [−0,033; +0,007]. O limite superior fica bem abaixo do 0,035 do desenvolvimento nos 16 ativos.
- Diferença contra o momentum: p = 0,56 (inversão de sinais).
- Top-10 contra equal-weight: −0,10% bruto e −0,25% líquido de 10 bps por semana (giro médio 1,54).
- IC por ano: 2024 −0,015 (48 decisões), 2025 −0,022 (52), 2026 +0,001 (40).

**Leitura.** O sinal de t ≈ 1,3 observado nos 16 ativos não replicou em ativos novos. É compatível com ruído e seleção, e reduz a expectativa de que o estudo prospectivo rejeite H1. Limites: mesmo período de mercado, notícias retrospectivas sem `first_seen_at` verdadeiro, nível 0,0125 sem correção para o conjunto de análises exploratórias.
