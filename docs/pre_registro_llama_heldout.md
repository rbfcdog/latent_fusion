# Pré-registro: consenso Llama fora da amostra, só com preços (12/12/2026)

Registrado e commitado antes de qualquer chamada de API deste experimento. Configuração congelada em `config/heldout_llama_v1.json` (SHA-256 `e24020cccdea6b6db7b247a4be120e972a1437d7309a6a6c9c978dff30783aeb`).

## Pergunta
O comitê de três analistas Llama 3.3 70B (tendência, reversão, risco), agregado por Borda em Top 4 igualmente ponderado, supera o comprar e manter líquido de custo em ativos que não participaram da escolha do desenho?

## Por que este experimento
O histórico longo de 2024–26 nas 16 ações originais (`docs/resultados_experimentos.md`, seção 3.6: +71,18% contra +49,46%) tem cinco problemas: desenho escolhido depois de ver os dados, intervalo contra o BH que inclui zero, notícias retrospectivas, caminho único num mercado em alta e vantagem que some perto de 25 bps. Este experimento remove os quatro primeiros e mede o quinto.

## Correções
1. **Ativos novos.** Painéis só com ativos que não entraram na escolha do prompt, do agregador ou do Top-4: as 78 ações americanas do universo v2 fora das 16 originais e as 28 ações da B3 fora das 16 do painel pareado (VALE3, PETR4, ITUB4, BBAS3, AXIA3, BBDC4, B3SA3, ABEV3, WEGE3, PRIO3, SBSP3, BPAC11, RENT3, SUZB3, ITSA4, EQTL3).
2. **Sem notícias.** O contexto traz só 41 retornos e a volatilidade de 5 sessões; `headlines` vazio. Elimina o viés das manchetes retrospectivas. O prompt é byte a byte o do harness pareado (`_requests` de `src/fusion/paired_rank_llm.py`).
3. **Desenho congelado e hipótese única.** Nenhum parâmetro muda depois de ver resultado.
4. **Teste estatístico de uma hipótese.** Detalhado abaixo.

## Desenho
- **Painéis:** 5 americanos (16, 16, 16, 15, 15 ativos, ordem alfabética) e 2 da B3 (14 e 14, ordem alfabética). A divisão em painéis mantém o Top-4 sobre ~15 ativos, como nos testes pareados.
- **Decisões:** última sessão de cada semana de 02/02/2024 a 09/10/2026, 141 por painel, cada uma com 6 sessões futuras. Execução no fechamento seguinte.
- **Modelo:** `meta-llama/llama-3.3-70b-instruct`, OpenRouter, DeepInfra apenas, sem fallback, temperatura 0, `max_tokens` 2048, três chamadas por decisão (um analista cada).
- **Carteira:** Borda dos três rankings, Top 4 igualmente ponderado, rebalanceando só se a cesta mudar, 10 bps por lado, sem caixa. Mesmo `execute_portfolio` do protocolo pareado.
- **Comparador:** comprar e manter igualmente ponderado do mesmo painel, com a mesma entrada e custo.
- **Controles:** momentum de 20 sessões Top 4 e 2.000 cestas Top 4 aleatórias (semente 20261211).

## Teste primário
Série diária da diferença líquida (Llama menos comprar e manter), média igual dos 7 painéis. Critério de sucesso, ambos obrigatórios: (a) diferença acumulada média positiva; (b) limite inferior do IC 95% bilateral da média diária, com erro padrão HAC de defasagem 5, acima de zero. Uma única hipótese primária; sem correção, pois é uma só.

## Secundários (descritivos, sem alegar significância)
Por mercado (EUA e B3) e por painel; primeira e segunda metade do período; custo de 25 bps; Llama menos momentum; posição contra as cestas aleatórias; HAC20; Sharpe e drawdown.

## Regras de falha
- Erros de transporte (HTTP 429/5xx, timeout) repetem a **mesma requisição** com espera crescente, até 8 vezes. Nenhuma resposta do modelo é descartada.
- Resposta inválida (JSON ou permutação) repete a mesma requisição até 2 vezes; se persistir, a data do painel é uma falha: mantém a cesta anterior, sem negociar, e a contagem é reportada.
- Se mais de 5% das decisões falharem, o experimento é reportado como incompleto.
- Sem substituição de ativo, painel ou data. Execução única.

## Limites declarados
- Os ativos são novos, mas o período e o regime de mercado são os mesmos já observados nas 16 originais; os painéis não são independentes entre si no tempo (o HAC e a média entre painéis tratam disso, mas não eliminam).
- Sem notícias, o teste mede só o comitê de preços, não a contribuição do texto.
- O Llama 3.3 tem corte de treino em dezembro de 2023, antes de todo o período; não há garantia de que nada do período vazou no treino.
- O poder é limitado: com ~700 sessões, o efeito mínimo detectável é grande. Um resultado nulo não prova ausência de efeito.
- Resultado ainda é histórico; a confirmação completa continua sendo o estudo prospectivo congelado.
