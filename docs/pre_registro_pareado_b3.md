# Pré-registro: comparação pareada de todos os braços na B3 (11/12/2026)

Registrado antes de qualquer execução do Llama, da atenção ou do numérico na B3.

- **Objetivo:** repetir na B3 a comparação pareada feita nos 16 ativos americanos (atenção, numérico, Llama 3.3, momentum de 20 sessões e comprar e manter), com o mesmo protocolo, para que todos os braços tenham sido testados nos dois mercados. É estimativa de efeito, não confirmação.
- **Universo:** as 16 ações da B3 com maior volume financeiro médio diário em 2025 (COTAHIST, mercado à vista) entre as 44 do backtest da B3: VALE3, PETR4, ITUB4, BBAS3, AXIA3, BBDC4, B3SA3, ABEV3, WEGE3, PRIO3, SBSP3, BPAC11, RENT3, SUZB3, ITSA4 e EQTL3. A regra usa só dados de 2025, anteriores à janela de teste, e foi fixada antes de ver qualquer retorno da janela.
- **Dados:** preço ajustado em reais (yfinance, `.SA`), de 02/01/2024 a 20/10/2026, sem lacunas. Notícias do Google News em português do Brasil, coletadas retrospectivamente, com política `retrospective_publication`, como no painel americano.
- **Divisão:** treino até 02/02/2026, validação até 11/06/2026 e teste de 12/06 a 20/10/2026, as mesmas datas do painel americano. Mesmas sementes (42, 43, 44), mesmo prompt do Llama (`meta-llama/llama-3.3-70b-instruct`, deepinfra, temperatura 0), Top-4 de pesos iguais, 10 bps, rebalanceamento só quando a cesta muda.
- **Comparações:** as mesmas do painel americano (diferença diária líquida contra o comprar e manter com HAC5, e excesso do Top-4 contra sorteios de 4 ativos por permutação). Resultados dos 16 ativos americanos e dos 16 da B3 serão mostrados por mercado e juntos.
- **Execução única.** Treino e previsão da atenção e do numérico exigem Google Colab com CUDA, como no protocolo original. Nada muda depois de ver o resultado.
- **Limites:** o período de mercado já é conhecido, as notícias em português são retrospectivas e mais escassas que as americanas, e AXIA3 mudou de nome (antes Eletrobras), então a consulta por "Axia Energia" cobre pouco o início do período. Painel de 16 ativos e 19 decisões tem pouquíssimo poder; o resultado serve para descrever, não para concluir.
