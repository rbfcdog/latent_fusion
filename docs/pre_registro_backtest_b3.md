# Pré-registro: backtest exploratório na B3 (11/12/2026)

Registrado antes de qualquer chamada ao modelo para ativos da B3.

- **Objetivo:** estimar o IC do braço `gpt4omini_news` em ações brasileiras, para saber se o sinal existe num mercado diferente do americano. É estimativa de efeito, não confirmação.
- **Universo:** 44 ações da B3 com pelo menos 98% de cobertura de preço ajustado no yfinance entre 02/01/2024 e 20/10/2026. Das 50 que passaram nesse critério foram excluídas seis, antes de qualquer chamada, por baixa liquidez ou reestruturação (IRBR3, COGN3, ALPA4, USIM5, GOAU4, YDUQ3).
- **Datas:** última sessão da B3 de cada semana, de 02/02/2024 até a última com 6 sessões futuras. Calendário da B3 gerado por regras (`src/fusion/b3_calendar.py`) e conferido contra as 701 sessões reais do período.
- **Modelo, prompt e regras:** os mesmos de `config/prospective_study_v2.json` (`openai/gpt-4o-mini`, variante `news`, temperaturas 0, 0,2 e 0,4). As manchetes ficam em português; o prompt não muda.
- **Notícias:** Google News em português do Brasil (`"<empresa>" ações`), janelas de 30 dias, coletadas retrospectivamente. Só entram manchetes com `published_at` anterior ao fechamento da B3 (17:00 de Brasília) do dia da decisão, janela de 7 dias, até 8 manchetes.
- **Retornos:** preço ajustado em reais, 5 sessões da B3 a partir do fechamento seguinte à decisão, relativo ao cross-section da B3. Não há conversão cambial: a seção transversal é só de ativos em reais.
- **Teste primário:** média do IC de Spearman por decisão, permutação dentro da data (20.000), unilateral, nível 0,0125. Secundários: Newey-West (defasagem 2), momentum de 20 sessões, placebo, Top-10 contra equal-weight com 10 bps, IC por ano.
- **Execução única.** Sem mudança de prompt, universo ou datas depois de ver o resultado. Falhas de formato após 3 tentativas contam IC = 0.
- **Limites:** mesmo período de mercado já visto, notícias retrospectivas, e o gpt-4o-mini pode conhecer menos manchetes em português.
