# Pré-registro: backtest exploratório em 78 ativos não vistos (11/12/2026)

Registrado antes de baixar preços dos 78 ativos ou de qualquer chamada ao modelo para eles.

- **Objetivo:** estimar o IC do braço `gpt4omini_news` em ativos que não participaram da escolha do modelo, do prompt e da variante (feitas nos 16 ativos originais). É estimativa de efeito, não confirmação. A confirmação é o estudo prospectivo v2 (`docs/pre_registro_prospectivo_v2.md`).
- **Universo:** os 78 tickers do universo v2 que não estão nos 16 originais.
- **Datas:** última sessão de cada semana, de 02/02/2024 até a última com 6 sessões futuras disponíveis até 20/10/2026.
- **Modelo e prompt:** `openai/gpt-4o-mini`, prompt, esquema, tentativas (0; 0,2; 0,4) e `max_tokens` idênticos aos de `config/prospective_study_v2.json`.
- **Notícias:** coletadas retrospectivamente (Google News RSS, consulta `"<empresa>" stock` por janela de 30 dias), usadas só se `published_at` ≤ fechamento do dia da decisão, janela de 7 dias, até 8 manchetes. Não há `first_seen_at` verdadeiro: o risco de datas de publicação imprecisas é declarado.
- **Alvo:** retorno de 5 pregões do fechamento seguinte à decisão, relativo ao cross-section (mesma definição do estudo prospectivo).
- **Controles:** momentum de 20 sessões e placebo aleatório.
- **Teste primário:** média do IC de Spearman por decisão, permutação das notas dentro da data (20.000), unilateral, nível 0,0125. Secundário: Newey-West (defasagem 2), IC do momentum, diferença contra momentum (inversão de sinais), Top-10 contra equal-weight com custo de 10 bps, IC por ano.
- **Execução única.** Sem alteração de prompt, de universo ou de datas depois de ver o resultado. Falhas de formato após 3 tentativas contam IC = 0.
- **Limites:** mesmo período de mercado já observado nos 16 ativos (os ativos não são independentes do regime), notícias retrospectivas, sem correção para o conjunto de análises exploratórias além do nível 0,0125.
