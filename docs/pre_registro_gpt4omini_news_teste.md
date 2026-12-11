# Pré-registro: braço gpt-4o-mini (news) na janela de teste

Registrado antes de qualquer chamada na janela de teste (10/12/2026).

- Modelo: `openai/gpt-4o-mini` (corte de treino ~out/2023, anterior à janela de preços), temperatura 0.
- Variante: `news` (única escolhida no desenvolvimento, IC t = 1,34; `quant` não será rodada no teste).
- Entrada: mesmos contextos do protocolo pareado v3 (41 retornos + até 8 manchetes, política retrospective_publication), 19 decisões semanais de 12/06 a 16/10/2026.
- Alocação: Top-4 por nota, pesos iguais, empates por ordem estável, custo de 10 bps, rebalanceamento só na mudança de cesta, mesma função de execução do protocolo v3.
- Execução única. Sem reenvio de decisões, sem ajuste de prompt após ver o resultado.
- Critério primário: retorno acumulado líquido maior que o do buy and hold e limite inferior do IC95% HAC5 da diferença diária líquida (gpt-4o-mini menos buy and hold) acima de zero.
- Secundário descritivo: diferença contra o Llama 3.3 v3 (8,49% vs buy and hold 8,50%).
- Limitações: janela de 89 sessões, 19 decisões; modelo escolhido por ter ido melhor no desenvolvimento; sem correção de seleção; notícias retrospectivas; pós-treino do modelo pode conter informação posterior ao corte.
