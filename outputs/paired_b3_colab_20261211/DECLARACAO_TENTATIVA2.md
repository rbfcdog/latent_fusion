# Declaração de tentativas do Llama na B3

Todas as falhas abaixo são de transporte (HTTP 429, `engine_overloaded`, DeepInfra, limite do provedor), sem resposta do modelo.
O armazenamento de auditoria bloqueia repetição de data falha e foi preservado sem alteração em cada tentativa.
Nenhum resultado de tentativa incompleta foi analisado; nenhuma data foi escolhida por resultado.

- Tentativa 1 (`experiment/`): 10 datas concluídas (12/06 a 14/08); falha em 21/08.
- Tentativa 2 (`experiment_tentativa2/`): erro de procedimento meu. A cópia reaproveitou as 10 conclusões da tentativa 1 e falhou de novo em 21/08, na primeira chamada. Não vale.
- Tentativa 3 (`experiment_tentativa3/`): treino, previsões, protocolo e prompts inalterados (hashes iguais), banco Llama novo, sem conclusões reaproveitadas, todas as 19 datas refeitas. Vale somente se completa.
- Tentativa 4 (`experiment_tentativa4/`): mesma cópia limpa da tentativa 3 (sem conclusões reaproveitadas, banco Llama novo), mesmo provedor e protocolo, 19 datas do zero.
  Resultado: falhou em 12/06 na segunda chamada (HTTP 429, DeepInfra). Uma chamada anterior da mesma data retornou 200. Nenhuma data concluída; banco de auditoria preservado.
- Tentativa 5 (`experiment_tentativa5/`): cópia limpa, banco Llama novo, mesmo provedor e protocolo, 19 datas do zero, repetida a pedido do usuário depois de algumas horas.
  Resultado da tentativa 5: concluída, 19 datas aceitas, 57 chamadas, US$0,074, sem falhas. É a tentativa que vale. Relatório em `report_completo/`.
