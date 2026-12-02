# Alterações e limites

- Seleção de 16 scripts experimentais do ZIP original; adição do auxiliar `caminhos.py`.
- Substituição de caminhos absolutos do Windows por caminhos relativos à localização do script.
- Seleção explícita de checkpoint ou seleção automática somente quando há um único BPR em `saved/`.
- Diretório de checkpoints definido na raiz do projeto; preparação de dados usa a localização do script.
- Fórmulas, sementes, hiperparâmetros e métricas preservados.
- Validação sintática por AST; não houve execução de treinamento nem comparação numérica.
- Não foram fornecidos os datasets, checkpoints, CSVs finais nem versões exatas das dependências.
- A seleção de lambda é complementar e não é automaticamente consumida pelos scripts de mitigação.
- Os scripts originais permanecem no ZIP enviado pelo autor.
