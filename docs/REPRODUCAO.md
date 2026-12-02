# Guia de reprodução

## Ambiente

Sugestão inicial: Python 3.10 ou 3.11, ainda não validado. No terminal, na raiz do projeto:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Em Linux/macOS, use `source .venv/bin/activate`. As versões originais não foram fornecidas; recupere-as no ambiente original com `python -m pip freeze > requirements-original.txt` e `python --version`. As restrições NumPy e PyTorch são provisórias. Use somente checkpoints confiáveis, pois o carregamento pode desserializar objetos Python.

## Dados

Baixe MovieLens 32M em https://grouplens.org/datasets/movielens/32m/ e leia suas condições de uso. Extraia `ratings.csv` e `movies.csv` na raiz, junto aos scripts. Não redistribua dados sem verificar a licença.

## Ordem sugerida

Execute na raiz, um comando por vez. Se algum falhar, interrompa e investigue antes de continuar.

```bash
python preparacao.py
python preparar_bpr_finals.py
python treinar_bpr_final.py
python exportar_recomendacoes_bpr.py
python comparar_bpr_mostpop.py
python explicar_bpr_shap.py
python validar_fidelidade_shap_final.py
python analisar_exposicao_bpr.py
python selecionar_lambda_validacao.py
python mitigar_vies_popularidade.py
python sensibilidade_head_tail.py
python validar_robustez_mitigacao.py
python comparar_impacto_indireto.py
python validar_robustez_impacto_indireto.py
python auditar_fairlearn.py
python validar_robustez_fairlearn.py
```

Após treinar, verifique `saved/`. Se houver vários checkpoints, escolha explicitamente o mesmo arquivo para todas as análises. PowerShell: `$env:BPR_CHECKPOINT = 'saved/NOME_REAL.pth'`. Bash: `export BPR_CHECKPOINT='saved/NOME_REAL.pth'`. Substitua pelo nome real. O script de seleção de lambda é complementar: sua saída não altera automaticamente os valores dos demais scripts.

A preparação deve produzir 646.985 avaliações e 269.711 interações positivas (999 usuários e 1.000 filmes), conforme o artigo. Confira antes de avançar. O treinamento usa semente 2020, CPU, 10 épocas, embeddings 64 e divisão 80/10/10.

Os scripts criam pastas `resultados_*`. Compare os CSVs com os resultados originais antes de afirmar reprodução. O `.gitignore` exclui saídas por padrão; publique apenas resultados agregados revisados e autorizados, ajustando regras específicas se necessário.
