# Algoritmos de recomendação responsáveis

**Transparência, mitigação de vieses e impacto comportamental em sistemas de recomendação no entretenimento**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![RecBole](https://img.shields.io/badge/RecBole-Recommendation-blue) ![SHAP](https://img.shields.io/badge/SHAP-Explainability-orange) ![Fairlearn](https://img.shields.io/badge/Fairlearn-Fairness-green)

## Sobre

Trabalho de Conclusão de Curso de Sistemas de Informação — Universidade Tiradentes (Unit), Aracaju, 2026.

**Autores:** Lucas Machado Delgado e Carlos Gustavo Pereira Morais.

A pesquisa avalia um recomendador BPR de filmes com RecBole, explicabilidade de um modelo substituto com SHAP e disparidades entre grupos de itens e usuários com Fairlearn. A mitigação utiliza reordenação por penalização de popularidade. Os indicadores comportamentais são indiretos, obtidos offline, e não demonstram alterações reais de comportamento.

## Resultados reportados no artigo

| Métrica | BPR | MostPop |
|---|---:|---:|
| Precision@10 | 0,309409 | 0,229830 |
| Recall@10 | 0,114865 | 0,082745 |
| NDCG@10 | 0,333000 | 0,250399 |

Com λ = 1, a exposição Tail passou de 8,89% para 11,41%, e a cobertura de 44,00% para 47,90%. O NDCG@10 caiu para 0,328427. O modelo substituto apresentou R² de 0,739757 e sobreposição Top-10 de 0,411000. A auditoria não demonstrou redução consistente das disparidades entre grupos de usuários.

Esses valores são transcritos do artigo, não resultados de uma nova execução.

## Dados e execução

Consulte [o guia de reprodução](docs/REPRODUCAO.md) e [as alterações de portabilidade](docs/ALTERACOES.md). Os dados originais, checkpoints e resultados brutos não estão incluídos. As 11 pastas `resultados_*` disponibilizam resultados experimentais selecionados e agregados.

Ambiente informado: Python 3.12.10, RecBole 1.2.0, SHAP 0.52.0, Fairlearn 0.14.0 e PyTorch 2.5.1+cu121. Consulte `requirements.txt` para dependências diretas e `requirements-original.txt` para o registro completo do ambiente virtual. A instalação limpa e a reprodução integral ainda não foram validadas.

## Correspondência com o artigo

| Tabela | Scripts principais |
|---|---|
| 1 | `preparacao.py`, `preparar_bpr_finals.py` |
| 2–3 | `comparar_bpr_mostpop.py` |
| 4 | `validar_fidelidade_shap_final.py` |
| 5 | `mitigar_vies_popularidade.py` |
| 6 | `comparar_impacto_indireto.py` |
| 7 | `auditar_fairlearn.py` |

## Citação e licença

Consulte `CITATION.cff` para citar o software. A licença MIT já criada no GitHub deve ser mantida se autorizada pelos titulares dos códigos. A licença do MovieLens é independente.

## Limitações do ambiente

O teste `pip check` no ambiente informado identificou três conflitos de dependências (ContourPy/NumPy, SHAP/NumPy e Fairlearn/scikit-learn). O teste de importação das bibliotecas foi bem-sucedido, mas não comprova execução integral. Consulte [a validação do ambiente](docs/VALIDACAO_AMBIENTE.md).
