# Validação do ambiente experimental

## Ambiente informado

Windows, PowerShell, ambiente virtual .venv, Python 3.12.10. As versões foram fornecidas pelo autor por meio de pip freeze e estão preservadas em requirements-original.txt. A correspondência com o ambiente na data dos experimentos depende de ele não ter sido alterado.

## Verificação de dependências

Comando: `python -m pip check`

Saída informada pelo autor:

```text
contourpy 1.4.0 has requirement numpy>=2.0, but you have numpy 1.26.4.
fairlearn 0.14.0 has requirement scikit-learn>=1.5.0, but you have scikit-learn 1.4.2.
shap 0.52.0 has requirement numpy>=2, but you have numpy 1.26.4.
```

## Teste de importação

```powershell
python -c "import numpy, pandas, torch, recbole, shap, fairlearn, sklearn, scipy, matplotlib, contourpy; print('Todas as bibliotecas foram importadas com sucesso!')"
```

Saída informada pelo autor:

```text
Todas as bibliotecas foram importadas com sucesso!
```

## Limitações e próximos passos

O teste de importação não elimina os conflitos declarados nem demonstra funcionamento de todas as APIs ou reprodução dos resultados. A instalação limpa com as versões fixadas pode falhar na resolução de dependências. Nenhuma combinação alternativa foi validada. Preserve o ambiente original e os resultados publicados; teste eventuais ajustes em ambiente separado, execute pip check e os experimentos, e compare os resultados com o artigo antes de adotar novas versões. Os testes acima foram executados pelo autor localmente, não por integração contínua.
