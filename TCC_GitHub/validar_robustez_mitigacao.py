
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# ==================================================
# 1. CONFIGURAÇÕES
# ==================================================

BASE = Path(__file__).resolve().parent

ENTRADA = BASE / "resultados_mitigacao"

SAIDA = BASE / "resultados_robustez_mitigacao"
SAIDA.mkdir(parents=True, exist_ok=True)

ARQ_METRICAS = ENTRADA / "metricas_por_usuario.csv"
ARQ_RECS = ENTRADA / "recomendacoes_mitigacao.csv"

SEED = 2020
N_BOOTSTRAP = 5000
CONFIANCA = 0.95

METRICAS = [
    "precision@10",
    "recall@10",
    "ndcg@10",
]

rng = np.random.default_rng(SEED)

for arquivo in [ARQ_METRICAS, ARQ_RECS]:
    if not arquivo.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {arquivo}"
        )

# ==================================================
# 2. CARREGAR RESULTADOS
# ==================================================

print("Carregando resultados da mitigação...")

df = pd.read_csv(ARQ_METRICAS)
recs = pd.read_csv(ARQ_RECS)

df["lambda"] = df["lambda"].astype(float)
recs["lambda"] = recs["lambda"].astype(float)

lambdas = sorted(df["lambda"].unique())

if 0.0 not in lambdas:
    raise ValueError(
        "Não foi encontrado o cenário lambda=0."
    )

print("Cenários encontrados:", lambdas)

# ==================================================
# 3. VERIFICAR CONSISTÊNCIA DOS DADOS
# ==================================================

if df.duplicated(
    ["lambda", "user_interno"]
).any():
    raise ValueError(
        "Existem métricas duplicadas por usuário/lambda."
    )

if recs.duplicated(
    ["lambda", "user_interno", "rank"]
).any():
    raise ValueError(
        "Existem recomendações duplicadas por posição."
    )

usuarios_por_lambda = {
    lam: set(
        df.loc[
            df["lambda"] == lam,
            "user_interno"
        ]
    )
    for lam in lambdas
}

usuarios_base = usuarios_por_lambda[0.0]

for lam, usuarios in usuarios_por_lambda.items():
    if usuarios != usuarios_base:
        raise ValueError(
            f"Usuários diferentes no cenário {lam}."
        )

print(
    f"Usuários pareados: {len(usuarios_base)}"
)

# ==================================================
# 4. FUNÇÕES ESTATÍSTICAS
# ==================================================

def bootstrap_diferenca_pareada(
    diferencas,
    n_bootstrap=N_BOOTSTRAP
):
    """
    IC percentil bootstrap de 95% para
    a média das diferenças pareadas.
    """

    diferencas = np.asarray(
        diferencas,
        dtype=np.float64
    )

    n = len(diferencas)

    if n == 0:
        return np.nan, np.nan

    medias = np.empty(
        n_bootstrap,
        dtype=np.float64
    )

    for b in range(n_bootstrap):
        indices = rng.integers(
            0,
            n,
            size=n
        )

        medias[b] = diferencas[
            indices
        ].mean()

    alfa = 1 - CONFIANCA

    inferior, superior = np.quantile(
        medias,
        [
            alfa / 2,
            1 - alfa / 2
        ]
    )

    return float(inferior), float(superior)


def teste_wilcoxon_pareado(diferencas):
    """
    Teste bilateral de Wilcoxon.
    Se todas as diferenças forem zero,
    retorna p=1.
    """

    diferencas = np.asarray(
        diferencas,
        dtype=np.float64
    )

    if np.allclose(
        diferencas,
        0,
        rtol=0,
        atol=1e-12
    ):
        return 1.0

    try:
        resultado = wilcoxon(
            diferencas,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto"
        )

        return float(
            resultado.pvalue
        )

    except ValueError:
        return np.nan


# ==================================================
# 5. COMPARAÇÃO PAREADA DE QUALIDADE
# ==================================================

print("\nAnalisando métricas de qualidade...")

resultados_qualidade = []

for metrica in METRICAS:

    tabela = df.pivot(
        index="user_interno",
        columns="lambda",
        values=metrica
    )

    base = tabela[0.0].to_numpy()

    for lam in lambdas:

        if lam == 0.0:
            continue

        atual = tabela[lam].to_numpy()

        diferencas = atual - base

        ic_inf, ic_sup = (
            bootstrap_diferenca_pareada(
                diferencas
            )
        )

        p_valor = teste_wilcoxon_pareado(
            diferencas
        )

        resultados_qualidade.append({
            "metrica": metrica,
            "lambda": lam,
            "usuarios": len(diferencas),
            "media_original": base.mean(),
            "media_mitigada": atual.mean(),
            "diferenca_media": diferencas.mean(),
            "ic95_inferior": ic_inf,
            "ic95_superior": ic_sup,
            "p_wilcoxon": p_valor,
            "usuarios_melhoraram": int(
                (diferencas > 0).sum()
            ),
            "usuarios_pioraram": int(
                (diferencas < 0).sum()
            ),
            "usuarios_iguais": int(
                (diferencas == 0).sum()
            ),
        })

qualidade = pd.DataFrame(
    resultados_qualidade
)

# ==================================================
# 6. EXPOSIÇÃO TAIL POR USUÁRIO
# ==================================================

print("Analisando exposição Tail...")

recs["tail"] = (
    recs["grupo"] == "Tail"
).astype(int)

# Proporção Tail no Top-10 de cada usuário
tail_usuario = (
    recs
    .groupby(
        ["lambda", "user_interno"]
    )["tail"]
    .mean()
    .reset_index(
        name="proporcao_tail"
    )
)

tabela_tail = tail_usuario.pivot(
    index="user_interno",
    columns="lambda",
    values="proporcao_tail"
)

base_tail = (
    tabela_tail[0.0].to_numpy()
)

resultados_tail = []

for lam in lambdas:

    if lam == 0.0:
        continue

    atual_tail = (
        tabela_tail[lam].to_numpy()
    )

    diferencas = (
        atual_tail - base_tail
    )

    ic_inf, ic_sup = (
        bootstrap_diferenca_pareada(
            diferencas
        )
    )

    p_valor = teste_wilcoxon_pareado(
        diferencas
    )

    resultados_tail.append({
        "lambda": lam,
        "usuarios": len(diferencas),
        "tail_original": base_tail.mean(),
        "tail_mitigado": atual_tail.mean(),
        "diferenca_media": diferencas.mean(),
        "ic95_inferior": ic_inf,
        "ic95_superior": ic_sup,
        "p_wilcoxon": p_valor,
        "usuarios_aumentaram_tail": int(
            (diferencas > 0).sum()
        ),
        "usuarios_diminuiram_tail": int(
            (diferencas < 0).sum()
        ),
        "usuarios_sem_mudanca": int(
            (diferencas == 0).sum()
        ),
    })

exposicao_tail = pd.DataFrame(
    resultados_tail
)

# ==================================================
# 7. COBERTURA DO CATÁLOGO
# ==================================================

print("Calculando cobertura...")

cobertura = (
    recs
    .groupby("lambda")["item_interno"]
    .nunique()
    .reset_index(
        name="filmes_distintos"
    )
)

base_cobertura = int(
    cobertura.loc[
        cobertura["lambda"] == 0.0,
        "filmes_distintos"
    ].iloc[0]
)

cobertura["diferenca_filmes"] = (
    cobertura["filmes_distintos"]
    - base_cobertura
)

cobertura["cobertura_catalogo"] = (
    cobertura["filmes_distintos"] / 1000
)

# ==================================================
# 8. SALVAR RESULTADOS
# ==================================================

qualidade.to_csv(
    SAIDA / "robustez_qualidade.csv",
    index=False
)

exposicao_tail.to_csv(
    SAIDA / "robustez_exposicao_tail.csv",
    index=False
)

cobertura.to_csv(
    SAIDA / "robustez_cobertura.csv",
    index=False
)

# ==================================================
# 9. MOSTRAR RESUMOS
# ==================================================

print("\n=== ROBUSTEZ DA QUALIDADE ===")

print(
    qualidade[
        [
            "metrica",
            "lambda",
            "diferenca_media",
            "ic95_inferior",
            "ic95_superior",
            "p_wilcoxon",
        ]
    ].to_string(index=False)
)

print("\n=== ROBUSTEZ DA EXPOSIÇÃO TAIL ===")

print(
    exposicao_tail[
        [
            "lambda",
            "tail_original",
            "tail_mitigado",
            "diferenca_media",
            "ic95_inferior",
            "ic95_superior",
            "p_wilcoxon",
        ]
    ].to_string(index=False)
)

print("\n=== COBERTURA ===")

print(
    cobertura.to_string(
        index=False
    )
)

print("\nResultados salvos em:")
print(SAIDA)

print("\nTeste de robustez concluído!")
