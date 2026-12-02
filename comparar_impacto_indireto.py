
from pathlib import Path
from collections import defaultdict
import warnings

import numpy as np
import pandas as pd

# ==================================================
# 1. COMPATIBILIDADE NUMPY / RECBOLE
# ==================================================

aliases = {
    "float_": np.float64,
    "float": float,
    "complex_": np.complex128,
    "complex": complex,
    "bool_": bool,
    "int_": np.int64,
    "int": int,
    "long": np.int64,
    "ulong": np.uint64,
}

for nome, tipo in aliases.items():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        if nome not in np.__dict__:
            setattr(np, nome, tipo)

from recbole.quick_start import load_data_and_model

# ==================================================
# 2. CONFIGURAÇÕES
# ==================================================

BASE = Path(__file__).resolve().parent

from caminhos import checkpoint_bpr

MODELO = checkpoint_bpr()

ARQUIVO_RECS = (
    BASE / "resultados_mitigacao"
    / "recomendacoes_mitigacao.csv"
)

ARQUIVO_FILMES = BASE / "movies.csv"

SAIDA = BASE / "resultados_impacto_indireto"
SAIDA.mkdir(parents=True, exist_ok=True)

LAMBDA_ORIGINAL = 0.0
LAMBDA_MITIGADO = 1.0
TOPK = 10

for arquivo in [
    MODELO,
    ARQUIVO_RECS,
    ARQUIVO_FILMES
]:
    if not arquivo.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {arquivo}"
        )

# ==================================================
# 3. CARREGAR DADOS
# ==================================================

print("Carregando recomendações...")

recs = pd.read_csv(
    ARQUIVO_RECS,
    dtype={"movieId": str}
)

recs["lambda"] = recs["lambda"].astype(float)
recs["item_interno"] = recs["item_interno"].astype(int)

recs = recs[
    recs["lambda"].isin([
        LAMBDA_ORIGINAL,
        LAMBDA_MITIGADO
    ])
].copy()

if set(recs["lambda"].unique()) != {
    LAMBDA_ORIGINAL,
    LAMBDA_MITIGADO
}:
    raise ValueError(
        "Não foram encontrados os dois cenários."
    )

if recs.duplicated(
    ["lambda", "user_interno", "rank"]
).any():
    raise ValueError(
        "Há posições de ranking duplicadas."
    )

if recs.duplicated(
    ["lambda", "user_interno", "item_interno"]
).any():
    raise ValueError(
        "Há filmes repetidos na mesma lista."
    )

contagens = recs.groupby(
    ["lambda", "user_interno"]
).size()

if not (contagens == TOPK).all():
    raise ValueError(
        "Nem todos os usuários possuem Top-10."
    )

usuarios_original = set(
    recs.loc[
        recs["lambda"] == LAMBDA_ORIGINAL,
        "user_interno"
    ]
)

usuarios_mitigado = set(
    recs.loc[
        recs["lambda"] == LAMBDA_MITIGADO,
        "user_interno"
    ]
)

if usuarios_original != usuarios_mitigado:
    raise ValueError(
        "Os cenários possuem usuários diferentes."
    )

print(
    f"Usuários pareados: "
    f"{len(usuarios_original)}"
)

# ==================================================
# 4. CARREGAR METADADOS DOS FILMES
# ==================================================

print("Carregando gêneros...")

filmes = pd.read_csv(
    ARQUIVO_FILMES,
    dtype={"movieId": str}
)

filmes["generos_lista"] = (
    filmes["genres"]
    .fillna("")
    .apply(
        lambda s: set(
            g for g in s.split("|")
            if g and g != "(no genres listed)"
        )
    )
)

mapa_generos = dict(
    zip(
        filmes["movieId"],
        filmes["generos_lista"]
    )
)

# ==================================================
# 5. CARREGAR POPULARIDADE DO TREINAMENTO
# ==================================================

print("Carregando popularidade de treinamento...")

config, model, dataset, train_data, valid_data, test_data = (
    load_data_and_model(model_file=str(MODELO))
)

itf = config["ITEM_ID_FIELD"]

items_train = (
    train_data.dataset.inter_feat[itf]
    .numpy()
    .astype(int)
)

n_items = dataset.item_num - 1

popularidade = np.bincount(
    items_train,
    minlength=dataset.item_num
).astype(np.float64)

total_interacoes = (
    popularidade[1:].sum()
)

# Probabilidade suavizada para evitar log(0)
prob_pop = (
    (popularidade + 1)
    / (total_interacoes + n_items)
)

# Novidade informacional:
# -log2(probabilidade suavizada)
novidade_item = -np.log2(prob_pop)

# ==================================================
# 6. MÉTRICAS POR USUÁRIO
# ==================================================

def diversidade_generos(movie_ids):

    conjuntos = [
        mapa_generos.get(str(mid), set())
        for mid in movie_ids
    ]

    distancias = []

    for i in range(len(conjuntos)):
        for j in range(i + 1, len(conjuntos)):

            a = conjuntos[i]
            b = conjuntos[j]

            uniao = a | b

            if not uniao:
                continue

            similaridade = (
                len(a & b) / len(uniao)
            )

            distancias.append(
                1.0 - similaridade
            )

    if not distancias:
        return np.nan

    return float(np.mean(distancias))


linhas = []

for (lam, user), grupo in recs.groupby(
    ["lambda", "user_interno"]
):

    grupo = grupo.sort_values("rank")

    itens = grupo["item_interno"].to_numpy()

    movie_ids = (
        grupo["movieId"].astype(str).tolist()
    )

    novidade = float(
        np.mean(
            novidade_item[itens]
        )
    )

    diversidade = diversidade_generos(
        movie_ids
    )

    linhas.append({
        "lambda": float(lam),
        "user_interno": int(user),
        "diversidade_generos": diversidade,
        "novidade_popularidade": novidade,
    })

metricas_usuario = pd.DataFrame(linhas)

# ==================================================
# 7. SOBREPOSIÇÃO ENTRE LISTAS
# ==================================================

sobreposicoes = []

for user in sorted(usuarios_original):

    a = set(
        recs.loc[
            (recs["lambda"] == LAMBDA_ORIGINAL)
            & (recs["user_interno"] == user),
            "item_interno"
        ]
    )

    b = set(
        recs.loc[
            (recs["lambda"] == LAMBDA_MITIGADO)
            & (recs["user_interno"] == user),
            "item_interno"
        ]
    )

    iguais = len(a & b)

    sobreposicoes.append({
        "user_interno": int(user),
        "itens_iguais_top10": iguais,
        "sobreposicao_top10": iguais / TOPK,
        "itens_substituidos": TOPK - iguais,
    })

df_sobreposicao = pd.DataFrame(
    sobreposicoes
)

# ==================================================
# 8. CONCENTRAÇÃO DE EXPOSIÇÃO
# ==================================================

def gini(valores):

    valores = np.asarray(
        valores,
        dtype=np.float64
    )

    if valores.sum() == 0:
        return 0.0

    ordenado = np.sort(valores)

    n = len(ordenado)

    acumulado = np.cumsum(
        ordenado
    )

    return float(
        (n + 1 - 2 * acumulado.sum()
         / acumulado[-1]) / n
    )


def calcular_concentracao(grupo):

    frequencias = np.bincount(
        grupo["item_interno"].to_numpy(),
        minlength=dataset.item_num
    )[1:]

    total = frequencias.sum()

    shares = frequencias / total

    hhi = float(
        np.sum(shares ** 2)
    )

    entropia = float(
        -np.sum(
            shares[shares > 0]
            * np.log2(shares[shares > 0])
        )
    )

    return {
        "gini_exposicao": gini(frequencias),
        "hhi_exposicao": hhi,
        "entropia_exposicao": entropia,
        "filmes_distintos": int(
            np.count_nonzero(frequencias)
        ),
        "cobertura_catalogo": (
            np.count_nonzero(frequencias)
            / n_items
        ),
    }


concentracao = []

for lam, grupo in recs.groupby("lambda"):

    resultado = calcular_concentracao(grupo)

    resultado["lambda"] = float(lam)

    concentracao.append(resultado)

df_concentracao = pd.DataFrame(
    concentracao
)

# ==================================================
# 9. RESUMOS
# ==================================================

resumo_usuario = (
    metricas_usuario
    .groupby("lambda", as_index=False)
    [["diversidade_generos",
      "novidade_popularidade"]]
    .mean()
)

resumo = resumo_usuario.merge(
    df_concentracao,
    on="lambda"
)

# ==================================================
# 10. SALVAR
# ==================================================

metricas_usuario.to_csv(
    SAIDA / "metricas_por_usuario.csv",
    index=False
)

df_sobreposicao.to_csv(
    SAIDA / "sobreposicao_top10.csv",
    index=False
)

df_concentracao.to_csv(
    SAIDA / "concentracao_exposicao.csv",
    index=False
)

resumo.to_csv(
    SAIDA / "resumo_impacto_indireto.csv",
    index=False
)

# ==================================================
# 11. MOSTRAR RESULTADOS
# ==================================================

print("\n=== DIVERSIDADE E NOVIDADE ===")

print(
    resumo[
        [
            "lambda",
            "diversidade_generos",
            "novidade_popularidade"
        ]
    ].to_string(index=False)
)

print("\n=== CONCENTRAÇÃO E COBERTURA ===")

print(
    df_concentracao[
        [
            "lambda",
            "gini_exposicao",
            "hhi_exposicao",
            "entropia_exposicao",
            "filmes_distintos",
            "cobertura_catalogo"
        ]
    ].to_string(index=False)
)

print("\n=== SOBREPOSIÇÃO TOP-10 ===")

print(
    df_sobreposicao[
        [
            "itens_iguais_top10",
            "sobreposicao_top10",
            "itens_substituidos"
        ]
    ].mean().to_string()
)

print("\nArquivos salvos em:")
print(SAIDA)

print("\nComparação concluída!")
