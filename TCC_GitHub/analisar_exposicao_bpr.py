
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

# Compatibilidade com versões antigas do RecBole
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
from fairlearn.metrics import MetricFrame

# --------------------------------------------------
# 1. CAMINHOS
# --------------------------------------------------

PASTA = Path(__file__).resolve().parent

from caminhos import checkpoint_bpr

MODELO = checkpoint_bpr()

RECOMENDACOES = (
    PASTA
    / "recomendacoes_bpr_top10.csv"
)

SAIDA = PASTA / "resultados_fairlearn"
SAIDA.mkdir(parents=True, exist_ok=True)

if not MODELO.exists():
    raise FileNotFoundError(MODELO)

if not RECOMENDACOES.exists():
    raise FileNotFoundError(RECOMENDACOES)

# --------------------------------------------------
# 2. CARREGAR MODELO E DADOS DE TREINO
# --------------------------------------------------

print("Carregando modelo BPR...")

config, model, dataset, train_data, valid_data, test_data = (
    load_data_and_model(model_file=str(MODELO))
)

user_field = config["USER_ID_FIELD"]
item_field = config["ITEM_ID_FIELD"]

inter = train_data.dataset.inter_feat

usuarios = inter[user_field].numpy()
itens = inter[item_field].numpy()

treino = pd.DataFrame({
    "user_interno": usuarios,
    "item_interno": itens,
})

# Converter IDs internos para os IDs originais
treino["movieId"] = [
    str(dataset.id2token(item_field, int(i)))
    for i in treino["item_interno"]
]

# --------------------------------------------------
# 3. POPULARIDADE NO TREINO
# --------------------------------------------------

popularidade = (
    treino.groupby("movieId")
    .size()
    .reset_index(name="popularidade_treino")
)

# Incluir também filmes sem interação no treino
todos_filmes = pd.DataFrame({
    "movieId": [
        str(dataset.id2token(item_field, i))
        for i in range(1, dataset.item_num)
    ]
})

popularidade = todos_filmes.merge(
    popularidade,
    on="movieId",
    how="left"
)

popularidade["popularidade_treino"] = (
    popularidade["popularidade_treino"]
    .fillna(0)
    .astype(int)
)

# Head = 30% dos filmes mais populares
popularidade = popularidade.sort_values(
    ["popularidade_treino", "movieId"],
    ascending=[False, True]
).reset_index(drop=True)

n_head = int(np.ceil(len(popularidade) * 0.30))

popularidade["grupo"] = "Tail"
popularidade.loc[:n_head - 1, "grupo"] = "Head"

popularidade.to_csv(
    SAIDA / "popularidade_head_tail.csv",
    index=False
)

# --------------------------------------------------
# 4. JUNTAR ÀS RECOMENDAÇÕES
# --------------------------------------------------

recs = pd.read_csv(
    RECOMENDACOES,
    dtype={"userId": str, "movieId": str}
)

recs = recs.merge(
    popularidade,
    on="movieId",
    how="left",
    validate="many_to_one"
)

if recs["grupo"].isna().any():
    raise ValueError(
        "Existem filmes recomendados sem grupo Head/Tail."
    )

recs.to_csv(
    SAIDA / "recomendacoes_com_grupos.csv",
    index=False
)

# --------------------------------------------------
# 5. EXPOSIÇÃO POR FILME
# --------------------------------------------------

exposicao = (
    recs.groupby("movieId")
    .size()
    .reset_index(name="vezes_recomendado")
)

exposicao = popularidade.merge(
    exposicao,
    on="movieId",
    how="left"
)

exposicao["vezes_recomendado"] = (
    exposicao["vezes_recomendado"]
    .fillna(0)
    .astype(int)
)

exposicao["foi_recomendado"] = (
    exposicao["vezes_recomendado"] > 0
).astype(int)

exposicao.to_csv(
    SAIDA / "exposicao_por_filme.csv",
    index=False
)

# --------------------------------------------------
# 6. FAIRLEARN - MÉTRICAS POR GRUPO
# --------------------------------------------------

# O MetricFrame exige y_true e y_pred.
# Aqui usamos uma variável constante apenas como
# interface; as métricas recebem y_pred, que
# representa a exposição de cada filme.

def media_exposicao(y_true, y_pred):
    return float(np.mean(y_pred))

def cobertura(y_true, y_pred):
    return float(np.mean(np.asarray(y_pred) > 0))

def total_exposicao(y_true, y_pred):
    return float(np.sum(y_pred))

metricas = {
    "media_exposicao_por_filme": media_exposicao,
    "cobertura_do_grupo": cobertura,
    "total_exposicao": total_exposicao,
}

frame = MetricFrame(
    metrics=metricas,
    y_true=np.zeros(len(exposicao)),
    y_pred=exposicao["vezes_recomendado"],
    sensitive_features=exposicao["grupo"],
)

resumo = frame.by_group.reset_index()

total_recomendacoes = len(recs)

resumo["participacao_recomendacoes"] = (
    resumo["total_exposicao"]
    / total_recomendacoes
)

resumo.to_csv(
    SAIDA / "metricas_fairlearn.csv",
    index=False
)

# --------------------------------------------------
# 7. RESULTADOS
# --------------------------------------------------

print("\n=== BASE ===")
print("Filmes:", len(popularidade))
print("Head:", (popularidade["grupo"] == "Head").sum())
print("Tail:", (popularidade["grupo"] == "Tail").sum())

print("\n=== RECOMENDAÇÕES ===")
print("Total:", len(recs))
print(
    "Filmes distintos recomendados:",
    recs["movieId"].nunique()
)

print("\n=== FAIRLEARN ===")
print(resumo.to_string(index=False))

print("\nArquivos salvos em:", SAIDA)
print("\nAnálise concluída!")
