
from pathlib import Path
from collections import defaultdict
import warnings

import numpy as np
import pandas as pd
import torch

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
from recbole.data.interaction import Interaction

BASE = Path(__file__).resolve().parent
from caminhos import checkpoint_bpr

MODELO = checkpoint_bpr()

SAIDA = BASE / "resultados_comparacao"
SAIDA.mkdir(parents=True, exist_ok=True)

if not MODELO.exists():
    raise FileNotFoundError(MODELO)

print("Carregando modelo e divisões do RecBole...")

config, model, dataset, train_data, valid_data, test_data = (
    load_data_and_model(model_file=str(MODELO))
)

model.eval()
device = next(model.parameters()).device

uf = config["USER_ID_FIELD"]
itf = config["ITEM_ID_FIELD"]

n_users = dataset.user_num
n_items = dataset.item_num

# ---------------------------------------------------
# 1. EXTRAIR INTERAÇÕES DE CADA DIVISÃO
# ---------------------------------------------------

def pares(data):
    inter = data.dataset.inter_feat
    users = inter[uf].numpy()
    items = inter[itf].numpy()

    resultado = defaultdict(set)

    for u, i in zip(users, items):
        if int(u) > 0 and int(i) > 0:
            resultado[int(u)].add(int(i))

    return resultado

treino = pares(train_data)
validacao = pares(valid_data)
teste = pares(test_data)

# ---------------------------------------------------
# 2. POPULARIDADE SOMENTE NO TREINO
# ---------------------------------------------------

popularidade = np.zeros(n_items, dtype=int)

for itens in treino.values():
    for item in itens:
        popularidade[item] += 1

# Ordenação estável em caso de empate
ranking_pop = sorted(
    range(1, n_items),
    key=lambda i: (-popularidade[i], i)
)

# Head: 30% dos filmes
n_head = int(np.ceil((n_items - 1) * 0.30))
head = set(ranking_pop[:n_head])

# ---------------------------------------------------
# 3. FUNÇÕES DE RECOMENDAÇÃO
# ---------------------------------------------------

def top10_bpr(user, excluidos):
    inter = Interaction({
        uf: torch.tensor([user], dtype=torch.long)
    }).to(device)

    with torch.no_grad():
        scores = (
            model.full_sort_predict(inter)
            .reshape(-1)
            .detach()
            .cpu()
            .numpy()
            .copy()
        )

    scores[0] = -np.inf

    for item in excluidos:
        scores[item] = -np.inf

    return [
        int(i)
        for i in np.argsort(-scores)[:10]
        if np.isfinite(scores[i])
    ]


def top10_mostpop(excluidos):
    resultado = []

    for item in ranking_pop:
        if item not in excluidos:
            resultado.append(item)

        if len(resultado) == 10:
            break

    return resultado

# ---------------------------------------------------
# 4. MÉTRICAS DE QUALIDADE
# ---------------------------------------------------

def metricas_usuario(recomendados, relevantes):
    if not relevantes:
        return None

    hits = [
        1 if item in relevantes else 0
        for item in recomendados
    ]

    precision = sum(hits) / 10
    recall = sum(hits) / len(relevantes)

    dcg = sum(
        hit / np.log2(pos + 2)
        for pos, hit in enumerate(hits)
    )

    ideal = min(10, len(relevantes))

    idcg = sum(
        1 / np.log2(pos + 2)
        for pos in range(ideal)
    )

    ndcg = dcg / idcg if idcg > 0 else 0

    return precision, recall, ndcg

# ---------------------------------------------------
# 5. AVALIAÇÃO DOS DOIS MODELOS
# ---------------------------------------------------

linhas_metricas = []
linhas_recomendacoes = []

for user in range(1, n_users):

    relevantes = teste.get(user, set())

    # Protocolo de teste:
    # excluir treino e validação
    excluidos = (
        treino.get(user, set())
        | validacao.get(user, set())
    )

    modelos = {
        "BPR": top10_bpr(user, excluidos),
        "MostPop": top10_mostpop(excluidos),
    }

    for nome, recomendados in modelos.items():

        met = metricas_usuario(
            recomendados, relevantes
        )

        if met is not None:
            precision, recall, ndcg = met

            linhas_metricas.append({
                "modelo": nome,
                "user_id": user,
                "precision@10": precision,
                "recall@10": recall,
                "ndcg@10": ndcg,
            })

        for rank, item in enumerate(
            recomendados, start=1
        ):
            linhas_recomendacoes.append({
                "modelo": nome,
                "userId": str(dataset.id2token(uf, user)),
                "movieId": str(dataset.id2token(itf, item)),
                "rank": rank,
                "grupo": (
                    "Head" if item in head else "Tail"
                ),
            })

df_metricas = pd.DataFrame(linhas_metricas)
df_recs = pd.DataFrame(linhas_recomendacoes)

# ---------------------------------------------------
# 6. RESUMO DE QUALIDADE
# ---------------------------------------------------

qualidade = (
    df_metricas.groupby("modelo")[
        ["precision@10", "recall@10", "ndcg@10"]
    ]
    .mean()
    .reset_index()
)

# ---------------------------------------------------
# 7. RESUMO DE EXPOSIÇÃO
# ---------------------------------------------------

exposicao = (
    df_recs.groupby(["modelo", "grupo"])
    .size()
    .reset_index(name="recomendacoes")
)

totais = (
    df_recs.groupby("modelo")
    .size()
    .rename("total")
)

exposicao = exposicao.join(
    totais,
    on="modelo"
)

exposicao["participacao"] = (
    exposicao["recomendacoes"]
    / exposicao["total"]
)

cobertura = (
    df_recs.groupby("modelo")["movieId"]
    .nunique()
    .reset_index(name="filmes_distintos")
)

cobertura["cobertura_catalogo"] = (
    cobertura["filmes_distintos"]
    / (n_items - 1)
)

# ---------------------------------------------------
# 8. SALVAR ARQUIVOS
# ---------------------------------------------------

df_metricas.to_csv(
    SAIDA / "metricas_por_usuario.csv",
    index=False
)

df_recs.to_csv(
    SAIDA / "recomendacoes_comparacao.csv",
    index=False
)

qualidade.to_csv(
    SAIDA / "qualidade_bpr_mostpop.csv",
    index=False
)

exposicao.to_csv(
    SAIDA / "exposicao_bpr_mostpop.csv",
    index=False
)

cobertura.to_csv(
    SAIDA / "cobertura_bpr_mostpop.csv",
    index=False
)

# ---------------------------------------------------
# 9. EXIBIR RESULTADOS
# ---------------------------------------------------

print("\n=== QUALIDADE TOP-10 ===")
print(qualidade.to_string(index=False))

print("\n=== EXPOSIÇÃO HEAD/TAIL ===")
print(exposicao.to_string(index=False))

print("\n=== COBERTURA ===")
print(cobertura.to_string(index=False))

print("\nArquivos salvos em:", SAIDA)
print("\nComparação concluída!")
