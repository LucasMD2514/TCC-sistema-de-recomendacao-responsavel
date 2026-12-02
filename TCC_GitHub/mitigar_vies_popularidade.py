
from pathlib import Path
from collections import defaultdict
import warnings

import numpy as np
import pandas as pd
import torch

# Compatibilidade NumPy / RecBole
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

# ==================================================
# 1. CONFIGURAÇÕES
# ==================================================

BASE = Path(__file__).resolve().parent

from caminhos import checkpoint_bpr

MODELO = checkpoint_bpr()

SAIDA = BASE / "resultados_mitigacao"
SAIDA.mkdir(parents=True, exist_ok=True)

LAMBDAS = [0.0, 0.1, 0.3, 0.6, 1.0]
TOPK = 10

if not MODELO.exists():
    raise FileNotFoundError(MODELO)

# ==================================================
# 2. CARREGAR MODELO E DIVISÕES
# ==================================================

print("Carregando BPR...")

config, model, dataset, train_data, valid_data, test_data = (
    load_data_and_model(model_file=str(MODELO))
)

model.eval()
device = next(model.parameters()).device

uf = config["USER_ID_FIELD"]
itf = config["ITEM_ID_FIELD"]

n_items = dataset.item_num
n_users = dataset.user_num

def obter_interacoes(data):
    inter = data.dataset.inter_feat
    users = inter[uf].numpy().astype(int)
    items = inter[itf].numpy().astype(int)
    return users, items

users_train, items_train = obter_interacoes(train_data)
users_valid, items_valid = obter_interacoes(valid_data)
users_test, items_test = obter_interacoes(test_data)

historico_train = defaultdict(set)
historico_valid = defaultdict(set)
positivos_teste = defaultdict(set)

for u, i in zip(users_train, items_train):
    if u > 0 and i > 0:
        historico_train[u].add(i)

for u, i in zip(users_valid, items_valid):
    if u > 0 and i > 0:
        historico_valid[u].add(i)

for u, i in zip(users_test, items_test):
    if u > 0 and i > 0:
        positivos_teste[u].add(i)

# ==================================================
# 3. POPULARIDADE EXCLUSIVAMENTE DO TREINO
# ==================================================

popularidade = np.bincount(
    items_train,
    minlength=n_items
).astype(np.float64)

# Head = 30% dos filmes mais populares
ranking_pop = sorted(
    range(1, n_items),
    key=lambda i: (-popularidade[i], i)
)

n_head = int(
    np.ceil((n_items - 1) * 0.30)
)

head = set(ranking_pop[:n_head])

# Popularidade normalizada entre 0 e 1
pop_log = np.log1p(popularidade)

pop_normalizada = np.zeros(
    n_items,
    dtype=np.float64
)

max_pop = pop_log[1:].max()

if max_pop > 0:
    pop_normalizada[1:] = (
        pop_log[1:] / max_pop
    )

# ==================================================
# 4. FUNÇÕES DE MÉTRICAS
# ==================================================

def avaliar_top10(recomendados, relevantes):

    hits = np.array([
        int(item in relevantes)
        for item in recomendados
    ])

    precision = hits.sum() / TOPK

    recall = (
        hits.sum() / len(relevantes)
        if relevantes else 0.0
    )

    dcg = sum(
        hit / np.log2(pos + 2)
        for pos, hit in enumerate(hits)
    )

    ideal_hits = min(
        TOPK,
        len(relevantes)
    )

    idcg = sum(
        1.0 / np.log2(pos + 2)
        for pos in range(ideal_hits)
    )

    ndcg = (
        dcg / idcg
        if idcg > 0 else 0.0
    )

    return precision, recall, ndcg

# ==================================================
# 5. AVALIAR CADA INTENSIDADE
# ==================================================

todos_itens = np.arange(
    1,
    n_items,
    dtype=int
)

metricas = []
recomendacoes = []

usuarios = sorted(
    positivos_teste.keys()
)

print(
    f"\nAvaliando {len(usuarios)} usuários..."
)

for posicao, user in enumerate(
    usuarios,
    start=1
):

    vistos = (
        historico_train[user]
        | historico_valid[user]
    )

    candidatos = np.array([
        item
        for item in todos_itens
        if item not in vistos
    ], dtype=int)

    if len(candidatos) < TOPK:
        continue

    # Pontuações originais do BPR
    batch = Interaction({
        uf: torch.full(
            (len(candidatos),),
            int(user),
            dtype=torch.long,
            device=device
        ),
        itf: torch.tensor(
            candidatos,
            dtype=torch.long,
            device=device
        ),
    })

    with torch.no_grad():
        scores_bpr = (
            model.predict(batch)
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
            .astype(np.float64)
        )

    # Padronização por usuário
    media = scores_bpr.mean()
    desvio = scores_bpr.std()

    if desvio > 0:
        scores_padronizados = (
            (scores_bpr - media) / desvio
        )
    else:
        scores_padronizados = (
            scores_bpr - media
        )

    relevantes = positivos_teste[user]

    for lam in LAMBDAS:

        scores_ajustados = (
            scores_padronizados
            - lam * pop_normalizada[candidatos]
        )

        # Ordenação determinística:
        # maior score primeiro; empate por ID
        ordem = np.lexsort((
            candidatos,
            -scores_ajustados
        ))

        top10 = candidatos[
            ordem[:TOPK]
        ]

        precision, recall, ndcg = (
            avaliar_top10(
                top10,
                relevantes
            )
        )

        metricas.append({
            "lambda": lam,
            "user_interno": int(user),
            "precision@10": precision,
            "recall@10": recall,
            "ndcg@10": ndcg,
        })

        for rank, item in enumerate(
            top10,
            start=1
        ):

            recomendacoes.append({
                "lambda": lam,
                "user_interno": int(user),
                "item_interno": int(item),
                "movieId": str(
                    dataset.id2token(
                        itf,
                        int(item)
                    )
                ),
                "rank": rank,
                "grupo": (
                    "Head"
                    if item in head
                    else "Tail"
                ),
            })

    if (
        posicao % 100 == 0
        or posicao == len(usuarios)
    ):
        print(
            f"Usuários processados: "
            f"{posicao}/{len(usuarios)}"
        )

# ==================================================
# 6. CONSOLIDAR RESULTADOS
# ==================================================

df_metricas = pd.DataFrame(
    metricas
)

df_recs = pd.DataFrame(
    recomendacoes
)

resumo_qualidade = (
    df_metricas
    .groupby("lambda", as_index=False)
    [["precision@10", "recall@10", "ndcg@10"]]
    .mean()
)

exposicao = (
    df_recs
    .groupby(
        ["lambda", "grupo"]
    )
    .size()
    .reset_index(name="total")
)

totais = (
    exposicao
    .groupby("lambda")["total"]
    .transform("sum")
)

exposicao["participacao"] = (
    exposicao["total"] / totais
)

cobertura = (
    df_recs
    .groupby("lambda")["item_interno"]
    .nunique()
    .reset_index(name="filmes_distintos")
)

cobertura["cobertura_catalogo"] = (
    cobertura["filmes_distintos"]
    / (n_items - 1)
)

# ==================================================
# 7. SALVAR
# ==================================================

df_metricas.to_csv(
    SAIDA / "metricas_por_usuario.csv",
    index=False
)

df_recs.to_csv(
    SAIDA / "recomendacoes_mitigacao.csv",
    index=False
)

resumo_qualidade.to_csv(
    SAIDA / "qualidade_por_lambda.csv",
    index=False
)

exposicao.to_csv(
    SAIDA / "exposicao_por_lambda.csv",
    index=False
)

cobertura.to_csv(
    SAIDA / "cobertura_por_lambda.csv",
    index=False
)

# ==================================================
# 8. EXIBIR RESULTADOS
# ==================================================

print("\n=== QUALIDADE POR LAMBDA ===")
print(
    resumo_qualidade.to_string(
        index=False
    )
)

print("\n=== EXPOSIÇÃO HEAD/TAIL ===")
print(
    exposicao.to_string(
        index=False
    )
)

print("\n=== COBERTURA ===")
print(
    cobertura.to_string(
        index=False
    )
)

print("\nArquivos salvos em:")
print(SAIDA)

print("\nExperimento de mitigação concluído!")
