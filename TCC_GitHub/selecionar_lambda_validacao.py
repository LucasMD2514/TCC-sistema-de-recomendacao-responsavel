
from pathlib import Path
from collections import defaultdict
import json
import warnings

import numpy as np
import pandas as pd
import torch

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
from recbole.data.interaction import Interaction

# ==================================================
# 2. CONFIGURAÇÕES
# ==================================================

BASE = Path(__file__).resolve().parent

from caminhos import checkpoint_bpr

MODELO = checkpoint_bpr()

SAIDA = BASE / "resultados_selecao_lambda_validacao"
SAIDA.mkdir(parents=True, exist_ok=True)

LAMBDAS = [0.0, 0.1, 0.3, 0.6, 1.0]

TOPK = 10
FRACAO_HEAD = 0.30
TOLERANCIA_PERDA_NDCG = 0.01

if not MODELO.exists():
    raise FileNotFoundError(MODELO)

# ==================================================
# 3. CARREGAR MODELO E DADOS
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

def obter_interacoes(data):
    inter = data.dataset.inter_feat

    users = (
        inter[uf].numpy().astype(int)
    )

    items = (
        inter[itf].numpy().astype(int)
    )

    return users, items


users_train, items_train = obter_interacoes(train_data)
users_valid, items_valid = obter_interacoes(valid_data)

historico_train = defaultdict(set)
positivos_valid = defaultdict(set)

for u, i in zip(users_train, items_train):
    if u > 0 and i > 0:
        historico_train[u].add(i)

for u, i in zip(users_valid, items_valid):
    if u > 0 and i > 0:
        positivos_valid[u].add(i)

# ==================================================
# 4. POPULARIDADE SOMENTE DO TREINO
# ==================================================

popularidade = np.bincount(
    items_train,
    minlength=n_items
).astype(np.float64)

ranking_pop = sorted(
    range(1, n_items),
    key=lambda i: (
        -popularidade[i],
        i
    )
)

n_head = int(
    np.ceil((n_items - 1) * FRACAO_HEAD)
)

head = set(
    ranking_pop[:n_head]
)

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
# 5. FUNÇÃO DE AVALIAÇÃO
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
# 6. GERAR RANKINGS NA VALIDAÇÃO
# ==================================================

usuarios = sorted(
    positivos_valid.keys()
)

todos_itens = np.arange(
    1,
    n_items,
    dtype=int
)

metricas = []
recomendacoes = []

print(
    f"\nAvaliando validação: "
    f"{len(usuarios)} usuários..."
)

for posicao, user in enumerate(
    usuarios,
    start=1
):

    # Na validação, excluímos somente o treino.
    # Não excluímos itens da própria validação.
    vistos = historico_train[user]

    candidatos = np.array([
        item
        for item in todos_itens
        if item not in vistos
    ], dtype=int)

    if len(candidatos) < TOPK:
        continue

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

    relevantes = positivos_valid[user]

    for lam in LAMBDAS:

        scores_ajustados = (
            scores_padronizados
            - lam * pop_normalizada[candidatos]
        )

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
# 7. CONSOLIDAR RESULTADOS
# ==================================================

df_metricas = pd.DataFrame(metricas)
df_recs = pd.DataFrame(recomendacoes)

qualidade = (
    df_metricas
    .groupby("lambda", as_index=False)
    [["precision@10", "recall@10", "ndcg@10"]]
    .mean()
)

exposicao = (
    df_recs
    .groupby("lambda", as_index=False)
    .agg(
        recomendacoes_tail=(
            "grupo",
            lambda x: int((x == "Tail").sum())
        ),
        total_recomendacoes=(
            "grupo",
            "size"
        )
    )
)

exposicao["exposicao_tail"] = (
    exposicao["recomendacoes_tail"]
    / exposicao["total_recomendacoes"]
)

cobertura = (
    df_recs
    .groupby("lambda", as_index=False)
    .agg(
        filmes_distintos=(
            "item_interno",
            "nunique"
        )
    )
)

cobertura["cobertura_catalogo"] = (
    cobertura["filmes_distintos"]
    / (n_items - 1)
)

resumo = (
    qualidade
    .merge(exposicao, on="lambda")
    .merge(cobertura, on="lambda")
)

# ==================================================
# 8. REGRA DE SELEÇÃO
# ==================================================

ndcg_base = float(
    resumo.loc[
        resumo["lambda"] == 0.0,
        "ndcg@10"
    ].iloc[0]
)

if ndcg_base <= 0:
    raise RuntimeError(
        "NDCG original inválido para "
        "calcular perda relativa."
    )

resumo["perda_relativa_ndcg"] = (
    (ndcg_base - resumo["ndcg@10"])
    / ndcg_base
)

resumo["elegivel"] = (
    resumo["perda_relativa_ndcg"]
    <= TOLERANCIA_PERDA_NDCG
)

elegiveis = resumo.loc[
    resumo["elegivel"]
].copy()

# Selecionar maior exposição Tail.
# Desempates:
# 1. maior NDCG
# 2. menor lambda
elegiveis = elegiveis.sort_values(
    [
        "exposicao_tail",
        "ndcg@10",
        "lambda"
    ],
    ascending=[
        False,
        False,
        True
    ]
)

selecionado = elegiveis.iloc[0]

lambda_escolhido = float(
    selecionado["lambda"]
)

# ==================================================
# 9. SALVAR RESULTADOS
# ==================================================

df_metricas.to_csv(
    SAIDA / "metricas_validacao_por_usuario.csv",
    index=False
)

df_recs.to_csv(
    SAIDA / "recomendacoes_validacao.csv",
    index=False
)

resumo.to_csv(
    SAIDA / "comparacao_lambda_validacao.csv",
    index=False
)

resultado_selecao = {
    "lambda_selecionado": lambda_escolhido,
    "criterio": (
        "Maximizar exposicao Tail "
        "com perda relativa de NDCG@10 "
        "na validacao <= 1%"
    ),
    "tolerancia_perda_ndcg": (
        TOLERANCIA_PERDA_NDCG
    ),
    "ndcg_original_validacao": ndcg_base,
    "ndcg_selecionado_validacao": float(
        selecionado["ndcg@10"]
    ),
    "exposicao_tail_validacao": float(
        selecionado["exposicao_tail"]
    ),
    "cobertura_validacao": float(
        selecionado["cobertura_catalogo"]
    ),
    "usuarios_avaliados": len(usuarios),
    "limite_head": FRACAO_HEAD,
    "topk": TOPK,
    "lambdas_avaliados": LAMBDAS,
}

with open(
    SAIDA / "lambda_selecionado.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        resultado_selecao,
        f,
        ensure_ascii=False,
        indent=4
    )

# ==================================================
# 10. MOSTRAR RESULTADOS
# ==================================================

print("\n=== COMPARAÇÃO NA VALIDAÇÃO ===")

print(
    resumo[
        [
            "lambda",
            "precision@10",
            "recall@10",
            "ndcg@10",
            "exposicao_tail",
            "cobertura_catalogo",
            "perda_relativa_ndcg",
            "elegivel",
        ]
    ].to_string(index=False)
)

print("\n=== LAMBDA SELECIONADO ===")

print(
    f"Lambda escolhido: {lambda_escolhido}"
)

print(
    f"NDCG@10 original: {ndcg_base:.6f}"
)

print(
    "NDCG@10 selecionado: "
    f"{selecionado['ndcg@10']:.6f}"
)

print(
    "Exposição Tail selecionada: "
    f"{selecionado['exposicao_tail']:.4%}"
)

print(
    "Cobertura selecionada: "
    f"{selecionado['cobertura_catalogo']:.4%}"
)

print("\nResultados salvos em:")
print(SAIDA)

print("\nSeleção na validação concluída!")
