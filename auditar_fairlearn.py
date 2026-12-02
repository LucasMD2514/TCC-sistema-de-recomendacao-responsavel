
from pathlib import Path
from collections import defaultdict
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

BASE = Path(__file__).resolve().parent

from caminhos import checkpoint_bpr

MODELO = checkpoint_bpr()

SAIDA = BASE / "resultados_fairlearn"
SAIDA.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. CARREGAR RECB0LE E RECUPERAR TREINAMENTO
# --------------------------------------------------

print("[1/5] Carregando modelo RecBole...")

config, model, dataset, train_data, valid_data, test_data = (
    load_data_and_model(model_file=str(MODELO))
)

uf = config["USER_ID_FIELD"]
itf = config["ITEM_ID_FIELD"]

inter = train_data.dataset.inter_feat

users = inter[uf].numpy()
items = inter[itf].numpy()

treino = defaultdict(set)

for u, i in zip(users, items):
    u = int(u)
    i = int(i)

    if u > 0 and i > 0:
        treino[u].add(i)

atividade = pd.DataFrame([
    {
        "user_interno": u,
        "interacoes_treino": len(
            treino.get(u, set())
        )
    }
    for u in range(1, dataset.user_num)
])

# --------------------------------------------------
# 2. CRIAR GRUPOS DE ATIVIDADE
# --------------------------------------------------

print("[2/5] Criando grupos de atividade...")

atividade = atividade.sort_values(
    ["interacoes_treino", "user_interno"]
).reset_index(drop=True)

# Divisão por posição, com desempate por ID interno.
# Gera grupos de tamanhos aproximadamente iguais.
atividade["grupo_atividade"] = pd.qcut(
    np.arange(len(atividade)),
    q=3,
    labels=[
        "Baixa atividade",
        "Media atividade",
        "Alta atividade"
    ]
)

atividade.to_csv(
    SAIDA / "grupos_atividade.csv",
    index=False
)

print(
    atividade.groupby(
        "grupo_atividade",
        observed=True
    )["interacoes_treino"].agg(
        ["count", "min", "median", "max"]
    )
)

# --------------------------------------------------
# 3. CARREGAR MÉTRICAS EXISTENTES
# --------------------------------------------------

print("[3/5] Carregando métricas anteriores...")

qualidade = pd.read_csv(
    BASE / "resultados_mitigacao"
    / "metricas_por_usuario.csv"
)

impacto = pd.read_csv(
    BASE / "resultados_impacto_indireto"
    / "metricas_por_usuario.csv"
)

qualidade = qualidade[
    qualidade["lambda"].isin([0.0, 1.0])
].copy()

impacto = impacto[
    impacto["lambda"].isin([0.0, 1.0])
].copy()

df = qualidade.merge(
    impacto,
    on=["lambda", "user_interno"],
    how="inner",
    validate="one_to_one"
)

df = df.merge(
    atividade[
        [
            "user_interno",
            "interacoes_treino",
            "grupo_atividade"
        ]
    ],
    on="user_interno",
    how="inner",
    validate="many_to_one"
)

metricas = [
    "precision@10",
    "recall@10",
    "ndcg@10",
    "diversidade_generos",
    "novidade_popularidade"
]

# --------------------------------------------------
# 4. APLICAR FAIRLEARN
# --------------------------------------------------

print("[4/5] Executando MetricFrame...")

linhas_grupos = []
linhas_disparidades = []

for lambda_valor in [0.0, 1.0]:

    sub = df[
        np.isclose(df["lambda"], lambda_valor)
    ].copy()

    grupos = sub["grupo_atividade"].astype(str)

    # MetricFrame recebe y_true e y_pred.
    # Como as métricas já foram calculadas por usuário,
    # usamos funções que recebem os valores existentes.
    funcoes = {
        metrica: (
            lambda y_true, y_pred: float(
                np.mean(y_pred)
            )
        )
        for metrica in metricas
    }

    # Para cada métrica, construímos um MetricFrame
    # independente com a métrica por usuário em y_pred.
    for metrica in metricas:

        frame = MetricFrame(
            metrics={
                metrica: (
                    lambda y_true, y_pred:
                    float(np.mean(y_pred))
                )
            },
            y_true=np.zeros(len(sub)),
            y_pred=sub[metrica].to_numpy(),
            sensitive_features=grupos.to_numpy()
        )

        por_grupo = frame.by_group[metrica]

        for grupo, valor in por_grupo.items():
            linhas_grupos.append({
                "lambda": lambda_valor,
                "metrica": metrica,
                "grupo_atividade": grupo,
                "media": float(valor)
            })

        linhas_disparidades.append({
            "lambda": lambda_valor,
            "metrica": metrica,
            "media_geral": float(
                frame.overall[metrica]
            ),
            "diferenca_entre_grupos": float(
                frame.difference(
                    method="between_groups"
                )[metrica]
            ),
            "razao_entre_grupos": float(
                frame.ratio(
                    method="between_groups"
                )[metrica]
            )
        })

grupos_df = pd.DataFrame(linhas_grupos)
disparidades_df = pd.DataFrame(
    linhas_disparidades
)

grupos_df.to_csv(
    SAIDA / "metricas_por_grupo.csv",
    index=False
)

disparidades_df.to_csv(
    SAIDA / "disparidades_fairlearn.csv",
    index=False
)

# --------------------------------------------------
# 5. COMPARAR ANTES E DEPOIS
# --------------------------------------------------

print("[5/5] Comparando disparidades...")

comparacao = disparidades_df.pivot(
    index="metrica",
    columns="lambda",
    values="diferenca_entre_grupos"
).reset_index()

comparacao.columns = [
    "metrica",
    "disparidade_original",
    "disparidade_mitigada"
]

comparacao["mudanca_disparidade"] = (
    comparacao["disparidade_mitigada"]
    - comparacao["disparidade_original"]
)

comparacao.to_csv(
    SAIDA / "comparacao_disparidades.csv",
    index=False
)

print("\n=== DISPARIDADES FAIRLEARN ===")
print(comparacao.to_string(index=False))

print("\nArquivos gerados:")
for arquivo in sorted(SAIDA.glob("*.csv")):
    print(" -", arquivo.name)

print("\nEXPERIMENTO FAIRLEARN FINALIZADO!")
