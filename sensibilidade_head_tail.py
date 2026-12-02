
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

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

# ==================================================
# 1. CONFIGURAÇÕES
# ==================================================

BASE = Path(__file__).resolve().parent

from caminhos import checkpoint_bpr

MODELO = checkpoint_bpr()

RECOMENDACOES = (
    BASE / "resultados_mitigacao"
    / "recomendacoes_mitigacao.csv"
)

SAIDA = (
    BASE / "resultados_sensibilidade_head_tail"
)

SAIDA.mkdir(parents=True, exist_ok=True)

LIMITES_HEAD = [0.20, 0.30, 0.40]

TOPK = 10

for arquivo in [MODELO, RECOMENDACOES]:
    if not arquivo.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {arquivo}"
        )

# ==================================================
# 2. CARREGAR BPR E DADOS DE TREINAMENTO
# ==================================================

print("Carregando BPR e interações de treinamento...")

config, model, dataset, train_data, valid_data, test_data = (
    load_data_and_model(model_file=str(MODELO))
)

uf = config["USER_ID_FIELD"]
itf = config["ITEM_ID_FIELD"]

n_items = dataset.item_num

inter = train_data.dataset.inter_feat

items_train = (
    inter[itf].numpy().astype(int)
)

popularidade = np.bincount(
    items_train,
    minlength=n_items
)

# Ordenação idêntica ao experimento original:
# maior popularidade primeiro; empate por ID.
ranking_pop = sorted(
    range(1, n_items),
    key=lambda i: (
        -popularidade[i],
        i
    )
)

# ==================================================
# 3. CARREGAR RECOMENDAÇÕES EXISTENTES
# ==================================================

print("Carregando recomendações da mitigação...")

recs = pd.read_csv(
    RECOMENDACOES,
    dtype={"movieId": str}
)

colunas_obrigatorias = {
    "lambda",
    "user_interno",
    "item_interno",
    "rank",
    "grupo",
}

if not colunas_obrigatorias.issubset(
    recs.columns
):
    raise ValueError(
        "Colunas obrigatórias ausentes: "
        + str(
            colunas_obrigatorias
            - set(recs.columns)
        )
    )

recs["lambda"] = recs["lambda"].astype(float)

lambdas = sorted(
    recs["lambda"].unique()
)

print("Cenários encontrados:", lambdas)

# Verificar dez recomendações por usuário/cenário
contagens = (
    recs.groupby(
        ["lambda", "user_interno"]
    ).size()
)

if not (contagens == TOPK).all():
    raise ValueError(
        "Há usuários com quantidade diferente "
        "de dez recomendações."
    )

if recs.duplicated(
    ["lambda", "user_interno", "rank"]
).any():
    raise ValueError(
        "Foram encontradas posições duplicadas."
    )

if recs.duplicated(
    ["lambda", "user_interno", "item_interno"]
).any():
    raise ValueError(
        "Foram encontrados filmes duplicados "
        "na mesma lista."
    )

# ==================================================
# 4. VERIFICAR DEFINIÇÃO ORIGINAL DE 30%
# ==================================================

n_head_original = int(
    np.ceil((n_items - 1) * 0.30)
)

head_original = set(
    ranking_pop[:n_head_original]
)

grupo_recalculado = np.where(
    recs["item_interno"].isin(head_original),
    "Head",
    "Tail"
)

if not np.array_equal(
    grupo_recalculado,
    recs["grupo"].to_numpy()
):
    raise RuntimeError(
        "A definição Head/Tail reconstruída "
        "não corresponde à classificação "
        "original das recomendações."
    )

print(
    "Classificação Head/Tail original "
    "de 30% conferida com sucesso!"
)

# ==================================================
# 5. ANÁLISE DE SENSIBILIDADE
# ==================================================

print("\nAnalisando limites de popularidade...")

resultados = []
resultados_usuarios = []

for limite in LIMITES_HEAD:

    n_head = int(
        np.ceil((n_items - 1) * limite)
    )

    head = set(
        ranking_pop[:n_head]
    )

    trabalho = recs[
        [
            "lambda",
            "user_interno",
            "item_interno",
        ]
    ].copy()

    trabalho["grupo_sensibilidade"] = np.where(
        trabalho["item_interno"].isin(head),
        "Head",
        "Tail"
    )

    trabalho["tail"] = (
        trabalho["grupo_sensibilidade"] == "Tail"
    ).astype(int)

    # Exposição Tail por usuário
    por_usuario = (
        trabalho
        .groupby(
            ["lambda", "user_interno"],
            as_index=False
        )["tail"]
        .mean()
        .rename(
            columns={
                "tail": "proporcao_tail"
            }
        )
    )

    por_usuario["limite_head"] = limite

    resultados_usuarios.append(
        por_usuario
    )

    # Exposição agregada por cenário
    for lam, grupo in trabalho.groupby("lambda"):

        total = len(grupo)
        qtd_tail = int(grupo["tail"].sum())

        resultados.append({
            "limite_head": limite,
            "quantidade_head": n_head,
            "quantidade_tail": (
                n_items - 1 - n_head
            ),
            "lambda": lam,
            "total_recomendacoes": total,
            "recomendacoes_tail": qtd_tail,
            "recomendacoes_head": (
                total - qtd_tail
            ),
            "exposicao_tail": (
                qtd_tail / total
            ),
            "exposicao_head": (
                1 - qtd_tail / total
            ),
        })

resumo = pd.DataFrame(
    resultados
).sort_values(
    ["limite_head", "lambda"]
)

por_usuario_final = pd.concat(
    resultados_usuarios,
    ignore_index=True
)

# ==================================================
# 6. COMPARAR COM BPR ORIGINAL
# ==================================================

base = (
    resumo.loc[
        resumo["lambda"] == 0.0,
        ["limite_head", "exposicao_tail"]
    ]
    .rename(
        columns={
            "exposicao_tail": "tail_bpr_original"
        }
    )
)

comparacao = resumo.merge(
    base,
    on="limite_head",
    how="left"
)

comparacao["aumento_tail_pp"] = (
    (
        comparacao["exposicao_tail"]
        - comparacao["tail_bpr_original"]
    ) * 100
)

comparacao["aumento_relativo_pct"] = np.where(
    comparacao["tail_bpr_original"] > 0,
    (
        comparacao["exposicao_tail"]
        / comparacao["tail_bpr_original"]
        - 1
    ) * 100,
    np.nan
)

# ==================================================
# 7. SALVAR RESULTADOS
# ==================================================

resumo.to_csv(
    SAIDA / "exposicao_por_definicao.csv",
    index=False
)

comparacao.to_csv(
    SAIDA / "comparacao_sensibilidade.csv",
    index=False
)

por_usuario_final.to_csv(
    SAIDA / "sensibilidade_por_usuario.csv",
    index=False
)

# ==================================================
# 8. EXIBIR RESULTADOS
# ==================================================

print("\n=== EXPOSIÇÃO TAIL POR DEFINIÇÃO ===")

tabela = comparacao.pivot(
    index="lambda",
    columns="limite_head",
    values="exposicao_tail"
)

tabela.columns = [
    f"Head {int(c * 100)}%"
    for c in tabela.columns
]

print(
    (tabela * 100)
    .round(4)
    .to_string()
)

print("\n=== AUMENTO DA EXPOSIÇÃO TAIL (P.P.) ===")

tabela_ganho = comparacao.pivot(
    index="lambda",
    columns="limite_head",
    values="aumento_tail_pp"
)

tabela_ganho.columns = [
    f"Head {int(c * 100)}%"
    for c in tabela_ganho.columns
]

print(
    tabela_ganho
    .round(4)
    .to_string()
)

print("\n=== AUMENTO RELATIVO (%) ===")

tabela_relativo = comparacao.pivot(
    index="lambda",
    columns="limite_head",
    values="aumento_relativo_pct"
)

tabela_relativo.columns = [
    f"Head {int(c * 100)}%"
    for c in tabela_relativo.columns
]

print(
    tabela_relativo
    .round(4)
    .to_string()
)

print("\nArquivos salvos em:")
print(SAIDA)

print("\nTeste de sensibilidade concluído!")
