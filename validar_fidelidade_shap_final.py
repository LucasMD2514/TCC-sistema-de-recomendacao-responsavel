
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

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr

# ==================================================
# 1. CONFIGURAÇÕES
# ==================================================

BASE = Path(__file__).resolve().parent

from caminhos import checkpoint_bpr

MODELO = checkpoint_bpr()

MOVIES = BASE / "movies.csv"

PARES = (
    BASE / "resultados_shap"
    / "pares_bpr_para_shap.csv"
)

SAIDA = BASE / "resultados_validacao_shap_final"
SAIDA.mkdir(parents=True, exist_ok=True)

SEED = 2020

# None = avaliar todos os usuários de teste
# Para execução mais rápida, pode usar 100
MAX_USUARIOS = None

rng = np.random.default_rng(SEED)

for caminho in [MODELO, MOVIES, PARES]:
    if not caminho.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {caminho}"
        )

# ==================================================
# 2. RECONSTRUIR RANDOM FOREST ORIGINAL
# ==================================================

print("Carregando pares originais do SHAP...")

dados = pd.read_csv(PARES)

colunas_excluir = [
    "user_interno",
    "item_interno",
    "bpr_score",
]

features = [
    c for c in dados.columns
    if c not in colunas_excluir
]

X = dados[features]
y = dados["bpr_score"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED
)

idx_treino, idx_teste = next(
    splitter.split(
        X,
        y,
        groups=dados["user_interno"]
    )
)

X_treino = X.iloc[idx_treino]
X_teste = X.iloc[idx_teste]

y_treino = y.iloc[idx_treino]
y_teste = y.iloc[idx_teste]

print("Reconstruindo Random Forest...")

surrogate = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=5,
    max_features=0.8,
    random_state=SEED,
    n_jobs=-1
)

surrogate.fit(X_treino, y_treino)

pred_teste = surrogate.predict(X_teste)

mae_global = mean_absolute_error(
    y_teste,
    pred_teste
)

r2_global = r2_score(
    y_teste,
    pred_teste
)

print("\n=== FIDELIDADE GLOBAL ===")
print(f"MAE: {mae_global:.6f}")
print(f"R²: {r2_global:.6f}")

# ==================================================
# 3. CARREGAR BPR E METADADOS
# ==================================================

print("\nCarregando BPR treinado...")

config, model, dataset, train_data, valid_data, test_data = (
    load_data_and_model(model_file=str(MODELO))
)

model.eval()
device = next(model.parameters()).device

uf = config["USER_ID_FIELD"]
itf = config["ITEM_ID_FIELD"]

n_users = dataset.user_num
n_items = dataset.item_num

movies = pd.read_csv(
    MOVIES,
    dtype={"movieId": str}
)

if not {"movieId", "genres"}.issubset(
    movies.columns
):
    raise ValueError(
        "movies.csv deve conter movieId e genres."
    )

movies = movies.drop_duplicates("movieId")

generos = sorted({
    genero
    for texto in movies["genres"].fillna("")
    for genero in texto.split("|")
    if genero
    and genero != "(no genres listed)"
})

mapa_generos = {
    str(linha.movieId): set(
        str(linha.genres).split("|")
    )
    for linha in movies.itertuples()
}

matriz_generos = np.zeros(
    (n_items, len(generos)),
    dtype=np.float32
)

for item in range(1, n_items):

    movie_id = str(
        dataset.id2token(itf, item)
    )

    gs = mapa_generos.get(
        movie_id,
        set()
    )

    for j, genero in enumerate(generos):
        matriz_generos[item, j] = int(
            genero in gs
        )

# ==================================================
# 4. RECONSTRUIR CARACTERÍSTICAS ORIGINAIS
# ==================================================

print("Reconstruindo características originais...")

inter_treino = train_data.dataset.inter_feat
inter_valid = valid_data.dataset.inter_feat

users_train = (
    inter_treino[uf].numpy().astype(int)
)

items_train = (
    inter_treino[itf].numpy().astype(int)
)

users_valid = (
    inter_valid[uf].numpy().astype(int)
)

items_valid = (
    inter_valid[itf].numpy().astype(int)
)

popularidade = np.bincount(
    items_train,
    minlength=n_items
).astype(np.float32)

historico = defaultdict(set)
historico_valid = defaultdict(set)

for u, i in zip(users_train, items_train):
    if u > 0 and i > 0:
        historico[u].add(i)

for u, i in zip(users_valid, items_valid):
    if u > 0 and i > 0:
        historico_valid[u].add(i)

preferencias = np.zeros(
    (n_users, len(generos)),
    dtype=np.float32
)

for user, itens in historico.items():

    indices = list(itens)

    if indices:
        preferencias[user] = (
            matriz_generos[indices].mean(axis=0)
        )

# ==================================================
# 5. GERAR FEATURES EXATAMENTE COMO NO SHAP
# ==================================================

def construir_features(users, itens):

    users = np.asarray(
        users,
        dtype=int
    )

    itens = np.asarray(
        itens,
        dtype=int
    )

    if len(users) != len(itens):
        raise ValueError(
            "Users e itens devem ter mesmo tamanho."
        )

    resultado = pd.DataFrame({
        "popularidade_treino": np.log1p(
            popularidade[itens]
        ),
        "quantidade_generos": (
            matriz_generos[itens].sum(axis=1)
        ),
    })

    for j, genero in enumerate(generos):

        resultado[f"filme_{genero}"] = (
            matriz_generos[itens, j]
        )

    for j, genero in enumerate(generos):

        resultado[f"preferencia_{genero}"] = (
            preferencias[users, j]
        )

    resultado["afinidade_generos"] = (
        matriz_generos[itens]
        * preferencias[users]
    ).sum(axis=1)

    resultado["historico_usuario"] = np.log1p(
        [
            len(historico[int(u)])
            for u in users
        ]
    )

    return resultado

# ==================================================
# 6. CONFERIR FEATURES CONTRA CSV ORIGINAL
# ==================================================

print("\nConferindo características com CSV original...")

usuarios_csv = (
    dados["user_interno"].to_numpy().astype(int)
)

itens_csv = (
    dados["item_interno"].to_numpy().astype(int)
)

reconstruidas = construir_features(
    usuarios_csv,
    itens_csv
)

faltantes = [
    c for c in features
    if c not in reconstruidas.columns
]

if faltantes:
    raise ValueError(
        "Características não reconstruídas: "
        + str(faltantes)
    )

reconstruidas = reconstruidas[features]

diferenca_maxima = np.max(
    np.abs(
        reconstruidas.to_numpy(dtype=float)
        - X.to_numpy(dtype=float)
    )
)

print(
    "Maior diferença entre features:",
    f"{diferenca_maxima:.10f}"
)

if not np.allclose(
    reconstruidas.to_numpy(dtype=float),
    X.to_numpy(dtype=float),
    rtol=1e-5,
    atol=1e-6
):
    raise RuntimeError(
        "As características reconstruídas não "
        "correspondem ao experimento original. "
        "Interrompendo para evitar resultados inválidos."
    )

print("Características conferidas com sucesso!")

# ==================================================
# 7. DEFINIR HEAD E TAIL
# ==================================================

# Head = 30% dos filmes mais populares no treino
ranking_pop = sorted(
    range(1, n_items),
    key=lambda i: (
        -popularidade[i],
        i
    )
)

n_head = int(
    np.ceil((n_items - 1) * 0.30)
)

head = set(
    ranking_pop[:n_head]
)

# ==================================================
# 8. FIDELIDADE POR HEAD/TAIL
# ==================================================

print("\nCalculando fidelidade Head/Tail...")

dados_teste = dados.iloc[
    idx_teste
].copy()

dados_teste["surrogate_score"] = pred_teste

dados_teste["grupo"] = [
    "Head" if int(i) in head else "Tail"
    for i in dados_teste["item_interno"]
]

linhas_grupos = []

for grupo, df in dados_teste.groupby("grupo"):

    linhas_grupos.append({
        "grupo": grupo,
        "quantidade_pares": len(df),
        "mae": mean_absolute_error(
            df["bpr_score"],
            df["surrogate_score"]
        ),
        "r2": r2_score(
            df["bpr_score"],
            df["surrogate_score"]
        ),
    })

resultado_grupos = pd.DataFrame(
    linhas_grupos
)

# ==================================================
# 9. AVALIAÇÃO DEFINITIVA DE RANKING
# ==================================================

print("\nAvaliando catálogo elegível completo...")

usuarios_teste = np.unique(
    dados.iloc[idx_teste][
        "user_interno"
    ].to_numpy(dtype=int)
)

usuarios_teste = np.array([
    u for u in usuarios_teste
    if u > 0 and u < n_users
])

if MAX_USUARIOS is not None:

    quantidade = min(
        MAX_USUARIOS,
        len(usuarios_teste)
    )

    usuarios_teste = rng.choice(
        usuarios_teste,
        size=quantidade,
        replace=False
    )

resultados_usuarios = []

todos_itens = np.arange(
    1,
    n_items,
    dtype=int
)

for posicao, user in enumerate(
    usuarios_teste,
    start=1
):

    # Mesma exclusão usada na avaliação
    # comparativa BPR x MostPop
    vistos = (
        historico[user]
        | historico_valid[user]
    )

    candidatos = np.array([
        item for item in todos_itens
        if item not in vistos
    ], dtype=int)

    if len(candidatos) < 10:
        continue

    # Pontuações BPR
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
        )

    # Pontuações substituto
    usuarios_repetidos = np.full(
        len(candidatos),
        user,
        dtype=int
    )

    X_candidatos = construir_features(
        usuarios_repetidos,
        candidatos
    )[features]

    scores_substituto = surrogate.predict(
        X_candidatos
    )

    # Spearman
    spearman = spearmanr(
        scores_bpr,
        scores_substituto
    ).statistic

    # Top-10 do BPR
    indices_bpr = np.argsort(
        -scores_bpr,
        kind="stable"
    )[:10]

    top_bpr = set(
        candidatos[indices_bpr]
    )

    # Top-10 do substituto
    indices_substituto = np.argsort(
        -scores_substituto,
        kind="stable"
    )[:10]

    top_substituto = set(
        candidatos[indices_substituto]
    )

    overlap = (
        len(top_bpr & top_substituto) / 10
    )

    resultados_usuarios.append({
        "user_interno": int(user),
        "quantidade_candidatos": len(candidatos),
        "spearman": spearman,
        "top10_overlap": overlap,
        "mae_catalogo": mean_absolute_error(
            scores_bpr,
            scores_substituto
        ),
    })

    if (
        posicao % 25 == 0
        or posicao == len(usuarios_teste)
    ):
        print(
            f"Usuários avaliados: "
            f"{posicao}/{len(usuarios_teste)}"
        )

ranking_df = pd.DataFrame(
    resultados_usuarios
)

if ranking_df.empty:
    raise RuntimeError(
        "Nenhum usuário elegível para avaliação."
    )

# ==================================================
# 10. RESUMOS
# ==================================================

resumo_global = pd.DataFrame([{
    "mae": mae_global,
    "r2": r2_global,
    "pares_teste": len(X_teste),
    "maior_diferenca_features": diferenca_maxima,
}])

resumo_ranking = pd.DataFrame([{
    "usuarios_avaliados": len(ranking_df),
    "candidatos_medios": (
        ranking_df["quantidade_candidatos"].mean()
    ),
    "spearman_medio": (
        ranking_df["spearman"].mean()
    ),
    "top10_overlap_medio": (
        ranking_df["top10_overlap"].mean()
    ),
    "mae_catalogo_medio": (
        ranking_df["mae_catalogo"].mean()
    ),
}])

# ==================================================
# 11. SALVAR ARQUIVOS
# ==================================================

resumo_global.to_csv(
    SAIDA / "fidelidade_global.csv",
    index=False
)

resultado_grupos.to_csv(
    SAIDA / "fidelidade_head_tail.csv",
    index=False
)

ranking_df.to_csv(
    SAIDA / "fidelidade_ranking_por_usuario.csv",
    index=False
)

resumo_ranking.to_csv(
    SAIDA / "resumo_fidelidade_ranking.csv",
    index=False
)

# ==================================================
# 12. EXIBIR RESULTADOS
# ==================================================

print("\n=== FIDELIDADE GLOBAL ===")
print(
    resumo_global.to_string(index=False)
)

print("\n=== FIDELIDADE HEAD/TAIL ===")
print(
    resultado_grupos.to_string(index=False)
)

print("\n=== FIDELIDADE RANKING FINAL ===")
print(
    resumo_ranking.to_string(index=False)
)

print("\nResultados salvos em:")
print(SAIDA)

print("\nValidação final concluída!")
