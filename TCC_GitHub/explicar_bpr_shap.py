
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

import shap
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. CONFIGURAÇÃO
# --------------------------------------------------

BASE = Path(__file__).resolve().parent

from caminhos import checkpoint_bpr

MODELO = checkpoint_bpr()
MOVIES = BASE / "movies.csv"

SAIDA = BASE / "resultados_shap"
SAIDA.mkdir(parents=True, exist_ok=True)

SEED = 2020
N_PARES = 40000
N_ARVORES = 100
N_SHAP = 300

rng = np.random.default_rng(SEED)

if not MODELO.exists():
    raise FileNotFoundError(MODELO)

if not MOVIES.exists():
    raise FileNotFoundError(
        f"Arquivo não encontrado: {MOVIES}"
    )

# --------------------------------------------------
# 2. CARREGAR BPR
# --------------------------------------------------

print("Carregando BPR...")

config, model, dataset, train_data, valid_data, test_data = (
    load_data_and_model(model_file=str(MODELO))
)

model.eval()
device = next(model.parameters()).device

uf = config["USER_ID_FIELD"]
itf = config["ITEM_ID_FIELD"]

n_users = dataset.user_num
n_items = dataset.item_num

# --------------------------------------------------
# 3. CARREGAR METADADOS DOS FILMES
# --------------------------------------------------

movies = pd.read_csv(
    MOVIES,
    dtype={"movieId": str}
)

if not {"movieId", "genres"}.issubset(movies.columns):
    raise ValueError(
        "movies.csv deve conter movieId e genres."
    )

movies = movies.drop_duplicates("movieId")

generos = sorted({
    genero
    for texto in movies["genres"].fillna("")
    for genero in texto.split("|")
    if genero and genero != "(no genres listed)"
})

mapa_generos = {
    str(linha.movieId): set(
        str(linha.genres).split("|")
    )
    for linha in movies.itertuples()
}

# Matriz item x gênero
matriz_generos = np.zeros(
    (n_items, len(generos)),
    dtype=np.float32
)

for item in range(1, n_items):
    movie_id = str(dataset.id2token(itf, item))
    gs = mapa_generos.get(movie_id, set())

    for j, genero in enumerate(generos):
        matriz_generos[item, j] = int(genero in gs)

# --------------------------------------------------
# 4. INTERAÇÕES EXCLUSIVAMENTE DE TREINO
# --------------------------------------------------

inter = train_data.dataset.inter_feat

users_train = inter[uf].numpy().astype(int)
items_train = inter[itf].numpy().astype(int)

popularidade = np.bincount(
    items_train,
    minlength=n_items
).astype(np.float32)

historico = defaultdict(set)

for u, i in zip(users_train, items_train):
    if u > 0 and i > 0:
        historico[u].add(i)

# Preferência de gêneros calculada a partir
# dos filmes positivos no treino de cada usuário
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

# --------------------------------------------------
# 5. AMOSTRAR PARES USUÁRIO–FILME
# --------------------------------------------------

# Cada usuário terá aproximadamente a mesma
# quantidade de pares na amostra.
# Os filmes são sorteados do catálogo completo.

usuarios_validos = np.array(
    sorted(historico.keys()),
    dtype=int
)

usuarios_amostrados = rng.choice(
    usuarios_validos,
    size=N_PARES,
    replace=True
)

itens_amostrados = rng.integers(
    low=1,
    high=n_items,
    size=N_PARES
)

# --------------------------------------------------
# 6. PONTUAÇÕES ORIGINAIS DO BPR
# --------------------------------------------------

print("Calculando pontuações do BPR...")

pontuacoes = np.empty(
    N_PARES,
    dtype=np.float32
)

BATCH = 2048

with torch.no_grad():
    for inicio in range(0, N_PARES, BATCH):
        fim = min(inicio + BATCH, N_PARES)

        batch = Interaction({
            uf: torch.tensor(
                usuarios_amostrados[inicio:fim],
                dtype=torch.long,
                device=device
            ),
            itf: torch.tensor(
                itens_amostrados[inicio:fim],
                dtype=torch.long,
                device=device
            ),
        })

        scores = model.predict(batch)

        pontuacoes[inicio:fim] = (
            scores.detach().cpu().numpy().reshape(-1)
        )

# --------------------------------------------------
# 7. CARACTERÍSTICAS INTERPRETÁVEIS
# --------------------------------------------------

print("Construindo características...")

dados = pd.DataFrame({
    "user_interno": usuarios_amostrados,
    "item_interno": itens_amostrados,
    "popularidade_treino": np.log1p(
        popularidade[itens_amostrados]
    ),
    "quantidade_generos": (
        matriz_generos[itens_amostrados].sum(axis=1)
    ),
    "bpr_score": pontuacoes,
})

# Características dos filmes
for j, genero in enumerate(generos):
    dados[f"filme_{genero}"] = (
        matriz_generos[itens_amostrados, j]
    )

# Preferências dos usuários
for j, genero in enumerate(generos):
    dados[f"preferencia_{genero}"] = (
        preferencias[usuarios_amostrados, j]
    )

# Afinidade entre o gênero do filme e o
# histórico de gêneros do usuário
afinidade = (
    matriz_generos[itens_amostrados]
    * preferencias[usuarios_amostrados]
).sum(axis=1)

dados["afinidade_generos"] = afinidade

# Número de interações positivas do usuário
dados["historico_usuario"] = np.log1p([
    len(historico[u])
    for u in usuarios_amostrados
])

dados.to_csv(
    SAIDA / "pares_bpr_para_shap.csv",
    index=False
)

# --------------------------------------------------
# 8. DIVISÃO POR USUÁRIO
# --------------------------------------------------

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

# --------------------------------------------------
# 9. TREINAR MODELO SUBSTITUTO
# --------------------------------------------------

print("Treinando Random Forest substituto...")

surrogate = RandomForestRegressor(
    n_estimators=N_ARVORES,
    max_depth=12,
    min_samples_leaf=5,
    max_features=0.8,
    random_state=SEED,
    n_jobs=-1
)

surrogate.fit(X_treino, y_treino)

predicoes = surrogate.predict(X_teste)

mae = mean_absolute_error(
    y_teste,
    predicoes
)

r2 = r2_score(
    y_teste,
    predicoes
)

print("\n=== FIDELIDADE DO SUBSTITUTO ===")
print(f"MAE: {mae:.6f}")
print(f"R²: {r2:.6f}")

pd.DataFrame({
    "bpr_score": y_teste.to_numpy(),
    "surrogate_score": predicoes,
}).to_csv(
    SAIDA / "fidelidade_substituto.csv",
    index=False
)

# --------------------------------------------------
# 10. SHAP
# --------------------------------------------------

print("\nCalculando SHAP...")

amostra_shap = X_teste.sample(
    n=min(N_SHAP, len(X_teste)),
    random_state=SEED
)

explainer = shap.TreeExplainer(surrogate)

shap_values = explainer.shap_values(
    amostra_shap
)

plt.figure(figsize=(11, 8))

shap.summary_plot(
    shap_values,
    amostra_shap,
    show=False,
    max_display=20
)

plt.tight_layout()
plt.savefig(
    SAIDA / "shap_summary.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

plt.figure(figsize=(11, 8))

shap.summary_plot(
    shap_values,
    amostra_shap,
    plot_type="bar",
    show=False,
    max_display=20
)

plt.tight_layout()
plt.savefig(
    SAIDA / "shap_importancia.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

importancia = pd.DataFrame({
    "caracteristica": features,
    "importancia_shap": (
        np.abs(shap_values).mean(axis=0)
    ),
}).sort_values(
    "importancia_shap",
    ascending=False
)

importancia.to_csv(
    SAIDA / "importancia_shap.csv",
    index=False
)

print("\n=== TOP 15 CARACTERÍSTICAS ===")
print(importancia.head(15).to_string(index=False))

print("\nArquivos salvos em:", SAIDA)
print("\nExperimento SHAP concluído!")
