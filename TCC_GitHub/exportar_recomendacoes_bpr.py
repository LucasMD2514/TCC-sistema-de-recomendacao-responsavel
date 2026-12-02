
from pathlib import Path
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
        existe = nome in np.__dict__
    if not existe:
        setattr(np, nome, tipo)

from recbole.quick_start import load_data_and_model
from recbole.data.interaction import Interaction

PASTA = Path(__file__).resolve().parent

# Localizar o checkpoint salvo pelo RecBole
from caminhos import checkpoint_bpr

modelo_path = checkpoint_bpr()

print("Modelo encontrado:", modelo_path)

# Carregar checkpoint, modelo e dataset
config, model, dataset, train_data, valid_data, test_data = (
    load_data_and_model(model_file=str(modelo_path))
)

model.eval()

user_field = config["USER_ID_FIELD"]
item_field = config["ITEM_ID_FIELD"]

n_users = dataset.user_num
n_items = dataset.item_num

print("Usuários internos:", n_users)
print("Itens internos:", n_items)

# Recuperar interações conhecidas no treinamento
# Atenção: esse conjunto não inclui validação e teste.
interacoes_treino = {}

for usuario, item in zip(
    train_data.dataset.inter_feat[user_field].numpy(),
    train_data.dataset.inter_feat[item_field].numpy()
):
    interacoes_treino.setdefault(
        int(usuario), set()
    ).add(int(item))

resultados = []

with torch.no_grad():
    for user_id in range(1, n_users):

        # Pontuação para todos os itens
        interaction = Interaction({
            user_field: torch.tensor(
                [user_id],
                dtype=torch.long
            )
        }).to(config["device"])

        scores = model.full_sort_predict(
            interaction
        ).reshape(-1).detach().cpu().numpy()

        # Excluir identificador reservado
        scores[0] = -np.inf

        # Excluir filmes vistos no treinamento
        for item_id in interacoes_treino.get(
            user_id, set()
        ):
            scores[item_id] = -np.inf

        # Selecionar Top-10
        top_items = np.argsort(scores)[::-1][:10]

        usuario_original = dataset.id2token(
            user_field, user_id
        )

        for posicao, item_id in enumerate(
            top_items, start=1
        ):
            item_original = dataset.id2token(
                item_field, int(item_id)
            )

            resultados.append({
                "userId": usuario_original,
                "movieId": item_original,
                "rank": posicao,
                "bpr_score": float(scores[item_id])
            })

df = pd.DataFrame(resultados)

saida = PASTA / "recomendacoes_bpr_top10.csv"
df.to_csv(saida, index=False)

print("\n=== EXPORTAÇÃO CONCLUÍDA ===")
print("Total de recomendações:", len(df))
print("Usuários:", df["userId"].nunique())
print("Filmes recomendados:", df["movieId"].nunique())
print("Arquivo salvo:", saida)
print("\nPrimeiras recomendações:")
print(df.head(10))
