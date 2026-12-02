
from pathlib import Path
import pandas as pd

PASTA = Path(__file__).resolve().parent

entrada = PASTA / "movielens_sample.csv"
pasta_saida = PASTA / "sample_bpr_final"
pasta_saida.mkdir(parents=True, exist_ok=True)

saida = pasta_saida / "sample_bpr_final.inter"

df = pd.read_csv(entrada)

# Apenas avaliações positivas
positivas = df.loc[
    df["rating"] >= 4.0,
    ["userId", "movieId", "timestamp"]
].copy()

# Formato esperado pelo RecBole
positivas = positivas.rename(columns={
    "userId": "user_id:token",
    "movieId": "item_id:token",
    "timestamp": "timestamp:float"
})

positivas.to_csv(
    saida,
    sep="\t",
    index=False
)

print("=== BASE BPR FINAL ===")
print("Interações positivas:", len(positivas))
print(
    "Usuários distintos:",
    positivas["user_id:token"].nunique()
)
print(
    "Filmes distintos:",
    positivas["item_id:token"].nunique()
)
print("Arquivo salvo em:", saida)
