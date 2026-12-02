from pathlib import Path

PASTA = Path(__file__).resolve().parent

import pandas as pd
import numpy as np

# 1. Carregar dados (Ajuste o caminho se necessário)
print("Carregando arquivos...")
ratings = pd.read_csv(PASTA / 'ratings.csv')
movies = pd.read_csv(PASTA / 'movies.csv')

# 2. Filtrar para criar um dataset leve (ex: top 1.000 usuários e top 1.000 filmes)
top_users = ratings['userId'].value_counts().head(1000).index
top_movies = ratings['movieId'].value_counts().head(1000).index

df_sample = ratings[(ratings['userId'].isin(top_users)) & (ratings['movieId'].isin(top_movies))].copy()

# Criar coluna binária de interação (1 se rating >= 4.0, 0 caso contrário)
df_sample['label'] = (df_sample['rating'] >= 4.0).astype(int)

# Mesclar com gêneros
df_sample = df_sample.merge(movies[['movieId', 'genres']], on='movieId', how='left')

# Salvar amostra CSV para Fairlearn e SHAP
df_sample.to_csv(PASTA / 'movielens_sample.csv', index=False)
print(f"Amostra criada com {len(df_sample)} interações. Salvo em 'movielens_sample.csv'.")

# 3. Formatar para o RecBole (Formato .inter)
recbole_df = df_sample[['userId', 'movieId', 'rating', 'timestamp']].copy()
recbole_df.columns = ['user_id:token', 'item_id:token', 'rating:float', 'timestamp:float']
recbole_df.to_csv(PASTA / 'sample_recbole.inter', sep='\t', index=False)
print("Arquivo 'sample_recbole.inter' criado com sucesso!")