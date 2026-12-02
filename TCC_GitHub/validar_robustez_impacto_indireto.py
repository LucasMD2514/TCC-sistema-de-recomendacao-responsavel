
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# ============================================================
# EXPERIMENTO: ROBUSTEZ ESTATÍSTICA DO IMPACTO INDIRETO
# TCC - Sistemas de recomendação responsáveis
# ============================================================

BASE = Path(__file__).resolve().parent

ENTRADA = BASE / "resultados_impacto_indireto"
SAIDA = BASE / "resultados_robustez_impacto_indireto"
SAIDA.mkdir(parents=True, exist_ok=True)

N_BOOT = 5000
SEED = 2020
CATALOGO = 1000

ARQUIVO_METRICAS = ENTRADA / "metricas_por_usuario.csv"
ARQUIVO_RECOMENDACOES = BASE / "resultados_mitigacao" / "recomendacoes_mitigacao.csv"

rng = np.random.default_rng(SEED)


def ler_csv(caminho):
    if not caminho.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {caminho}"
        )
    df = pd.read_csv(caminho)
    df.columns = df.columns.str.strip()
    return df


def encontrar_coluna(df, opcoes, descricao):
    for coluna in opcoes:
        if coluna in df.columns:
            return coluna

    raise ValueError(
        f"Não encontrei a coluna de {descricao}.\n"
        f"Colunas disponíveis: {list(df.columns)}"
    )


def normalizar_lambda(df):
    coluna = encontrar_coluna(
        df, ["lambda", "lambda_valor", "lambda_value"],
        "lambda"
    )
    df = df.copy()
    df["lambda"] = pd.to_numeric(df[coluna], errors="raise")
    return df


def bootstrap_pareado(diferencas, n_boot=N_BOOT):
    diferencas = np.asarray(diferencas, dtype=float)
    diferencas = diferencas[np.isfinite(diferencas)]

    if len(diferencas) == 0:
        raise ValueError("Nenhuma diferença válida encontrada.")

    n = len(diferencas)
    estimativas = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        indices = rng.integers(0, n, size=n)
        estimativas[b] = diferencas[indices].mean()

    return (
        float(diferencas.mean()),
        float(np.percentile(estimativas, 2.5)),
        float(np.percentile(estimativas, 97.5)),
    )


# ============================================================
# PARTE 1 - DIVERSIDADE E NOVIDADE
# ============================================================

print("\n[1/3] Carregando métricas por usuário...")

df = normalizar_lambda(ler_csv(ARQUIVO_METRICAS))

usuario_col = encontrar_coluna(
    df,
    ["user_interno", "user_id", "userId", "usuario", "user"],
    "usuário"
)

metricas = {
    "diversidade_generos": [
        "diversidade_generos", "diversidade", "genre_diversity"
    ],
    "novidade_popularidade": [
        "novidade_popularidade", "novidade", "novelty"
    ],
}

resultados_qualidade = []
pares_por_metrica = {}

for nome_metrica, alternativas in metricas.items():
    coluna = encontrar_coluna(df, alternativas, nome_metrica)

    dados = df[
        np.isclose(df["lambda"], 0.0)
        | np.isclose(df["lambda"], 1.0)
    ][[usuario_col, "lambda", coluna]].copy()

    if dados.duplicated([usuario_col, "lambda"]).any():
        raise ValueError(
            f"Há registros duplicados de usuário/lambda "
            f"para {nome_metrica}."
        )

    dados["cenario"] = np.where(
        np.isclose(dados["lambda"], 0.0), "original", "mitigado"
    )

    pares = dados.pivot(
        index=usuario_col,
        columns="cenario",
        values=coluna
    ).dropna(subset=["original", "mitigado"])

    if pares.empty:
        raise ValueError(
            f"Não há usuários pareados para {nome_metrica}."
        )

    pares["diferenca"] = pares["mitigado"] - pares["original"]
    pares_por_metrica[nome_metrica] = pares

    diferencas = pares["diferenca"].to_numpy()

    media, ic_inf, ic_sup = bootstrap_pareado(diferencas)

    if np.allclose(diferencas, 0, rtol=0, atol=0):
        p_valor = 1.0
    else:
        p_valor = float(
            wilcoxon(
                diferencas,
                zero_method="wilcox",
                alternative="two-sided",
                method="auto"
            ).pvalue
        )

    resultados_qualidade.append({
        "metrica": nome_metrica,
        "n_usuarios": len(pares),
        "media_original": pares["original"].mean(),
        "media_mitigado": pares["mitigado"].mean(),
        "diferenca_media": media,
        "ic95_inferior": ic_inf,
        "ic95_superior": ic_sup,
        "p_wilcoxon": p_valor
    })

df_qualidade = pd.DataFrame(resultados_qualidade)

df_qualidade.to_csv(
    SAIDA / "robustez_diversidade_novidade.csv",
    index=False
)

print("\n=== DIVERSIDADE E NOVIDADE ===")
print(df_qualidade.to_string(index=False))


# ============================================================
# PARTE 2 - CONCENTRAÇÃO DE EXPOSIÇÃO
# ============================================================

print("\n[2/3] Carregando recomendações...")

recs = normalizar_lambda(ler_csv(ARQUIVO_RECOMENDACOES))

user_col = encontrar_coluna(
    recs,
    ["user_interno", "user_id", "userId", "usuario", "user"],
    "usuário nas recomendações"
)

item_col = encontrar_coluna(
    recs, ["item_id", "itemId", "movieId", "filme_id"],
    "item"
)

recs = recs[
    np.isclose(recs["lambda"], 0.0)
    | np.isclose(recs["lambda"], 1.0)
].copy()

recs["cenario"] = np.where(
    np.isclose(recs["lambda"], 0.0), "original", "mitigado"
)

if recs[[user_col, item_col, "cenario"]].isna().any().any():
    raise ValueError("Existem usuários ou itens nulos nas recomendações.")

# Exigir exatamente dez recomendações por usuário e cenário.
contagens = recs.groupby(
    [user_col, "cenario"]
).size().unstack(fill_value=0)

usuarios_validos = contagens.index[
    (contagens.get("original", 0) == 10)
    & (contagens.get("mitigado", 0) == 10)
]

recs = recs[recs[user_col].isin(usuarios_validos)].copy()

# Garantir que cada item aparece no máximo uma vez por lista.
if recs.duplicated([user_col, "cenario", item_col]).any():
    raise ValueError("Há itens repetidos na lista Top-10 de algum usuário.")

usuarios = sorted(recs[user_col].unique())
itens = sorted(recs[item_col].unique())

if len(itens) > CATALOGO:
    raise ValueError(
        f"Foram encontrados {len(itens)} itens distintos, "
        f"acima do catálogo configurado ({CATALOGO})."
    )

if len(usuarios) == 0:
    raise ValueError("Não há usuários pareados nas recomendações.")

print(f"Usuários pareados: {len(usuarios)}")
print(f"Itens observados nas listas: {len(itens)}")
print(f"Catálogo de referência: {CATALOGO}")

mapa_usuarios = {u: i for i, u in enumerate(usuarios)}
mapa_itens = {item: i for i, item in enumerate(itens)}

# Matrizes usuário x item para reamostragem pareada.
# Os itens não recomendados recebem contagem zero.
matrizes = {}

for cenario in ["original", "mitigado"]:
    sub = recs[recs["cenario"] == cenario]

    matriz = np.zeros(
        (len(usuarios), len(itens)),
        dtype=np.int16
    )

    for usuario, item in zip(sub[user_col], sub[item_col]):
        matriz[
            mapa_usuarios[usuario],
            mapa_itens[item]
        ] += 1

    matrizes[cenario] = matriz

# Para calcular Gini, HHI e entropia é preciso preservar
# também os filmes com zero recomendações.
# Como o catálogo contém 1.000 filmes, os itens ausentes
# das duas listas são acrescentados implicitamente como zeros.

def metricas_concentracao(contagens_itens, n_catalogo=CATALOGO):
    valores = np.asarray(contagens_itens, dtype=float)

    if len(valores) > n_catalogo:
        raise ValueError("Contagens excedem o catálogo.")

    if len(valores) < n_catalogo:
        valores = np.pad(
            valores, (0, n_catalogo - len(valores))
        )

    total = valores.sum()

    if total <= 0:
        return np.nan, np.nan, np.nan

    valores_ordenados = np.sort(valores)
    n = len(valores_ordenados)

    gini = (
        2 * np.sum(
            np.arange(1, n + 1) * valores_ordenados
        ) / (n * total)
        - (n + 1) / n
    )

    probabilidades = valores / total

    hhi = np.sum(probabilidades ** 2)

    probabilidades_positivas = probabilidades[
        probabilidades > 0
    ]

    entropia = -np.sum(
        probabilidades_positivas
        * np.log2(probabilidades_positivas)
    )

    return float(gini), float(hhi), float(entropia)


nomes_concentracao = [
    "gini_exposicao",
    "hhi_exposicao",
    "entropia_exposicao"
]

original = matrizes["original"]
mitigado = matrizes["mitigado"]

valores_originais = metricas_concentracao(
    original.sum(axis=0)
)

valores_mitigados = metricas_concentracao(
    mitigado.sum(axis=0)
)

diferencas_boot = np.empty(
    (N_BOOT, len(nomes_concentracao)),
    dtype=float
)

n_usuarios = len(usuarios)

for b in range(N_BOOT):
    indices = rng.integers(
        0, n_usuarios, size=n_usuarios
    )

    # Mesmos usuários reamostrados em ambos os cenários.
    cont_original = original[indices].sum(axis=0)
    cont_mitigado = mitigado[indices].sum(axis=0)

    m_original = np.asarray(
        metricas_concentracao(cont_original)
    )

    m_mitigado = np.asarray(
        metricas_concentracao(cont_mitigado)
    )

    diferencas_boot[b] = m_mitigado - m_original

resultados_concentracao = []

for j, nome in enumerate(nomes_concentracao):
    dif = diferencas_boot[:, j]

    resultados_concentracao.append({
        "metrica": nome,
        "n_usuarios": n_usuarios,
        "valor_original": valores_originais[j],
        "valor_mitigado": valores_mitigados[j],
        "diferenca_observada": (
            valores_mitigados[j] - valores_originais[j]
        ),
        "ic95_inferior": np.percentile(dif, 2.5),
        "ic95_superior": np.percentile(dif, 97.5)
    })

df_concentracao = pd.DataFrame(
    resultados_concentracao
)

df_concentracao.to_csv(
    SAIDA / "robustez_concentracao.csv",
    index=False
)

print("\n=== CONCENTRAÇÃO DE EXPOSIÇÃO ===")
print(df_concentracao.to_string(index=False))


# ============================================================
# PARTE 3 - RESUMO E CONFIGURAÇÃO
# ============================================================

print("\n[3/3] Salvando configuração...")

configuracao = pd.DataFrame([{
    "bootstrap_repeticoes": N_BOOT,
    "semente": SEED,
    "nivel_confianca": 0.95,
    "catalogo": CATALOGO,
    "usuarios_pareados_concentracao": n_usuarios,
    "comparacao": "lambda_1.0_menos_lambda_0.0",
    "observacao": (
        "Bootstrap pareado por usuario. "
        "Wilcoxon bilateral para diversidade e novidade. "
        "Testes sem correcao para multiplas comparacoes."
    )
}])

configuracao.to_csv(
    SAIDA / "configuracao_experimento.csv",
    index=False
)

print("\nArquivos gerados:")
for arquivo in sorted(SAIDA.glob("*.csv")):
    print(" -", arquivo.name)

print("\nEXPERIMENTO FINALIZADO COM SUCESSO!")
