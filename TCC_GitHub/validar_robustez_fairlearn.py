
from pathlib import Path
import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame

# ============================================================
# CONFIGURACAO
# ============================================================

BASE = Path(__file__).resolve().parent

SAIDA = BASE / "resultados_robustez_fairlearn"
SAIDA.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 5000
SEMENTE = 2020
rng = np.random.default_rng(SEMENTE)

GRUPOS = [
    "Baixa atividade",
    "Media atividade",
    "Alta atividade",
]

METRICAS = [
    "precision@10",
    "recall@10",
    "ndcg@10",
    "diversidade_generos",
    "novidade_popularidade",
]

print("=" * 70)
print("VALIDACAO ESTATISTICA DAS DISPARIDADES - FAIRLEARN")
print("=" * 70)

# ============================================================
# 1. CARREGAR OS DADOS
# ============================================================

print("\n[1/6] Carregando dados...")

atividade = pd.read_csv(
    BASE / "resultados_fairlearn"
    / "grupos_atividade.csv"
)

qualidade = pd.read_csv(
    BASE / "resultados_mitigacao"
    / "metricas_por_usuario.csv"
)

impacto = pd.read_csv(
    BASE / "resultados_impacto_indireto"
    / "metricas_por_usuario.csv"
)

# Manter apenas os dois cenarios comparados
qualidade = qualidade[
    np.isclose(qualidade["lambda"], 0.0)
    | np.isclose(qualidade["lambda"], 1.0)
].copy()

impacto = impacto[
    np.isclose(impacto["lambda"], 0.0)
    | np.isclose(impacto["lambda"], 1.0)
].copy()

# Padronizar lambda
for tabela in [qualidade, impacto]:
    tabela["lambda"] = (
        np.where(
            np.isclose(tabela["lambda"], 0.0),
            0,
            1
        )
    )

# Verificar duplicidades antes dos merges
for nome, tabela in [
    ("qualidade", qualidade),
    ("impacto", impacto),
]:
    duplicados = tabela.duplicated(
        ["user_interno", "lambda"]
    ).sum()

    if duplicados:
        raise ValueError(
            f"{nome}: {duplicados} registros duplicados."
        )

if atividade["user_interno"].duplicated().any():
    raise ValueError(
        "Existem usuarios duplicados em grupos_atividade.csv."
    )

df = qualidade.merge(
    impacto,
    on=["user_interno", "lambda"],
    how="inner",
    validate="one_to_one"
)

df = df.merge(
    atividade[
        ["user_interno", "grupo_atividade"]
    ],
    on="user_interno",
    how="inner",
    validate="many_to_one"
)

# ============================================================
# 2. VERIFICAR INTEGRIDADE
# ============================================================

print("[2/6] Verificando integridade...")

usuarios_0 = set(
    df.loc[df["lambda"] == 0, "user_interno"]
)

usuarios_1 = set(
    df.loc[df["lambda"] == 1, "user_interno"]
)

if usuarios_0 != usuarios_1:
    raise ValueError(
        "Os usuarios de lambda=0 e lambda=1 "
        "nao sao exatamente os mesmos."
    )

if len(usuarios_0) != 999:
    raise ValueError(
        f"Esperados 999 usuarios, encontrados "
        f"{len(usuarios_0)}."
    )

if len(df) != 1998:
    raise ValueError(
        f"Esperadas 1998 linhas, encontradas {len(df)}."
    )

if df[METRICAS].isna().any().any():
    raise ValueError(
        "Foram encontrados valores ausentes nas metricas."
    )

if not np.isfinite(
    df[METRICAS].to_numpy(dtype=float)
).all():
    raise ValueError(
        "Foram encontrados valores nao finitos."
    )

grupos_encontrados = set(
    df["grupo_atividade"].astype(str).unique()
)

if grupos_encontrados != set(GRUPOS):
    raise ValueError(
        f"Grupos inesperados: {grupos_encontrados}"
    )

contagens = (
    df[df["lambda"] == 0]
    .groupby("grupo_atividade")["user_interno"]
    .nunique()
)

print("\nUsuarios por grupo:")
print(contagens.to_string())

print("\nUsuarios pareados:", len(usuarios_0))
print("Registros totais:", len(df))

# ============================================================
# 3. ORGANIZAR MATRIZES PAREADAS
# ============================================================

print("\n[3/6] Preparando matrizes pareadas...")

# Cada linha representa um usuario.
# Cada coluna representa uma metrica.
matrizes = {}

for grupo in GRUPOS:

    sub = df[
        df["grupo_atividade"].astype(str) == grupo
    ].copy()

    original = (
        sub[sub["lambda"] == 0]
        .set_index("user_interno")
        .sort_index()
    )

    mitigado = (
        sub[sub["lambda"] == 1]
        .set_index("user_interno")
        .sort_index()
    )

    if not original.index.equals(mitigado.index):
        raise ValueError(
            f"Pareamento incorreto no grupo {grupo}."
        )

    matrizes[grupo] = {
        0: original[METRICAS].to_numpy(dtype=float),
        1: mitigado[METRICAS].to_numpy(dtype=float),
    }

# ============================================================
# 4. FAIRLEARN: DISPARIDADES OBSERVADAS
# ============================================================

print("[4/6] Calculando disparidades observadas...")

def media(y_true, y_pred):
    return float(np.mean(y_pred))


def disparidade_fairlearn(valores, grupos):
    frame = MetricFrame(
        metrics=media,
        y_true=np.zeros(len(valores)),
        y_pred=np.asarray(valores, dtype=float),
        sensitive_features=np.asarray(grupos),
    )

    return float(
        frame.difference(method="between_groups")
    )


linhas_observadas = []

for j, metrica in enumerate(METRICAS):

    valores_0 = []
    valores_1 = []
    etiquetas = []

    for grupo in GRUPOS:

        a = matrizes[grupo][0][:, j]
        b = matrizes[grupo][1][:, j]

        valores_0.extend(a)
        valores_1.extend(b)
        etiquetas.extend([grupo] * len(a))

    d0 = disparidade_fairlearn(
        valores_0, etiquetas
    )

    d1 = disparidade_fairlearn(
        valores_1, etiquetas
    )

    linhas_observadas.append({
        "metrica": metrica,
        "disparidade_original": d0,
        "disparidade_mitigada": d1,
        "mudanca_observada": d1 - d0,
    })

observadas = pd.DataFrame(linhas_observadas)

# ============================================================
# 5. BOOTSTRAP PAREADO E ESTRATIFICADO
# ============================================================

print(
    f"[5/6] Executando {N_BOOTSTRAP} "
    "reamostragens bootstrap..."
)

# Guardar as mudancas de disparidade em cada repeticao
mudancas = np.empty(
    (N_BOOTSTRAP, len(METRICAS)),
    dtype=float
)

# Guardar tambem o efeito medio por grupo
mudancas_grupos = {
    grupo: np.empty(
        (N_BOOTSTRAP, len(METRICAS)),
        dtype=float
    )
    for grupo in GRUPOS
}

for b in range(N_BOOTSTRAP):

    medias_0 = []
    medias_1 = []

    for grupo in GRUPOS:

        a = matrizes[grupo][0]
        c = matrizes[grupo][1]

        n = len(a)

        # Mesmos indices para original e mitigado:
        # preserva o pareamento.
        indices = rng.integers(
            low=0,
            high=n,
            size=n
        )

        amostra_0 = a[indices]
        amostra_1 = c[indices]

        media_0 = amostra_0.mean(axis=0)
        media_1 = amostra_1.mean(axis=0)

        medias_0.append(media_0)
        medias_1.append(media_1)

        mudancas_grupos[grupo][b, :] = (
            amostra_1 - amostra_0
        ).mean(axis=0)

    medias_0 = np.stack(medias_0, axis=0)
    medias_1 = np.stack(medias_1, axis=0)

    # Diferenca entre maior e menor media.
    # Equivale a difference(method="between_groups")
    # do MetricFrame para a metrica de media.
    disp_0 = (
        medias_0.max(axis=0)
        - medias_0.min(axis=0)
    )

    disp_1 = (
        medias_1.max(axis=0)
        - medias_1.min(axis=0)
    )

    mudancas[b, :] = disp_1 - disp_0

    if (b + 1) % 1000 == 0:
        print(
            f"  {b + 1}/{N_BOOTSTRAP} "
            "reamostragens concluidas"
        )

# ============================================================
# 6. INTERVALOS DE CONFIANCA E RESULTADOS
# ============================================================

print("[6/6] Calculando intervalos de confianca...")

resultados = []

for j, metrica in enumerate(METRICAS):

    linha = observadas[
        observadas["metrica"] == metrica
    ].iloc[0]

    inferior, superior = np.percentile(
        mudancas[:, j],
        [2.5, 97.5]
    )

    if superior < 0:
        interpretacao = "Reducao consistente"
    elif inferior > 0:
        interpretacao = "Aumento consistente"
    else:
        interpretacao = "IC inclui zero"

    resultados.append({
        "metrica": metrica,
        "disparidade_original": linha[
            "disparidade_original"
        ],
        "disparidade_mitigada": linha[
            "disparidade_mitigada"
        ],
        "mudanca_observada": linha[
            "mudanca_observada"
        ],
        "ic95_inferior": inferior,
        "ic95_superior": superior,
        "interpretacao": interpretacao,
    })

resultado_df = pd.DataFrame(resultados)

resultado_df.to_csv(
    SAIDA / "robustez_disparidades.csv",
    index=False
)

observadas.to_csv(
    SAIDA / "disparidades_observadas.csv",
    index=False
)

# Efeitos medios por grupo com IC95%
resultados_grupos = []

for grupo in GRUPOS:

    a = matrizes[grupo][0]
    c = matrizes[grupo][1]

    efeito_observado = (c - a).mean(axis=0)

    for j, metrica in enumerate(METRICAS):

        inferior, superior = np.percentile(
            mudancas_grupos[grupo][:, j],
            [2.5, 97.5]
        )

        resultados_grupos.append({
            "grupo_atividade": grupo,
            "metrica": metrica,
            "media_original": a[:, j].mean(),
            "media_mitigada": c[:, j].mean(),
            "mudanca_media": efeito_observado[j],
            "ic95_inferior": inferior,
            "ic95_superior": superior,
        })

grupos_df = pd.DataFrame(resultados_grupos)

grupos_df.to_csv(
    SAIDA / "robustez_efeitos_por_grupo.csv",
    index=False
)

configuracao = pd.DataFrame([{
    "metodo": "Bootstrap pareado estratificado",
    "reamostragens": N_BOOTSTRAP,
    "semente": SEMENTE,
    "nivel_confianca": 0.95,
    "usuarios": len(usuarios_0),
    "grupos": len(GRUPOS),
    "lambda_original": 0,
    "lambda_mitigada": 1,
}])

configuracao.to_csv(
    SAIDA / "configuracao_experimento.csv",
    index=False
)

print("\n" + "=" * 70)
print("ROBUSTEZ DAS DISPARIDADES ENTRE GRUPOS")
print("=" * 70)

print(
    resultado_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n" + "=" * 70)
print("EFEITOS DA MITIGACAO POR GRUPO")
print("=" * 70)

print(
    grupos_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nArquivos gerados:")

for arquivo in sorted(SAIDA.glob("*.csv")):
    print(" -", arquivo.name)

print("\nVALIDACAO FAIRLEARN FINALIZADA!")
