
from pathlib import Path
import numpy as np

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
    if not hasattr(np, nome):
        setattr(np, nome, tipo)

from recbole.quick_start import run_recbole

PASTA = Path(__file__).resolve().parent

arquivo = (
    PASTA
    / "sample_bpr_final"
    / "sample_bpr_final.inter"
)

if not arquivo.exists():
    raise FileNotFoundError(
        f"Arquivo não encontrado: {arquivo}"
    )

config = {
    "data_path": str(PASTA),
    "dataset": "sample_bpr_final",
    "model": "BPR",

    "USER_ID_FIELD": "user_id",
    "ITEM_ID_FIELD": "item_id",
    "TIME_FIELD": "timestamp",

    "load_col": {
        "inter": [
            "user_id",
            "item_id",
            "timestamp",
        ]
    },

    # Reprodutibilidade
    "seed": 2020,
    "reproducibility": True,
    "use_gpu": False,

    # Treinamento
    "epochs": 10,
    "train_batch_size": 2048,
    "learning_rate": 0.001,
    "embedding_size": 64,

    # Avaliação
    "eval_args": {
        "split": {
            "RS": [0.8, 0.1, 0.1]
        },
        "group_by": "user",
        "order": "RO",
        "mode": "full",
    },

    "metrics": [
        "Recall",
        "NDCG",
        "Precision",
    ],
    "topk": [10],
    "valid_metric": "NDCG@10",

    # Preservar usuários com interações
    "user_inter_num_interval": "[1,inf)",

    # Salvar o modelo treinado
    "save_model": True,
    "checkpoint_dir": str(PASTA / "saved"),
}

print("=== TREINAMENTO BPR FINAL ===")
print("Base:", arquivo)
print("Iniciando treinamento...")

resultado = run_recbole(
    model="BPR",
    dataset="sample_bpr_final",
    config_dict=config,
)

print("\n=== RESULTADOS ===")
print("Melhor validação:")
print(resultado["best_valid_result"])

print("\nResultado do teste:")
print(resultado["test_result"])

print("\nTreinamento concluído!")
