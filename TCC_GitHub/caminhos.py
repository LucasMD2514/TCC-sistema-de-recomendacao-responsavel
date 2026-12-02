"""Seleção explícita de checkpoint local confiável."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent

def checkpoint_bpr():
    valor = os.environ.get("BPR_CHECKPOINT")
    if valor:
        caminho = Path(valor).expanduser()
        if not caminho.is_absolute():
            caminho = BASE / caminho
    else:
        candidatos = sorted((BASE / "saved").glob("BPR-*.pth"))
        if len(candidatos) != 1:
            raise RuntimeError("Coloque um único checkpoint BPR em saved/ ou defina BPR_CHECKPOINT.")
        caminho = candidatos[0]
    if not caminho.is_file():
        raise FileNotFoundError(caminho)
    return caminho.resolve()
