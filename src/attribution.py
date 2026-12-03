"""Mapa de calor de palavras por oclusão.

Para cada mensagem, remove uma palavra por vez e mede quanto a chance de "tóxica"
muda, em log-odds: delta = logit(p da mensagem inteira) - logit(p sem a palavra).
Delta positivo: a palavra empurra o modelo para "tóxica"; negativo: para "não tóxica".
O log-odds evita o efeito de saturação: com p = 0,998, tirar um palavrão pode baixar
para 0,99, quase nada em probabilidade, mas uma queda real de confiança.
É um método simples e independente de arquitetura, o que permite comparar o RoBERTa
ajustado com o toxic-bert sem ajuste fino nas mesmas mensagens.

Uso:  python attribution.py     ->  outputs/attribution/word_occlusion.csv
"""
import numpy as np
import pandas as pd

from config import OUTPUTS_DIR
from inference import load_models

MESSAGES = [
    "STUPID FUCKING LAG",
    "you are so bad uninstall",
    "report jungle he is feeding",
    "this lee sin sucks",
    "gg ez noobs",
    "wtf is this game",
]
KEYS = ("roberta", "toxicbert_ft", "toxic-bert")


def occlusion(model, message):
    words = message.split()
    variants = [message] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    p = np.asarray(model.predict_proba(variants), dtype=float)
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    return [{"word": w, "pos": i, "p_full": float(p[0]), "p_without": float(p[i + 1]),
             "delta": float(logit[0] - logit[i + 1])} for i, w in enumerate(words)]


def main():
    models = [m for m in load_models(include_baseline=True) if m.key in KEYS]
    rows = []
    for msg_id, message in enumerate(MESSAGES):
        for m in models:
            for r in occlusion(m, message):
                rows.append({"msg_id": msg_id, "message": message, "model": m.key, **r})
    out = OUTPUTS_DIR / "attribution"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "word_occlusion.csv", index=False, encoding="utf-8")
    view = df.assign(cell=df.word + " " + df.delta.round(2).astype(str))
    print(view.groupby(["msg_id", "model"]).agg(p=("p_full", "first"), words=("cell", " | ".join)).to_string())


if __name__ == "__main__":
    main()
