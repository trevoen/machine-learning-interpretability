"""LIME por palavra numa amostra do teste oficial, comparado com SHAP e oclusão.

Amostra: as 280 mensagens tóxicas do teste + 220 não tóxicas sorteadas (seed fixa).
Para cada mensagem o LIME apaga palavras ao acaso (NUM_SAMPLES variações), pondera
cada variação pela proximidade da original e ajusta uma regressão linear: o peso de
cada palavra é a explicação. A saída explicada é o mesmo log-odds de "tóxica" do
SHAP, para que os métodos sejam comparáveis.

Concordância entre métodos (por mensagem, depois média por modelo):
- top-1: a palavra mais importante (maior |atribuição|) é a mesma (mensagens com >= 2 palavras);
- Spearman: correlação dos rankings das palavras (mensagens com >= 3 palavras);
- sinal: fração das palavras em que os dois métodos concordam na direção.

Precisa do SHAP pronto (explain_shap.py).
Uso:  python explain_lime.py   ->  outputs/interpretability/lime/
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer
from scipy.stats import spearmanr

from config import LABEL_COL, RANDOM_SEED, TEXT_COL
from explain_utils import OUT_DIR, LogOddsScorer, load_explain_models, load_test, on_gpu, words_of

LIME_DIR = OUT_DIR / "lime"
SHAP_DIR = OUT_DIR / "shap"
NUM_SAMPLES = 500
N_NONTOXIC = 220


def sample_ids(test_df):
    toxic = test_df.index[test_df[LABEL_COL] == 1]
    rng = np.random.default_rng(RANDOM_SEED)
    nontoxic = rng.choice(test_df.index[test_df[LABEL_COL] == 0], N_NONTOXIC, replace=False)
    return np.sort(np.concatenate([toxic, nontoxic]))


def explain_model(model, test_df, ids):
    scorer = LogOddsScorer(model)

    def classifier_fn(texts):
        # o LIME deixa espaços duplos/nas pontas ao apagar palavras; o tokenizador do
        # RoBERTa trataria isso como tokens extras, então o texto é normalizado (como no SHAP)
        z = scorer([" ".join(t.split()) for t in texts])
        return np.column_stack([-z, z])  # a coluna 1 ("tóxica") é a explicada

    # bow=True: apagar uma palavra remove o texto dela (mesma convenção do SHAP);
    # repetições da mesma palavra viram uma só variável.
    explainer = LimeTextExplainer(class_names=["não tóxica", "tóxica"], bow=True,
                                  split_expression=lambda s: s.split(), feature_selection="none",
                                  random_state=RANDOM_SEED)
    rows = []
    for msg_id in ids:
        text = test_df[TEXT_COL].iat[msg_id]
        words = words_of(text)
        exp = explainer.explain_instance(text, classifier_fn, labels=(1,), num_features=len(set(words)),
                                         num_samples=NUM_SAMPLES)
        idx = exp.domain_mapper.indexed_string
        weight = {idx.word(i): w for i, w in exp.as_map()[1]}
        for pos, w in enumerate(words):
            rows.append({"msg_id": msg_id, "label": int(test_df[LABEL_COL].iat[msg_id]), "pos": pos,
                         "word": w, "lime": weight.get(w, 0.0), "lime_r2": exp.score})
    return pd.DataFrame(rows)


def agreement(df, a, b):
    top1, rho, sign = [], [], []
    for _, d in df.groupby("msg_id"):
        x, y = d[a].to_numpy(), d[b].to_numpy()
        if len(d) >= 2:
            top1.append(np.argmax(np.abs(x)) == np.argmax(np.abs(y)))
        if len(d) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
            rho.append(spearmanr(x, y).statistic)
        nz = (np.abs(x) > 1e-3) & (np.abs(y) > 1e-3)
        if nz.any():
            sign.append(np.mean(np.sign(x[nz]) == np.sign(y[nz])))
    return {"pair": f"{a} x {b}", "top1_agreement": np.mean(top1), "n_top1": len(top1),
            "spearman_mean": np.mean(rho), "n_spearman": len(rho), "sign_agreement": np.mean(sign)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="refaz modelos já salvos")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    LIME_DIR.mkdir(parents=True, exist_ok=True)

    test_df = load_test()
    ids = sample_ids(test_df)
    models = load_explain_models()
    for m in models:
        out = LIME_DIR / f"{m.key}_values.csv"
        if out.exists() and not args.force:
            print(f"[{m.key}] já pronto, pulando.")
            continue
        t0 = time.time()
        with on_gpu(m):
            explain_model(m, test_df, ids).to_csv(out, index=False, encoding="utf-8")
        print(f"[{m.key}] {len(ids)} mensagens em {time.time() - t0:.0f}s")

    rows = []
    for m in models:
        lime_df = pd.read_csv(LIME_DIR / f"{m.key}_values.csv")
        shap_df = pd.read_csv(SHAP_DIR / f"{m.key}_values.csv")[["msg_id", "pos", "shap", "occlusion"]]
        df = lime_df.merge(shap_df, on=["msg_id", "pos"], how="left")
        assert df.shap.notna().all(), "SHAP faltando para alguma mensagem da amostra"
        for a, b in [("shap", "lime"), ("shap", "occlusion"), ("lime", "occlusion")]:
            for subset, d in [("todas", df), ("tóxicas", df[df.label == 1])]:
                rows.append({"model": m.key, "messages": subset, **agreement(d, a, b),
                             "lime_r2_mean": lime_df.groupby("msg_id").lime_r2.first().mean()})
    agree = pd.DataFrame(rows)
    agree.to_csv(LIME_DIR / "agreement.csv", index=False, encoding="utf-8")

    pd.set_option("display.width", 200)
    keys = [m.key for m in models]
    for metric in ["top1_agreement", "spearman_mean", "sign_agreement"]:
        print(f"\n=== {metric} (todas as {len(ids)} mensagens da amostra)")
        t = agree[agree.messages == "todas"].pivot(index="pair", columns="model", values=metric)[keys]
        print(t.round(3).to_string())


if __name__ == "__main__":
    main()
