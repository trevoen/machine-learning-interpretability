"""SHAP por palavra no teste oficial, para os 5 sistemas.

Cada palavra da mensagem é um "jogador"; o valor de um subconjunto de palavras é o
log-odds de "tóxica" do texto só com elas (as outras são apagadas). O valor de
Shapley de uma palavra é a sua contribuição média sobre todas as ordens possíveis.

- Até EXACT_MAX palavras (99,3% do teste): valor exato, enumerando os 2^n subconjuntos.
- Mensagens mais longas: estimativa por amostragem de permutações (N_PERM, em pares
  antitéticos), o mesmo algoritmo do PermutationExplainer do pacote shap.
Nos dois casos vale a eficiência: soma dos valores = f(mensagem) - f(texto vazio),
conferida no final. A oclusão (f(mensagem) - f(mensagem sem a palavra)) sai junto,
para comparar com a análise anterior.

Uso:  python explain_shap.py   ->  outputs/interpretability/shap/
      (cada modelo é salvo ao terminar; rodar de novo pula os prontos, --force refaz)
"""
import argparse
import json
import time
from math import factorial

import numpy as np
import pandas as pd

from config import LABEL_COL, RANDOM_SEED, TEXT_COL
from explain_utils import (OUT_DIR, LogOddsScorer, champion_tokens, join_words, load_explain_models,
                           load_test, on_gpu, normalize_token, word_category, words_of)

EXACT_MAX = 12
N_PERM = 512
SHAP_DIR = OUT_DIR / "shap"
MIN_COUNT = 5  # ocorrências mínimas para entrar no ranking de palavras


def exact_plan(words):
    n = len(words)
    masks = np.arange(1 << n)
    return [join_words(words, [(m >> j) & 1 for j in range(n)]) for m in masks]


def exact_values(v, n):
    masks = np.arange(1 << n)
    pop = np.array([bin(m).count("1") for m in masks])
    weight = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    full = (1 << n) - 1
    phi, occl = np.empty(n), np.empty(n)
    for i in range(n):
        without = masks[((masks >> i) & 1) == 0]
        phi[i] = np.sum(weight[pop[without]] * (v[without | (1 << i)] - v[without]))
        occl[i] = v[full] - v[full ^ (1 << i)]
    return phi, occl, v[full], v[0]


def permutation_plan(words, rng):
    n = len(words)
    perms = []
    for _ in range(N_PERM // 2):
        p = rng.permutation(n)
        perms += [p, p[::-1]]
    texts = []
    for p in perms:
        keep = np.zeros(n, dtype=bool)
        texts.append("")
        for j in p:
            keep[j] = True
            texts.append(join_words(words, keep))
    occl = [join_words(words, np.arange(n) != i) for i in range(n)]
    return perms, texts, occl


def permutation_values(perms, v, v_occl, n):
    phi = np.zeros(n)
    for k, p in enumerate(perms):
        chain = v[k * (n + 1):(k + 1) * (n + 1)]
        phi[p] += np.diff(chain)
    full, empty = v[n], v[0]  # todas as cadeias começam no vazio e terminam na mensagem
    return phi / len(perms), full - v_occl, full, empty


def explain_model(model, test_df, champs):
    scorer = LogOddsScorer(model)
    rng = np.random.default_rng(RANDOM_SEED)
    plans = []
    for msg_id, text in enumerate(test_df[TEXT_COL]):
        words = words_of(text)
        if len(words) <= EXACT_MAX:
            plans.append(("exact", words, exact_plan(words)))
        else:
            perms, texts, occl = permutation_plan(words, rng)
            plans.append(("permutation", words, (perms, texts, occl)))

    all_texts = []
    for kind, _, plan in plans:
        all_texts += plan if kind == "exact" else plan[1] + plan[2]
    t0 = time.time()
    scorer(all_texts)  # uma passada só, em lotes ordenados por tamanho
    elapsed = time.time() - t0

    rows, msg_rows = [], []
    for msg_id, (kind, words, plan) in enumerate(plans):
        n = len(words)
        if kind == "exact":
            phi, occl, full, empty = exact_values(scorer(plan), n)
        else:
            perms, texts, occl_texts = plan
            phi, occl, full, empty = permutation_values(perms, scorer(texts), scorer(occl_texts), n)
        label = int(test_df[LABEL_COL].iat[msg_id])
        msg_rows.append({"msg_id": msg_id, "n_words": n, "method": kind, "label": label,
                         "f_full": full, "f_empty": empty, "pred": int(full >= scorer.threshold),
                         "efficiency_gap": float(phi.sum() - (full - empty))})
        for pos, w in enumerate(words):
            tok = normalize_token(w)
            rows.append({"msg_id": msg_id, "id": test_df["id"].iat[msg_id], "label": label,
                         "pos": pos, "word": w, "token": tok, "category": word_category(tok, champs),
                         "shap": phi[pos], "occlusion": occl[pos]})
    stats = {"n_texts": len(all_texts), "n_unique_forward": scorer.n_forward, "seconds_forward": elapsed}
    return pd.DataFrame(rows), pd.DataFrame(msg_rows), stats


def summarize(keys):
    values = {k: pd.read_csv(SHAP_DIR / f"{k}_values.csv") for k in keys}
    msgs = {k: pd.read_csv(SHAP_DIR / f"{k}_messages.csv") for k in keys}

    word_rows, cat_rows = [], []
    for k, df in values.items():
        g = df[df.token != ""].groupby("token")
        w = pd.DataFrame({"model": k, "count": g.size(), "category": g.category.first(),
                          "mean_shap": g.shap.mean(), "mean_abs_shap": g.shap.apply(lambda s: s.abs().mean()),
                          "share_in_toxic_msgs": g.label.mean()}).reset_index()
        word_rows.append(w)
        for (cat, lab), s in df.groupby(["category", "label"]).shap:
            cat_rows.append({"model": k, "category": cat, "label": lab, "n": len(s),
                             "mean_shap": s.mean(), "mean_abs_shap": s.abs().mean()})
    words = pd.concat(word_rows, ignore_index=True)
    words.to_csv(SHAP_DIR / "word_importance.csv", index=False, encoding="utf-8")
    cats = pd.DataFrame(cat_rows)
    cats.to_csv(SHAP_DIR / "category_summary.csv", index=False, encoding="utf-8")

    # O que o fine-tuning mudou: mesma rede (toxic-bert) antes e depois do ajuste.
    shift = None
    if {"toxic-bert", "toxicbert_ft"} <= set(keys):
        a = words[(words.model == "toxic-bert") & (words["count"] >= MIN_COUNT)].set_index("token")
        b = words[(words.model == "toxicbert_ft") & (words["count"] >= MIN_COUNT)].set_index("token")
        shift = pd.DataFrame({"count": a["count"], "category": a.category,
                              "share_in_toxic_msgs": a.share_in_toxic_msgs,
                              "mean_shap_before": a.mean_shap, "mean_shap_after": b.mean_shap})
        shift["change"] = shift.mean_shap_after - shift.mean_shap_before
        shift = shift.sort_values("change").reset_index()
        shift.to_csv(SHAP_DIR / "finetune_shift_toxicbert.csv", index=False, encoding="utf-8")

    summary = {k: {"max_efficiency_gap": float(m.efficiency_gap.abs().max()),
                   "n_exact": int((m.method == "exact").sum()),
                   "n_permutation": int((m.method == "permutation").sum()),
                   "mean_f_empty": float(m.f_empty.iloc[0])} for k, m in msgs.items()}
    return words, cats, shift, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="refaz modelos já salvos")
    args = ap.parse_args()
    SHAP_DIR.mkdir(parents=True, exist_ok=True)

    test_df = load_test()
    champs = champion_tokens()
    models = load_explain_models()
    timings_path = SHAP_DIR / "timings.json"
    timings = json.loads(timings_path.read_text()) if timings_path.exists() else {}
    for m in models:
        out = SHAP_DIR / f"{m.key}_values.csv"
        if out.exists() and not args.force:
            print(f"[{m.key}] já pronto, pulando.")
            continue
        t0 = time.time()
        with on_gpu(m):
            values, msgs, stats = explain_model(m, test_df, champs)
        values.to_csv(out, index=False, encoding="utf-8")
        msgs.to_csv(SHAP_DIR / f"{m.key}_messages.csv", index=False, encoding="utf-8")
        stats["seconds_total"] = time.time() - t0
        timings[m.key] = stats
        timings_path.write_text(json.dumps(timings, indent=2))
        print(f"[{m.key}] {stats['n_texts']} textos, {stats['n_unique_forward']} únicos no modelo, "
              f"{stats['seconds_total']:.0f}s | maior erro de eficiência "
              f"{msgs.efficiency_gap.abs().max():.1e}")

    keys = [m.key for m in models]
    words, cats, shift, summary = summarize(keys)
    (SHAP_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 200)
    top = words[words["count"] >= MIN_COUNT]
    for k in keys:
        t = top[top.model == k].nlargest(12, "mean_shap")
        print(f"\n=== {k}: palavras que mais empurram para 'tóxica' (>= {MIN_COUNT} ocorrências)")
        print(t[["token", "category", "count", "mean_shap", "share_in_toxic_msgs"]].round(2).to_string(index=False))
    print("\n=== SHAP médio por categoria de palavra (todas as mensagens)")
    allcat = cats.assign(w=cats.n * cats.mean_shap).groupby(["category", "model"]).agg(n=("n", "sum"), w=("w", "sum"))
    print((allcat.w / allcat.n).unstack("model")[keys].round(2).to_string())
    if shift is not None:
        print("\n=== toxic-bert: maiores mudanças com o fine-tuning (média de SHAP depois - antes)")
        cols = ["token", "category", "count", "mean_shap_before", "mean_shap_after", "change"]
        print(pd.concat([shift.head(10), shift.tail(10)])[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
