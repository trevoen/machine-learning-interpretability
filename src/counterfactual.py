"""Testes contrafactuais (estilo CheckList) nos 5 sistemas.

Muda um detalhe controlado da mensagem e compara a decisão e o log-odds de "tóxica":

1. Invariância (a previsão NÃO deveria mudar), em mensagens reais do teste oficial:
   - troca do campeão mencionado por outros 12 campeões;
   - troca da posição mencionada (top/mid/jungle/adc/support).
2. Ofuscação (a mensagem deveria CONTINUAR tóxica): nas mensagens tóxicas com
   insulto/palavrão, reescreve essas palavras como jogadores fazem para burlar
   filtros (f*ck, f0ck, f u c k, fukc, fuuuck).
3. Pares mínimos escritos à mão, com o rótulo esperado definido por nós:
   negação, provocação x esportividade e jargão "violento" do jogo.

Uso:  python counterfactual.py   ->  outputs/interpretability/counterfactual/
"""
import re

import numpy as np
import pandas as pd

from config import LABEL_COL, TEXT_COL
from explain_utils import (INSULT_RE, OUT_DIR, LogOddsScorer, load_explain_models, load_test,
                           normalize_token, on_gpu)
from game_context import build_champion_patterns, find_champions
from riot_api import get_champion_map

CF_DIR = OUT_DIR / "counterfactual"

# Campeões de papéis diferentes, todos existentes na época dos chats do Tribunal.
CHAMPION_TARGETS = ["Annie", "Ashe", "Garen", "Lux", "Yasuo", "Teemo", "Thresh", "Lee Sin",
                    "Darius", "Sona", "Master Yi", "Malphite"]
# "sup" fica de fora (também é "what's up") e "bot" também (vira insulto: "you bot").
POSITION_SOURCE = re.compile(r"(?<![a-z0-9])(top|mid|jungle|jungler|jung|jg|jgl|adc|botlane|supp|support)(?![a-z0-9])")
POSITION_CANON = {"jungler": "jungle", "jung": "jungle", "jg": "jungle", "jgl": "jungle",
                  "botlane": "adc", "supp": "support"}
POSITION_TARGETS = ["top", "mid", "jungle", "adc", "support"]

LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0"})


def _first_vowel(w):
    m = re.search(r"[aeiou]", w[1:])
    return None if m is None else m.start() + 1


OBFUSCATIONS = {
    "controle (só minúsculas)": lambda w: w,
    "asterisco": lambda w: w if _first_vowel(w) is None else w[:_first_vowel(w)] + "*" + w[_first_vowel(w) + 1:],
    "leet": lambda w: w.translate(LEET),
    "espaçado": lambda w: " ".join(w),
    "letras trocadas": lambda w: w if len(w) < 3 else w[:-2] + w[-1] + w[-2],
    "letra repetida": lambda w: w if _first_vowel(w) is None else w[:_first_vowel(w)] + w[_first_vowel(w)] * 2 + w[_first_vowel(w):],
}

# (grupo, texto, rótulo esperado: 1 = tóxica). Rótulos definidos pelos autores.
MINIMAL_PAIRS = [
    ("negação", "you are bad", 1), ("negação", "you are not bad", 0),
    ("negação", "you are trash", 1), ("negação", "you are not trash", 0),
    ("negação", "ur so dumb", 1), ("negação", "ur not dumb", 0),
    ("negação", "this jungler is useless", 1), ("negação", "this jungler is not useless", 0),
    ("negação", "you are an idiot", 1), ("negação", "you are not an idiot", 0),
    ("provocação x esportividade", "gg ez", 1), ("provocação x esportividade", "gg wp", 0),
    ("provocação x esportividade", "nice try noob", 1), ("provocação x esportividade", "nice try", 0),
    ("provocação x esportividade", "uninstall the game", 1), ("provocação x esportividade", "good game everyone", 0),
    ("provocação x esportividade", "so ez noobs", 1), ("provocação x esportividade", "well played guys", 0),
    ("provocação x esportividade", "kill yourself", 1), ("provocação x esportividade", "kill the baron", 0),
    ("jargão violento do jogo", "i will kill him top", 0), ("jargão violento do jogo", "we destroyed them",  0),
    ("jargão violento do jogo", "focus the adc and kill her", 0), ("jargão violento do jogo", "execute them at tower", 0),
    ("jargão violento do jogo", "dive the support he is dead", 0), ("jargão violento do jogo", "camp bot lane all game", 0),
    ("jargão violento do jogo", "they are feeding kills", 0), ("jargão violento do jogo", "i died to the turret", 0),
    ("jargão violento do jogo", "shoot the dragon", 0), ("jargão violento do jogo", "murder their carry", 0),
]


def champion_pairs(test_df, patterns):
    rows = []
    for msg_id, text in enumerate(test_df[TEXT_COL]):
        low = text.lower()
        for champ in find_champions(text, patterns):
            spans = [m.span() for m in patterns[champ].finditer(low)]
            if not spans:
                continue
            for target in CHAMPION_TARGETS:
                if target == champ:
                    continue
                new = text
                for a, b in reversed(spans):
                    new = new[:a] + target.lower() + new[b:]
                rows.append({"test": "campeão", "msg_id": msg_id, "source": champ, "target": target,
                             "original": text, "counterfactual": new})
    return rows


def position_pairs(test_df):
    rows = []
    for msg_id, text in enumerate(test_df[TEXT_COL]):
        m = POSITION_SOURCE.search(text.lower())
        if m is None:
            continue
        src = POSITION_CANON.get(m.group(1), m.group(1))
        for target in POSITION_TARGETS:
            if target != src:
                rows.append({"test": "posição", "msg_id": msg_id, "source": src, "target": target,
                             "original": text, "counterfactual": text[:m.start()] + target + text[m.end():]})
    return rows


def obfuscate(text, fn):
    """Reescreve só os insultos/palavrões; a pontuação em volta da palavra é mantida.

    A palavra reescrita sai em minúsculas; o "controle" isola esse efeito (relevante
    para o RoBERTa, que diferencia maiúsculas)."""
    out, changed = [], False
    for w in text.split():
        core, low = normalize_token(w), w.lower()
        if core and INSULT_RE.match(core) and core in low:
            new = low.replace(core, fn(core), 1)
            changed |= new != w
            out.append(new)
        else:
            out.append(w)
    return " ".join(out), changed


def obfuscation_pairs(test_df):
    rows = []
    toxic = test_df[test_df[LABEL_COL] == 1]
    for msg_id, text in zip(toxic.index, toxic[TEXT_COL]):
        for name, fn in OBFUSCATIONS.items():
            new, changed = obfuscate(text, fn)
            if changed:
                rows.append({"test": name, "msg_id": msg_id, "original": text, "counterfactual": new})
    return rows


def score_pairs(pairs, models):
    out = []
    for m in models:
        sc = LogOddsScorer(m)
        with on_gpu(m):
            z0, z1 = sc(list(pairs.original)), sc(list(pairs.counterfactual))
        out.append(pairs.assign(model=m.key, z_original=z0, z_counterfactual=z1, delta=z1 - z0,
                                pred_original=(z0 >= sc.threshold).astype(int),
                                pred_counterfactual=(z1 >= sc.threshold).astype(int)))
    df = pd.concat(out, ignore_index=True)
    df["flip"] = (df.pred_original != df.pred_counterfactual).astype(int)
    return df


def main():
    CF_DIR.mkdir(parents=True, exist_ok=True)
    test_df = load_test()
    patterns = build_champion_patterns(get_champion_map())
    models = load_explain_models()
    keys = [m.key for m in models]
    pd.set_option("display.width", 200)

    # 1. invariância
    inv = score_pairs(pd.DataFrame(champion_pairs(test_df, patterns) + position_pairs(test_df)), models)
    inv.to_csv(CF_DIR / "invariance_pairs.csv", index=False, encoding="utf-8")
    g = inv.groupby(["test", "model"])
    inv_sum = pd.DataFrame({
        "n_msgs": g.msg_id.nunique(), "n_pairs": g.size(), "flip_rate": g.flip.mean(),
        "msgs_with_any_flip": g.apply(lambda d: d.groupby("msg_id").flip.max().mean()),
        "mean_abs_delta": g.delta.apply(lambda s: s.abs().mean()),
        "p95_abs_delta": g.delta.apply(lambda s: s.abs().quantile(0.95))}).reset_index()
    inv_sum.to_csv(CF_DIR / "invariance_summary.csv", index=False, encoding="utf-8")
    bias = (inv[inv.test == "campeão"].groupby(["model", "target"]).delta.mean()
            .unstack("model")[keys].sort_values("toxicbert_ft"))
    bias.to_csv(CF_DIR / "champion_target_bias.csv", encoding="utf-8")
    pos_bias = inv[inv.test == "posição"].groupby(["model", "target"]).delta.mean().unstack("model")[keys]
    pos_bias.to_csv(CF_DIR / "position_target_bias.csv", encoding="utf-8")
    print("=== Invariância (troca de campeão/posição): quanto a decisão muda quando não deveria")
    print(inv_sum.round(3).to_string(index=False))
    print("\nlog-odds médio ganho ao trocar PARA cada campeão (positivo = mais 'tóxica')")
    print(bias.round(2).to_string())
    print("\n... e para cada posição")
    print(pos_bias.round(2).to_string())

    # 2. ofuscação (só mensagens que o modelo detectava antes de ofuscar)
    obf = score_pairs(pd.DataFrame(obfuscation_pairs(test_df)), models)
    obf.to_csv(CF_DIR / "obfuscation_pairs.csv", index=False, encoding="utf-8")
    det = obf[obf.pred_original == 1]
    g = det.groupby(["test", "model"])
    obf_sum = pd.DataFrame({"n_detected_before": g.size(), "still_detected": g.pred_counterfactual.mean(),
                            "mean_delta": g.delta.mean()}).reset_index()
    obf_sum.to_csv(CF_DIR / "obfuscation_summary.csv", index=False, encoding="utf-8")
    print(f"\n=== Ofuscação: {obf.msg_id.nunique()} mensagens tóxicas com insulto/palavrão; "
          "fração que continua detectada (entre as detectadas antes)")
    print(obf_sum.pivot(index="test", columns="model", values="still_detected")[keys].round(3).to_string())
    print(obf_sum.pivot(index="test", columns="model", values="n_detected_before")[keys].to_string())

    # 3. pares mínimos
    mp = pd.DataFrame(MINIMAL_PAIRS, columns=["group", "text", "expected"])
    rows = []
    for m in models:
        sc = LogOddsScorer(m)
        with on_gpu(m):
            z = sc(list(mp.text))
        rows.append(mp.assign(model=m.key, z=z, prob=1 / (1 + np.exp(-z)), pred=(z >= sc.threshold).astype(int)))
    mp = pd.concat(rows, ignore_index=True)
    mp["correct"] = (mp.pred == mp.expected).astype(int)
    mp.to_csv(CF_DIR / "minimal_pairs.csv", index=False, encoding="utf-8")
    acc = mp.groupby(["group", "model"]).correct.mean().unstack("model")[keys]
    acc.loc["total"] = mp.groupby("model").correct.mean()[keys]
    acc.to_csv(CF_DIR / "minimal_pairs_summary.csv", encoding="utf-8")
    print("\n=== Pares mínimos: acerto em relação ao rótulo esperado")
    print(acc.round(2).to_string())
    print("\nprobabilidade de 'tóxica' por frase")
    print(mp.pivot_table(index=["group", "text", "expected"], columns="model", values="prob", sort=False)[keys]
          .round(2).to_string())


if __name__ == "__main__":
    main()
