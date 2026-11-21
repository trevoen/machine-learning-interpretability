"""Contribuição original: toxicidade por contexto de jogo.

Responde "em quais contextos de jogo a toxicidade é mais frequente?" em três eixos,
usando os rótulos reais do L2DTnH:
1. posição mencionada na mensagem (top, mid, jungle, bot/ADC, suporte);
2. papel do campeão mencionado na mensagem (tag primária da Data Dragon);
3. fase da partida em que a mensagem foi escrita (tempo de jogo).

Mensagens da mesma partida não são independentes e uma mensagem pode mencionar
vários campeões; por isso as taxas vêm com IC de 95% por bootstrap que reamostra
partidas inteiras. Para a fase (categorias exclusivas) também há qui-quadrado,
V de Cramér e resíduos ajustados.

Saídas em outputs/context/.
"""
import json
import re

import numpy as np
import pandas as pd

from analysis import chi_square_test
from config import CHAMPION_COL, LABEL_COL, OUTPUTS_DIR, RANDOM_SEED, TEXT_COL
from data import load_all
from riot_api import build_lookup, get_champion_map, resolve_champion

OUT_DIR = OUTPUTS_DIR / "context"
N_BOOT = 2000

# Apelidos comuns no chat do LoL -> nome de exibição na Data Dragon.
ALIASES = {
    "j4": "Jarvan IV", "jarvan": "Jarvan IV", "kat": "Katarina", "mf": "Miss Fortune", "nida": "Nidalee",
    "nid": "Nidalee", "cait": "Caitlyn", "yi": "Master Yi", "tf": "Twisted Fate", "ez": "Ezreal",
    "blitz": "Blitzcrank", "bliz": "Blitzcrank", "morg": "Morgana", "malz": "Malzahar", "xin": "Xin Zhao",
    "voli": "Volibear", "heca": "Hecarim", "kass": "Kassadin", "kha": "Kha'Zix", "ww": "Warwick",
    "gp": "Gangplank", "lb": "LeBlanc", "lee": "Lee Sin", "naut": "Nautilus", "noc": "Nocturne",
    "ori": "Orianna", "panth": "Pantheon", "renek": "Renekton", "sej": "Sejuani", "shyv": "Shyvana",
    "trist": "Tristana", "trynd": "Tryndamere", "tryn": "Tryndamere", "trynda": "Tryndamere",
    "vlad": "Vladimir", "wu": "Wukong", "mundo": "Dr. Mundo", "kog": "Kog'Maw", "cho": "Cho'Gath",
    "ali": "Alistar", "mumu": "Amumu", "fiddle": "Fiddlesticks", "raka": "Soraka", "malph": "Malphite",
    "morde": "Mordekaiser", "liss": "Lissandra", "zil": "Zilean", "cass": "Cassiopeia", "eve": "Evelynn",
    "nunu": "Nunu & Willump", "yas": "Yasuo", "heim": "Heimerdinger", "sion": "Sion",
}
# "ez" também é "easy" ("gg ez", "so ez"): nesses casos não conta como Ezreal.
EZ_NOT_CHAMPION = re.compile(r"\bgg\s*ez\b|^\W*e+z+\W*$|\b(so|too|very|that was|was)\s+ez\b")

POSITIONS = {
    "Top": r"top",
    "Mid": r"mid",
    "Jungle": r"jungle|jungler|jung|jg|jgl",
    "Bot/ADC": r"bot|botlane|adc",
    "Suporte": r"supp?|support|sup",
}

PHASES = [(0, 15, "início (0-15 min)"), (15, 30, "meio (15-30 min)"), (30, 999, "final (30+ min)")]


def _word(pattern):
    return re.compile(rf"(?<![a-z0-9])(?:{pattern})(?![a-z0-9])")


def build_champion_patterns(champion_map):
    patterns = {}
    for name, info in champion_map.items():
        words = re.findall(r"[a-z0-9]+", name.lower())
        variants = {r"['.\s]*".join(map(re.escape, words)), re.escape(info["id"].lower())}
        if name == "Jarvan IV":
            variants.add("jarvan")
        patterns[name] = variants
    for alias, name in ALIASES.items():
        if name in patterns:
            patterns[name].add(re.escape(alias))
    return {name: _word("|".join(sorted(v, key=len, reverse=True))) for name, v in patterns.items()}


def find_champions(text, patterns):
    low = text.lower()
    found = {name for name, pat in patterns.items() if pat.search(low)}
    if "Ezreal" in found and EZ_NOT_CHAMPION.search(low) and not re.search(r"ezreal", low):
        found.discard("Ezreal")
    return sorted(found)


def find_positions(text):
    low = text.lower()
    return sorted(p for p, pat in POSITIONS.items() if _word(pat).search(low))


def annotate():
    df = load_all()
    champion_map = get_champion_map()
    lookup = build_lookup(champion_map)
    patterns = build_champion_patterns(champion_map)

    df["mentioned_champions"] = df[TEXT_COL].map(lambda t: find_champions(t, patterns))
    df["mentioned_roles"] = df["mentioned_champions"].map(
        lambda names: sorted({champion_map[n]["tags"][0] for n in names if champion_map[n]["tags"]}))
    df["mentioned_positions"] = df[TEXT_COL].map(find_positions)
    own = df[CHAMPION_COL].map(lambda c: resolve_champion(lookup, c))
    df["self_mention"] = [isinstance(o, str) and o in names for o, names in zip(own, df["mentioned_champions"])]

    minutes = pd.to_timedelta(df["time"], errors="coerce").dt.total_seconds() / 60
    df["minute"] = minutes
    df["phase"] = pd.cut(minutes, [p[0] for p in PHASES] + [PHASES[-1][1]], right=False,
                         labels=[p[2] for p in PHASES])
    df["bin5"] = (minutes // 5 * 5).clip(upper=45)  # últimas faixas têm poucas mensagens

    oof = pd.read_csv(OUTPUTS_DIR / "roberta" / "cv_group" / "oof_predictions.csv")[["id", "prob"]]
    df = df.merge(oof.rename(columns={"prob": "prob_roberta"}), on="id", how="left")
    df["pred_roberta"] = (df["prob_roberta"] > 0.5).astype(int)
    return df


def cluster_bootstrap_rate(df, mask, n_boot=N_BOOT, seed=RANDOM_SEED):
    """Taxa de toxicidade em df[mask] e IC 95% reamostrando partidas inteiras."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"group": df["group"], "tox": df[LABEL_COL] * mask, "n": mask.astype(int)})
    per = g.groupby("group")[["tox", "n"]].sum()
    tox, n = per["tox"].to_numpy(), per["n"].to_numpy()
    idx = rng.integers(0, len(per), (n_boot, len(per)))
    rates = tox[idx].sum(axis=1) / np.maximum(n[idx].sum(axis=1), 1)
    rate = tox.sum() / max(n.sum(), 1)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return rate, lo, hi, int(n.sum()), int(tox.sum())


def multilabel_table(df, col, base_mask):
    """Uma linha por categoria (mensagem pode estar em várias) + a linha de referência.

    'taxa' usa o rótulo dos anotadores; 'taxa_prevista' usa as mensagens classificadas
    como tóxicas pelo RoBERTa (predições out-of-fold), como na proposta do trabalho.
    """
    cats = sorted({c for cs in df[col] for c in cs})
    masks = [(c, df[col].map(lambda cs, c=c: c in cs).to_numpy()) for c in cats] + [("sem menção", base_mask)]
    rows = []
    for c, mask in masks:
        rate, lo, hi, n, t = cluster_bootstrap_rate(df, mask)
        rows.append({"categoria": c, "mensagens": n, "tóxicas": t, "taxa": rate, "ic95_inf": lo, "ic95_sup": hi,
                     "taxa_prevista": df.loc[mask, "pred_roberta"].mean()})
    return pd.DataFrame(rows).sort_values("taxa", ascending=False)


def model_f1_by(df, col):
    """F1 out-of-fold dos modelos por categoria exclusiva (fase, com/sem menção)."""
    from sklearn.metrics import f1_score
    rows = []
    for m in ["distilbert", "bert", "roberta"]:
        oof = pd.read_csv(OUTPUTS_DIR / m / "cv_group" / "oof_predictions.csv")[["id", "prob"]]
        d = df.merge(oof, on="id")
        for value, g in d.dropna(subset=[col]).groupby(col, observed=True):
            rows.append({"modelo": m, col: value, "n": len(g),
                         "f1": f1_score(g[LABEL_COL], (g["prob"] > 0.5).astype(int), zero_division=0)})
    return pd.DataFrame(rows).pivot(index=col, columns="modelo", values="f1").round(3)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = annotate()
    any_champ = df["mentioned_champions"].map(bool)
    any_pos = df["mentioned_positions"].map(bool)
    print(f"{len(df)} mensagens | {any_champ.sum()} citam campeão ({any_champ.mean():.1%}), "
          f"{any_pos.sum()} citam posição ({any_pos.mean():.1%}); "
          f"{df.loc[any_champ, 'self_mention'].mean():.1%} das menções a campeão são ao próprio campeão do autor")

    pos = multilabel_table(df, "mentioned_positions", (~any_pos).to_numpy())
    roles = multilabel_table(df, "mentioned_roles", (~any_champ).to_numpy())
    print("\n=== Posição mencionada\n", pos.round(4).to_string(index=False))
    print("\n=== Papel do campeão mencionado\n", roles.round(4).to_string(index=False))

    any_rate = cluster_bootstrap_rate(df, any_champ.to_numpy())
    none_rate = cluster_bootstrap_rate(df, (~any_champ).to_numpy())
    print(f"\ncom menção a campeão: {any_rate[0]:.3f} [{any_rate[1]:.3f}, {any_rate[2]:.3f}] | "
          f"sem: {none_rate[0]:.3f} [{none_rate[1]:.3f}, {none_rate[2]:.3f}]")

    phase_rows = []
    for _, _, label in PHASES:
        rate, lo, hi, n, t = cluster_bootstrap_rate(df, (df["phase"] == label).to_numpy())
        phase_rows.append({"fase": label, "mensagens": n, "tóxicas": t, "taxa": rate, "ic95_inf": lo, "ic95_sup": hi,
                           "taxa_prevista": df.loc[df["phase"] == label, "pred_roberta"].mean()})
    phase = pd.DataFrame(phase_rows)
    phase_stats = chi_square_test(df.dropna(subset=["phase"]).assign(phase=lambda d: d["phase"].astype(str)), "phase")
    print("\n=== Fase da partida\n", phase.round(4).to_string(index=False))
    print(json.dumps(phase_stats, ensure_ascii=False, indent=2))

    bins = []
    for b in sorted(df["bin5"].dropna().unique()):
        rate, lo, hi, n, t = cluster_bootstrap_rate(df, (df["bin5"] == b).to_numpy())
        bins.append({"minuto_inicio": int(b), "mensagens": n, "taxa": rate, "ic95_inf": lo, "ic95_sup": hi})
    bins = pd.DataFrame(bins)

    df["menciona_campeao"] = np.where(any_champ, "com menção", "sem menção")
    f1_phase, f1_mention = model_f1_by(df, "phase"), model_f1_by(df, "menciona_campeao")
    print("\n=== F1 out-of-fold por fase\n", f1_phase.to_string())
    print("\n=== F1 out-of-fold com/sem menção a campeão\n", f1_mention.to_string())

    pos.to_csv(OUT_DIR / "toxicity_by_mentioned_position.csv", index=False)
    roles.to_csv(OUT_DIR / "toxicity_by_mentioned_role.csv", index=False)
    phase.to_csv(OUT_DIR / "toxicity_by_phase.csv", index=False)
    bins.to_csv(OUT_DIR / "toxicity_by_5min.csv", index=False)
    f1_phase.to_csv(OUT_DIR / "f1_by_phase.csv")
    f1_mention.to_csv(OUT_DIR / "f1_by_mention.csv")
    (OUT_DIR / "phase_stats.json").write_text(json.dumps(phase_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    df.loc[any_champ | any_pos, [TEXT_COL, LABEL_COL, "mentioned_champions", "mentioned_roles",
                                 "mentioned_positions", "self_mention"]].to_csv(
        OUT_DIR / "mentions_detected.csv", index=False, encoding="utf-8")
    print(f"\nSalvo em {OUT_DIR}")
