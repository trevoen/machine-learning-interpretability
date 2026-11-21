"""Figuras do artigo e dos slides (PDF vetorial + PNG) em outputs/figures/.

Convenções: os três modelos ajustados usam as cores categóricas 1-3 (azul,
laranja, verde-água) sempre com rótulo direto; o toxic-bert sem ajuste fino é a
referência, em cinza. Sem título interno (a legenda/slide dá o título), grade
discreta, um único eixo.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUTS_DIR

OUT = OUTPUTS_DIR / "figures"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE_SEQ = "#2a78d6"
SYSTEMS = [  # (chave, rótulo, cor)
    ("toxic-bert", "toxic-bert\n(sem ajuste)", MUTED),
    ("distilbert", "DistilBERT", "#2a78d6"),
    ("bert", "BERT", "#eb6834"),
    ("roberta", "RoBERTa", "#1baf7a"),
]
COLOR = {k: c for k, _, c in SYSTEMS}
LABEL = {k: l.replace("\n", " ") for k, l, _ in SYSTEMS}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
})


SUFFIX = ""  # "_slide" na versão com fonte maior, para projeção


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{name}{SUFFIX}"
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("ok", name)


def br(x, d=3):
    """Número com vírgula decimal (pt-BR)."""
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, _=None, d=0):
    return f"{x:.{d}%}".replace(".", ",")


def br_axis(ax, axis="x", d=3):
    fmt = plt.FuncFormatter(lambda v, _: br(v, d))
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def fold_f1():
    """F1 de cada fold (pontos) e média ± desvio (traço), por sistema."""
    data = {"toxic-bert": pd.read_csv(OUTPUTS_DIR / "baseline_toxic_bert" / "folds_group.csv")["f1"]}
    for k in ["distilbert", "bert", "roberta"]:
        data[k] = pd.read_csv(OUTPUTS_DIR / k / "cv_group" / "folds.csv")["test_f1"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    rng = np.random.default_rng(0)
    for i, (k, label, color) in enumerate(SYSTEMS):
        v = data[k].to_numpy()
        ax.scatter(v, i + rng.uniform(-0.12, 0.12, len(v)), s=64, color=color, alpha=0.55,
                   edgecolor="white", linewidth=1.5, zorder=3)
        m, sd = v.mean(), v.std(ddof=1)
        ax.errorbar(m, i, xerr=sd, fmt="D", ms=10, color=color, ecolor=color, elinewidth=2.5,
                    capsize=0, markeredgecolor="white", markeredgewidth=1.5, zorder=4)
        ax.annotate(f"{br(m)} ± {br(sd)}", (m, i), xytext=(0, 16), textcoords="offset points",
                    ha="center", fontsize="medium", color=INK)
    ax.set_yticks(range(len(SYSTEMS)), [l for _, l, _ in SYSTEMS], color=INK)
    ax.set_ylim(-0.6, len(SYSTEMS) - 0.3)
    ax.set_xlabel("F1 da classe tóxica no teste (5 folds agrupados por partida)")
    br_axis(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_fold_f1")


def leakage_slope():
    """Split oficial (1 partição) x validação cruzada agrupada: a ordem dos modelos muda."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xs = [0, 1]
    dx = {"distilbert": -0.035, "bert": 0.0, "roberta": 0.035}
    for k in ["distilbert", "bert", "roberta"]:
        official = json.loads((OUTPUTS_DIR / k / "results.json").read_text())["test"]["f1"]
        cv = json.loads((OUTPUTS_DIR / k / "cv_group" / "cv_summary.json").read_text())
        m, sd = cv["test_mean"]["f1"], cv["test_std"]["f1"]
        ax.plot([0, 1 + dx[k]], [official, m], color=COLOR[k], linewidth=2.5, marker="o", ms=9,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.errorbar(1 + dx[k], m, yerr=sd, color=COLOR[k], elinewidth=2, capsize=0, zorder=2, alpha=0.45)
        ax.annotate(f"{LABEL[k]}  {br(official)}", (0, official), xytext=(-12, 0), textcoords="offset points",
                    ha="right", va="center", fontsize="medium", color=INK)
    # rótulos da direita empilhados (as médias da CV ficam a <0,01 uma da outra)
    order = sorted(["distilbert", "bert", "roberta"],
                   key=lambda k: -json.loads((OUTPUTS_DIR / k / "cv_group" / "cv_summary.json").read_text())["test_mean"]["f1"])
    for j, k in enumerate(order):
        m = json.loads((OUTPUTS_DIR / k / "cv_group" / "cv_summary.json").read_text())["test_mean"]["f1"]
        ax.annotate(f"{br(m)}  {LABEL[k]}", (1.04, m), xytext=(14, 18 - 18 * j), textcoords="offset points",
                    ha="left", va="center", fontsize="medium", color=INK)
    ax.set_xticks(xs, ["Split oficial\n(1 partição, com vazamento)", "Validação cruzada\n(5 folds por partida)"], color=INK)
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylabel("F1 da classe tóxica")
    br_axis(ax, "y", 2)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_leakage_slope")


def context_bars():
    """Taxa de toxicidade por relação com o ofensor e por papel do campeão (rótulos reais)."""
    overall = 1398 / 15166
    specs = [
        ("toxicity_by_association_to_offender.csv", "association_to_offender",
         {"offender": "ofensor (denunciado)", "ally": "aliado", "enemy": "inimigo"}, "fig_context_association"),
        ("toxicity_by_role.csv", "role", {}, "fig_context_role"),
    ]
    for fname, col, names, out in specs:
        t = pd.read_csv(OUTPUTS_DIR / fname).sort_values("taxa_toxicidade")
        labels = [names.get(v, v) for v in t[col]]
        fig, ax = plt.subplots(figsize=(8, 0.62 * len(t) + 1.2))
        ax.barh(labels, t["taxa_toxicidade"], color=BLUE_SEQ, height=0.6, zorder=3)
        for y, v in enumerate(t["taxa_toxicidade"]):
            ax.annotate(pct(v, d=1), (v, y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize="medium", color=INK, zorder=6,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.axvline(overall, color=INK2, linestyle="--", linewidth=1.2, zorder=4)
        ax.set_ylim(-0.6, len(t) - 0.05)
        ax.annotate(f"média geral {pct(overall, d=1)}", (overall, len(t) - 0.35), xytext=(5, 0),
                    textcoords="offset points", fontsize="small", color=INK2, va="center")
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.05 if SUFFIX == "_slide" else 0.02))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(pct))
        ax.set_xlim(0, t["taxa_toxicidade"].max() * 1.22)
        ax.set_xlabel("Mensagens tóxicas" if SUFFIX == "_slide" else "Mensagens tóxicas (rótulo dos anotadores)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        save(fig, out)


def phase_line():
    """Taxa de toxicidade por faixa de 5 minutos de jogo, com IC 95% (bootstrap por partida)."""
    t = pd.read_csv(OUTPUTS_DIR / "context" / "toxicity_by_5min.csv")
    overall = 1398 / 15166
    x = t["minuto_inicio"] + 2.5
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(x, t["ic95_inf"], t["ic95_sup"], color="#cde2fb", linewidth=0, zorder=2)
    ax.plot(x, t["taxa"], color=BLUE_SEQ, linewidth=2.5, marker="o", ms=8, markeredgecolor="white",
            markeredgewidth=1.5, zorder=3)
    slide = SUFFIX == "_slide"
    ax.axhline(overall, color=INK2, linestyle="--", linewidth=1.2, zorder=1)
    if not slide:  # no slide a média vai no texto
        ax.annotate(f"média geral {pct(overall, d=1)}", (0.4, overall), xytext=(0, 6),
                    textcoords="offset points", ha="left", fontsize="small", color=INK2)
    first, peak = t.iloc[0], t.loc[t["minuto_inicio"] == 15].iloc[0]
    ax.annotate(pct(first["taxa"], d=1), (2.5, first["taxa"]), xytext=(0, -20), textcoords="offset points",
                ha="center", fontsize="medium", color=INK)
    ax.annotate(pct(peak["taxa"], d=1), (17.5, peak["taxa"]), xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize="medium", color=INK)
    step = 10 if slide else 5
    ax.set_xticks(range(0, 51, step), [f"{m}" if m < 50 else "50+" for m in range(0, 51, step)])
    ax.set_xlim(0, 50)
    ax.set_ylim(0, max(t["ic95_sup"]) * 1.1)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.04 if slide else 0.02))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(pct))
    ax.set_xlabel("Minuto da partida" if slide else
                  "Minuto da partida em que a mensagem foi escrita (faixas de 5 min; 45+ agrupado)")
    ax.set_ylabel("" if slide else "Mensagens tóxicas")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_phase_line")


def mention_bars():
    """Taxa de toxicidade por posição e por papel do campeão mencionado, com IC 95%."""
    specs = [("toxicity_by_mentioned_position.csv", "fig_mention_position"),
             ("toxicity_by_mentioned_role.csv", "fig_mention_role")]
    for fname, out in specs:
        t = pd.read_csv(OUTPUTS_DIR / "context" / fname).sort_values("taxa")
        colors = [MUTED if c == "sem menção" else BLUE_SEQ for c in t["categoria"]]
        labels = [f"{c} (n={n})" for c, n in zip(t["categoria"], t["mensagens"])]
        fig, ax = plt.subplots(figsize=(8, 0.6 * len(t) + 1.2))
        y = np.arange(len(t))
        ax.barh(y, t["taxa"], color=colors, height=0.6, zorder=3)
        ax.errorbar(t["taxa"], y, xerr=[t["taxa"] - t["ic95_inf"], t["ic95_sup"] - t["taxa"]], fmt="none",
                    ecolor=INK2, elinewidth=1.3, capsize=3, zorder=4)
        for yi, (v, hi) in enumerate(zip(t["taxa"], t["ic95_sup"])):
            ax.annotate(pct(v, d=1), (hi, yi), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize="medium", color=INK)
        ax.set_yticks(y, labels, color=INK)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(pct))
        ax.set_xlim(0, t["ic95_sup"].max() * 1.18)
        ax.set_xlabel("Mensagens tóxicas (IC 95%)" if SUFFIX == "_slide" else
                      "Mensagens tóxicas (barra: IC 95% por bootstrap de partidas)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        save(fig, out)


if __name__ == "__main__":
    fold_f1()
    leakage_slope()
    context_bars()
    phase_line()
    mention_bars()
    # versões para slides lado a lado: mesma figura, fonte bem maior
    plt.rcParams["font.size"] = 21
    SUFFIX = "_slide"
    context_bars()
    phase_line()
    mention_bars()
