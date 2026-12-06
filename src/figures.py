"""Figuras do artigo e dos slides (PDF vetorial + PNG) em figures/ (versionada).

Convenções: os três modelos ajustados usam as cores categóricas 1-3 (azul,
laranja, verde-água) sempre com rótulo direto; o toxic-bert sem ajuste fino é a
referência, em cinza. Sem título interno (a legenda/slide dá o título), grade
discreta, um único eixo.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUTS_DIR, PROJECT_ROOT

OUT = PROJECT_ROOT / "figures"  # versionada no git (fora de outputs/)
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE_SEQ = "#2a78d6"
SYSTEMS = [  # (chave, rótulo, cor)
    ("toxic-bert", "toxic-bert\n(sem ajuste)", MUTED),
    ("distilbert", "DistilBERT", "#2a78d6"),
    ("bert", "BERT", "#eb6834"),
    ("roberta", "RoBERTa", "#1baf7a"),
    ("toxicbert_ft", "toxic-bert\najustado", "#eda100"),  # receita do IGC-BERT
]
TUNED = ["distilbert", "bert", "roberta", "toxicbert_ft"]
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
    for k in TUNED:
        data[k] = pd.read_csv(OUTPUTS_DIR / k / "cv_group" / "folds.csv")["test_f1"]
    fig, ax = plt.subplots(figsize=(9, 5.0))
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


def spread(vals, gap):
    """Posições de rótulo sem sobreposição: desce os rótulos próximos demais."""
    out, prev = {}, None
    for k, v in sorted(vals.items(), key=lambda kv: -kv[1]):
        y = v if prev is None else min(v, prev - gap)
        out[k], prev = y, y
    return out


def leakage_slope():
    """Split oficial (1 partição) x validação cruzada agrupada: a ordem dos modelos muda."""
    fig, ax = plt.subplots(figsize=(9, 5.2))
    dx = {"distilbert": -0.035, "bert": 0.0, "roberta": 0.035, "toxicbert_ft": 0.0}
    official, cv_mean = {}, {}
    for k in TUNED:
        official[k] = json.loads((OUTPUTS_DIR / k / "results.json").read_text())["test"]["f1"]
        cv = json.loads((OUTPUTS_DIR / k / "cv_group" / "cv_summary.json").read_text())
        m, sd = cv["test_mean"]["f1"], cv["test_std"]["f1"]
        cv_mean[k] = m
        ax.plot([0, 1 + dx[k]], [official[k], m], color=COLOR[k], linewidth=2.5, marker="o", ms=9,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.errorbar(1 + dx[k], m, yerr=sd, color=COLOR[k], elinewidth=2, capsize=0, zorder=2, alpha=0.45)
    name = {k: LABEL[k] for k in TUNED}
    for k, y in spread(official, 0.0065).items():
        ax.annotate(f"{name[k]}  {br(official[k])}", (-0.04, y), ha="right", va="center",
                    fontsize="medium", color=INK)
    for k, y in spread(cv_mean, 0.0065).items():
        ax.annotate(f"{br(cv_mean[k])}  {name[k]}", (1.1, y), ha="left", va="center",
                    fontsize="medium", color=INK)
    ax.set_xticks([0, 1], ["Split oficial\n(1 partição,\ncom vazamento)", "Validação cruzada\n(5 folds\npor partida)"], color=INK)
    ax.set_xlim(-0.95, 1.95)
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


def milhar(n):
    return f"{n:,}".replace(",", ".")


def oof_predictions():
    """Predições out-of-fold (validação cruzada agrupada) de todos os sistemas, por mensagem."""
    df = pd.read_csv(OUTPUTS_DIR / "roberta" / "cv_group" / "oof_predictions.csv")[["id", "label"]]
    for k in TUNED:
        o = pd.read_csv(OUTPUTS_DIR / k / "cv_group" / "oof_predictions.csv")
        df = df.merge(o[["id", "prob"]].rename(columns={"prob": k}), on="id")
        df[k] = (df[k] > 0.5).astype(int)
    b = pd.read_csv(OUTPUTS_DIR / "baseline_toxic_bert" / "scores.csv")
    df = df.merge(b.rename(columns={"score": "toxic-bert"}), on="id")
    df["toxic-bert"] = (df["toxic-bert"] >= 0.45).astype(int)
    return df


def confusion(keys, name, ncols=None, panel=(4.6, 4.3)):
    """Matriz de confusão por sistema; cor = fração da linha (classe real)."""
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.metrics import confusion_matrix
    df = oof_predictions()
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f3ef", BLUE_SEQ])
    ncols = ncols or len(keys)
    nrows = int(np.ceil(len(keys) / ncols))
    slide = SUFFIX == "_slide"
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel[0] * ncols, panel[1] * nrows), squeeze=False)
    names = [["VN", "FP"], ["FN", "VP"]]
    for n, (ax, k) in enumerate(zip(axes.flat, keys)):
        cm = confusion_matrix(df["label"], df[k])
        rate = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rate, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                c = "white" if rate[i, j] > 0.55 else INK
                ax.text(j, i, f"{names[i][j]}\n{milhar(cm[i, j])}\n{pct(rate[i, j], d=1)}",
                        ha="center", va="center", color=c, fontsize="medium", linespacing=1.3)
        ax.set_xticks([0, 1], ["não tóxica", "tóxica"])
        ax.set_yticks([0, 1], ["não tóxica", "tóxica"], rotation=90, va="center")
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")
        if ncols > 2 and n % ncols:          # numa linha só: eixo Y só no primeiro painel
            ax.set_yticks([])
            ax.set_ylabel("")
        ax.set_title(LABEL[k], color=COLOR[k] if k != "toxic-bert" else INK2,
                     fontweight="bold", fontsize="medium")
        ax.grid(False)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.tight_layout(w_pad=1.2 if ncols > 2 else 2.5)
    save(fig, name)


def agreement():
    """Concordância (kappa de Cohen) entre as predições dos sistemas, par a par."""
    from sklearn.metrics import cohen_kappa_score
    from matplotlib.colors import LinearSegmentedColormap
    df = oof_predictions()
    keys = ["toxic-bert", "distilbert", "bert", "roberta", "toxicbert_ft", "label"]
    names = [LABEL[k] if k != "toxic-bert" else "toxic-bert" for k in keys[:-1]] + ["Rótulo humano"]
    n = len(keys)
    m = np.array([[cohen_kappa_score(df[a], df[b]) for b in keys] for a in keys])
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f3ef", BLUE_SEQ])
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    mask = np.triu(np.ones_like(m, dtype=bool))
    VMIN, VMAX = 0.3, 0.9
    ax.imshow(np.where(mask, np.nan, m), cmap=cmap, vmin=VMIN, vmax=VMAX)
    for i in range(n):
        for j in range(i):
            ax.text(j, i, br(m[i, j], 2), ha="center", va="center", fontsize="medium",
                    color="white" if (m[i, j] - VMIN) / (VMAX - VMIN) > 0.5 else INK)
    for t in np.arange(0.5, n - 1, 1):
        ax.axhline(t, color="white", lw=3)
        ax.axvline(t, color="white", lw=3)
    ax.set_xticks(range(n - 1), names[:-1], rotation=30, ha="right")
    ax.set_yticks(range(1, n), names[1:])
    ax.set_xlim(-0.5, n - 1.5)
    ax.set_ylim(n - 0.5, 0.5)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "fig_agreement")
    return m


def word_heatmap(name="fig_word_heatmap", msg_ids=None):
    """Contribuição de cada palavra (oclusão, log-odds): RoBERTa ajustado x toxic-bert."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    df = pd.read_csv(OUTPUTS_DIR / "attribution" / "word_occlusion.csv")
    if msg_ids is not None:
        df = df[df.msg_id.isin(msg_ids)]
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f4f3ef", "#eb6834"])
    LIM = 4.0
    norm = Normalize(-LIM, LIM)
    slide = SUFFIX == "_slide"
    msgs = list(dict.fromkeys(df.msg_id))
    # o mesmo modelo antes e depois do ajuste fino: isola o efeito do ajuste
    models = [("toxicbert_ft", "toxic-bert ajustado"), ("toxic-bert", "toxic-bert (sem ajuste)")]
    CH, GAP, ROW = 0.62, 0.55, 1.0          # largura por caractere, espaço entre palavras, altura da linha
    widths = {}
    for mid in msgs:
        words = df[(df.msg_id == mid) & (df.model == models[0][0])].sort_values("pos").word
        widths[mid] = sum(len(w) * CH + 0.9 for w in words) + GAP * (len(words) - 1)
    W = max(widths.values()) + (3.6 if slide else 2.6)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 0.62 * len(msgs) + (1.6 if slide else 1.3)))
    for ax, (key, title) in zip(axes, models):
        for r, mid in enumerate(msgs):
            d = df[(df.msg_id == mid) & (df.model == key)].sort_values("pos")
            x, y = 0.0, -r * ROW
            for w, v in zip(d.word, d.delta):
                cw = len(w) * CH + 0.9
                ax.add_patch(Rectangle((x, y - 0.38), cw, 0.76, facecolor=cmap(norm(v)),
                                       edgecolor="white", linewidth=1.5))
                ax.text(x + cw / 2, y, w, ha="center", va="center", family="DejaVu Sans Mono",
                        fontsize="medium", color="white" if abs(v) > 0.6 * LIM else INK)
                x += cw + GAP
            p_full = d.p_full.iloc[0]
            ax.text(W - 0.1, y, pct(p_full), ha="right", va="center", fontsize="medium",
                    color=INK, fontweight="bold" if p_full >= (0.45 if key == "toxic-bert" else 0.5) else "normal")
        ax.set_xlim(-0.2, W)
        ax.set_ylim(-(len(msgs) - 1) * ROW - 0.6, 0.9)
        ax.text(0, 0.75, title, ha="left", va="center", fontweight="bold", fontsize="medium",
                color=COLOR[key] if key != "toxic-bert" else INK2)
        ax.text(W - 0.1, 0.75, "P(tóxica)", ha="right", va="center", fontsize="small", color=INK2)
        ax.axis("off")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    if slide:
        cax = fig.add_axes([0.3, 0.1, 0.4, 0.045])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-LIM, 0, LIM])
        cb.ax.set_xticklabels(["← não tóxica", "0", "tóxica →"], fontsize="small")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.25, wspace=0.08)
    else:
        cax = fig.add_axes([0.33, 0.04, 0.34, 0.035])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-LIM, -2, 0, 2, LIM])
        cb.ax.set_xticklabels([f"≤ −{LIM:.0f}", "−2", "0", "+2", f"≥ +{LIM:.0f}"], fontsize="small")
        cb.set_label("← puxa para não tóxica     contribuição da palavra (log-odds)     puxa para tóxica →",
                     fontsize="small", color=INK2)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.17, wspace=0.08)
    cb.outline.set_visible(False)
    save(fig, name)


if __name__ == "__main__":
    fold_f1()
    leakage_slope()
    context_bars()
    phase_line()
    mention_bars()
    confusion(["toxic-bert", "distilbert", "bert", "roberta", "toxicbert_ft"], "fig_confusion", ncols=5,
              panel=(3.1, 3.3))
    agreement()
    word_heatmap()
    # versões para slides lado a lado: mesma figura, fonte bem maior
    plt.rcParams["font.size"] = 21
    SUFFIX = "_slide"
    context_bars()
    phase_line()
    mention_bars()
    confusion(["toxic-bert", "toxicbert_ft"], "fig_confusion")   # o mesmo modelo, antes e depois do ajuste
    word_heatmap(msg_ids=[0, 1, 2, 5])
