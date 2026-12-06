"""Figuras de interpretabilidade (SHAP, contrafactuais, LIME) em figures/ (versionada).

Segue as convenções de figures.py: mesmas cores por sistema (toxic-bert sem ajuste
em cinza), vírgula decimal, sem título interno, PDF vetorial + PNG.
Lê os CSVs de outputs/interpretability/ (rode antes explain_shap.py,
counterfactual.py e explain_lime.py).

Uso:  python figures_interpretability.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from config import OUTPUTS_DIR
from figures import COLOR, GRID, INK, INK2, LABEL, MUTED, SYSTEMS, br, pct, save

IN = OUTPUTS_DIR / "interpretability"
KEYS = [k for k, _, _ in SYSTEMS]                      # toxic-bert, distilbert, bert, roberta, toxicbert_ft
COL_LABEL = {k: l for k, l, _ in SYSTEMS}              # rótulos com quebra de linha
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f3ef", "#2a78d6"])
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f4f3ef", "#eb6834"])
CATEGORY_ORDER = ["insulto/palavrão", "jargão do LoL", "campeão", "posição", "outras"]
MIN_COUNT = 5


def _heatmap(ax, values, cmap, norm, fmt, text_switch):
    ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize="small",
                    color="white" if text_switch(v) else INK)
    for t in np.arange(0.5, values.shape[1] - 1, 1):
        ax.axvline(t, color="white", lw=2.5)
    for t in np.arange(0.5, values.shape[0] - 1, 1):
        ax.axhline(t, color="white", lw=2.5)
    ax.set_xticks(range(len(KEYS)), [COL_LABEL[k] for k in KEYS], fontsize="small")
    ax.xaxis.tick_top()
    for lab, k in zip(ax.get_xticklabels(), KEYS):
        lab.set_color(INK2 if k == "toxic-bert" else INK)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _colorbar(fig, ax, cmap, norm, ticks, labels, label):
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.03, ticks=ticks, aspect=40)
    cb.ax.set_xticklabels(labels, fontsize="small")
    cb.set_label(label, fontsize="small", color=INK2)
    cb.outline.set_visible(False)


# ------------------------------------------------------------------ SHAP
def finetune_shift(n_each=8):
    """toxic-bert antes x depois do ajuste fino: SHAP médio das palavras que mais mudaram."""
    d = pd.read_csv(IN / "shap" / "finetune_shift_toxicbert.csv").dropna(subset=["change"])
    d = pd.concat([d.nsmallest(n_each, "change"), d.nlargest(n_each, "change")]).sort_values("change")
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(d) + 1.3))
    y = np.arange(len(d))
    before, after = COLOR["toxic-bert"], COLOR["toxicbert_ft"]
    ax.hlines(y, d.mean_shap_before, d.mean_shap_after, color=GRID, linewidth=3, zorder=2)
    ax.scatter(d.mean_shap_before, y, s=70, color=before, edgecolor="white", linewidth=1.5, zorder=3)
    ax.scatter(d.mean_shap_after, y, s=70, color=after, edgecolor="white", linewidth=1.5, zorder=4)
    ax.axvline(0, color=INK2, linewidth=1, zorder=1)
    ax.set_yticks(y, d.token, family="DejaVu Sans Mono", color=INK)
    xmax = max(d.mean_shap_before.max(), d.mean_shap_after.max())
    for yi, s in zip(y, d.share_in_toxic_msgs):
        ax.annotate(pct(s), (xmax * 1.08, yi), ha="left", va="center", fontsize="small", color=INK2)
    ax.annotate("em msgs\ntóxicas", (xmax * 1.08, len(d) - 0.2), ha="left", va="bottom", fontsize="x-small",
                color=INK2)
    ax.axhline(n_each - 0.5, color=INK2, linestyle=":", linewidth=1)
    ax.set_xlim(min(-2, d[["mean_shap_before", "mean_shap_after"]].min().min() - 0.5), xmax * 1.25)
    ax.set_ylim(-0.6, len(d) - 0.1)
    ax.set_xlabel("SHAP médio da palavra (log-odds de 'tóxica')")
    br_x(ax, 0)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color=before, label="toxic-bert sem ajuste"),
                       Line2D([], [], marker="o", ls="", ms=9, color=after, label="toxic-bert ajustado")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize="small")
    save(fig, "fig_interp_finetune_shift")


def br_x(ax, d):
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: num(v, d)))


def num(v, d=1, sign=False):
    """Vírgula decimal e sinal de menos tipográfico (−)."""
    s = br(v, d).replace("-", "−")
    return ("+" + s) if sign and v > 0 else s


def word_heatmap(top=7, extra=("kill", "die", "report", "feed", "gg", "ez", "team")):
    """SHAP médio das palavras mais importantes, por sistema (mesmas palavras nas 5 colunas)."""
    w = pd.read_csv(IN / "shap" / "word_importance.csv")
    w = w[(w["count"] >= MIN_COUNT) & (w.token.notna())]
    tokens = set(extra)
    for k in KEYS:
        tokens |= set(w[w.model == k].nlargest(top, "mean_shap").token)
    t = w[w.token.isin(tokens)].pivot(index="token", columns="model", values="mean_shap")[KEYS]
    t = t.loc[t.mean(axis=1).sort_values(ascending=False).index]
    LIM = 10
    norm = Normalize(-LIM, LIM)
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(t) + 1.8))
    _heatmap(ax, t.to_numpy(), DIV, norm, lambda v: num(v, 1), lambda v: abs(v) > 0.6 * LIM)
    counts = w.groupby("token")["count"].first()
    ax.set_yticks(range(len(t)), [f"{tok}  (n={counts[tok]})" for tok in t.index], family="DejaVu Sans Mono",
                  color=INK)
    _colorbar(fig, ax, DIV, norm, [-LIM, -5, 0, 5, LIM], [f"≤ −{LIM}", "−5", "0", "+5", f"≥ +{LIM}"],
              "← puxa para não tóxica     SHAP médio (log-odds)     puxa para tóxica →")
    save(fig, "fig_interp_word_heatmap")


def categories():
    """SHAP médio por categoria de palavra, por sistema."""
    c = pd.read_csv(IN / "shap" / "category_summary.csv")
    c = c.assign(w=c.n * c.mean_shap).groupby(["category", "model"]).agg(n=("n", "sum"), w=("w", "sum"))
    c = (c.w / c.n).unstack("model")[KEYS].loc[CATEGORY_ORDER[::-1]]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(c))
    off = np.linspace(-0.28, 0.28, len(KEYS))
    for dk, k in zip(off, KEYS):
        ax.scatter(c[k], y + dk, s=60, color=COLOR[k], edgecolor="white", linewidth=1.3, zorder=3,
                   label=LABEL[k])
    for yi, cat in enumerate(c.index):
        lo, hi = c.loc[cat].min(), c.loc[cat].max()
        ax.annotate(f"{num(lo, 1)} a {num(hi, 1)}", (hi, yi), xytext=(12, 0), textcoords="offset points",
                    va="center", fontsize="small", color=INK2)
    ax.axvline(0, color=INK2, linewidth=1, zorder=1)
    ax.set_yticks(y, c.index, color=INK)
    ax.set_ylim(-0.6, len(c) - 0.4)
    ax.set_xlim(-1, c.to_numpy().max() + 1.8)
    ax.set_xlabel("SHAP médio da palavra (log-odds de 'tóxica'), teste oficial")
    br_x(ax, 0)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="center right", fontsize="small", handletextpad=0.2)
    save(fig, "fig_interp_categories")


# ------------------------------------------------------------------ contrafactuais
def champion_swap():
    """Mudança média do log-odds ao trocar o campeão citado por cada um dos 12 campeões."""
    b = pd.read_csv(IN / "counterfactual" / "champion_target_bias.csv", index_col="target")[KEYS]
    b = b.loc[b.mean(axis=1).sort_values(ascending=False).index]
    inv = pd.read_csv(IN / "counterfactual" / "invariance_pairs.csv")
    flips = inv[inv.test == "campeão"].groupby(["target", "model"]).flip.mean().unstack()[KEYS].loc[b.index]
    LIM = 2
    norm = Normalize(-LIM, LIM)
    fig, ax = plt.subplots(figsize=(8.2, 0.48 * len(b) + 1.9))
    vals = b.to_numpy()
    _heatmap(ax, vals, DIV, norm, lambda v: num(v, 1, sign=True), lambda v: abs(v) > 0.65 * LIM)
    for i in range(vals.shape[0]):  # taxa de decisões trocadas, quando relevante
        for j in range(vals.shape[1]):
            if flips.iat[i, j] >= 0.10:
                ax.text(j, i + 0.32, f"{pct(flips.iat[i, j])} trocam", ha="center", va="center",
                        fontsize="xx-small", color="white" if abs(vals[i, j]) > 0.65 * LIM else INK)
    ax.set_yticks(range(len(b)), b.index, color=INK)
    _colorbar(fig, ax, DIV, norm, [-LIM, -1, 0, 1, LIM], [f"≤ −{LIM}", "−1", "0", "+1", f"≥ +{LIM}"],
              "← menos tóxica     mudança média do log-odds ao trocar para o campeão     mais tóxica →")
    save(fig, "fig_interp_champion_swap")


def obfuscation():
    """Fração das mensagens tóxicas detectadas que continua detectada após a ofuscação."""
    s = pd.read_csv(IN / "counterfactual" / "obfuscation_summary.csv")
    s = s[~s.test.str.startswith("controle")]
    t = s.pivot(index="test", columns="model", values="still_detected")[KEYS]
    t = t.loc[t.mean(axis=1).sort_values(ascending=False).index]
    example = {"asterisco": "f*ck, n*ob", "letra repetida": "fuuuck, noooob", "letras trocadas": "fukc, nobo",
               "leet": "sh1t, n00b", "espaçado": "f u c k, n o o b"}
    norm = Normalize(0, 1)
    fig, ax = plt.subplots(figsize=(8.6, 0.6 * len(t) + 1.9))
    _heatmap(ax, t.to_numpy(), SEQ, norm, lambda v: pct(v), lambda v: v > 0.55)
    ax.set_yticks(range(len(t)), [f"{x}\n{example.get(x, '')}" for x in t.index], color=INK, fontsize="small")
    _colorbar(fig, ax, SEQ, norm, [0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"],
              "continua detectada (entre as tóxicas que o modelo detectava antes)")
    save(fig, "fig_interp_obfuscation")


def minimal_pairs():
    """P(tóxica) de cada frase escrita à mão; contorno = decisão diferente do rótulo esperado."""
    from matplotlib.patches import Rectangle
    mp = pd.read_csv(IN / "counterfactual" / "minimal_pairs.csv")
    order = list(dict.fromkeys(mp.text))
    prob = mp.pivot(index="text", columns="model", values="prob").loc[order, KEYS]
    wrong = mp.pivot(index="text", columns="model", values="correct").loc[order, KEYS] == 0
    meta = mp.drop_duplicates("text").set_index("text").loc[order]
    norm = Normalize(0, 1)
    fig, ax = plt.subplots(figsize=(9.6, 0.36 * len(order) + 1.9))
    _heatmap(ax, prob.to_numpy(), SEQ, norm, lambda v: br(v, 2), lambda v: v > 0.55)
    for i in range(len(order)):
        for j in range(len(KEYS)):
            if wrong.iat[i, j]:
                ax.add_patch(Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, fill=False, edgecolor=INK, lw=1.8))
    labels = [f"{t}  [{'tóxica' if e else 'não tóxica'}]" for t, e in zip(order, meta.expected)]
    ax.set_yticks(range(len(order)), labels, family="DejaVu Sans Mono", fontsize="x-small", color=INK)
    groups = meta.group.tolist()
    for i in range(1, len(groups)):
        if groups[i] != groups[i - 1]:
            ax.axhline(i - 0.5, color=INK2, lw=1.2)
    for g in dict.fromkeys(groups):
        rows = [i for i, x in enumerate(groups) if x == g]
        ax.annotate(g, (len(KEYS) - 0.45, np.mean(rows)), xytext=(10, 0), textcoords="offset points",
                    rotation=270, ha="center", va="center", fontsize="x-small", color=INK2,
                    annotation_clip=False)
    _colorbar(fig, ax, SEQ, norm, [0, 0.5, 1], ["0", "0,5", "1"],
              "P(tóxica); contorno = decisão diferente do rótulo esperado (entre colchetes)")
    save(fig, "fig_interp_minimal_pairs")


# ------------------------------------------------------------------ LIME x SHAP x oclusão
def method_agreement():
    """Concordância entre os métodos de explicação, por sistema (amostra de 500 mensagens)."""
    a = pd.read_csv(IN / "lime" / "agreement.csv")
    a = a[a.messages == "todas"]
    names = {"shap x lime": "SHAP × LIME", "shap x occlusion": "SHAP × oclusão", "lime x occlusion": "LIME × oclusão"}
    pairs = list(names)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    off = np.linspace(-0.26, 0.26, len(KEYS))
    for ax, (metric, xlabel) in zip(axes, [("spearman_mean", "Correlação de Spearman média\n(mensagens com ≥ 3 palavras)"),
                                           ("top1_agreement", "Mesma palavra mais importante\n(mensagens com ≥ 2 palavras)")]):
        t = a.pivot(index="pair", columns="model", values=metric).loc[pairs, KEYS]
        for dk, k in zip(off, KEYS):
            ax.scatter(t[k], np.arange(len(pairs)) + dk, s=60, color=COLOR[k], edgecolor="white", linewidth=1.3,
                       zorder=3, label=LABEL[k])
        ax.set_xlim(0.6, 1.0)
        ax.set_xlabel(xlabel)
        if metric == "top1_agreement":
            ax.xaxis.set_major_formatter(plt.FuncFormatter(pct))
        else:
            br_x(ax, 1)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(pairs)), [names[p] for p in pairs], color=INK)
    axes[0].set_ylim(-0.5, len(pairs) - 0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize="small", bbox_to_anchor=(0.55, -0.12),
               handletextpad=0.2)
    fig.tight_layout(w_pad=2)
    save(fig, "fig_interp_method_agreement")


if __name__ == "__main__":
    finetune_shift()
    word_heatmap()
    categories()
    champion_swap()
    obfuscation()
    minimal_pairs()
    method_agreement()
