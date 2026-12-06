"""Base comum das análises de interpretabilidade (SHAP, LIME e contrafactuais).

- Os 5 sistemas explicados: os 4 modelos ajustados (outputs/<modelo>/best_model)
  e o toxic-bert sem ajuste fino, como referência de "antes do fine-tuning".
- Saída explicada: log-odds da classe "tóxica", calculado direto dos logits
  (sem passar pela probabilidade, que satura em 0/1 nas mensagens muito tóxicas).
  Ajustados: logit(tóxica) - logit(não tóxica); toxic-bert: logit do rótulo "toxic".
- Dados: teste oficial (n=3034). Os best_model foram treinados no treino oficial,
  então explicar o treino seria explicar mensagens que o modelo já viu.
- Remover uma palavra = apagá-la do texto (mesma convenção da oclusão em attribution.py).
"""
import math
import re
from contextlib import contextmanager

import numpy as np
import torch

from config import MAX_LEN, OUTPUTS_DIR
from data import load_train_test
from game_context import ALIASES
from inference import load_models
from riot_api import get_champion_map, normalize_name

OUT_DIR = OUTPUTS_DIR / "interpretability"
MODEL_ORDER = ["toxicbert_ft", "roberta", "distilbert", "bert", "toxic-bert"]


def load_test():
    _, test_df = load_train_test()
    return test_df.reset_index(drop=True)


def load_explain_models():
    """Carrega os 5 sistemas na CPU; use on_gpu(model) para levar um de cada vez à GPU.

    Com os 5 na GPU ao mesmo tempo, a memória reservada pelo PyTorch enche os 8 GB
    e o Windows passa a usar a RAM como extensão, deixando tudo várias vezes mais lento."""
    models = {m.key: m for m in load_models(include_baseline=True, device="cpu")}
    missing = [k for k in MODEL_ORDER if k not in models]
    if missing:
        raise SystemExit(f"Modelos não encontrados em outputs/<modelo>/best_model: {missing}")
    return [models[k] for k in MODEL_ORDER]


@contextmanager
def on_gpu(model):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.model.to(device)
    model.device = device
    try:
        yield model
    finally:
        model.model.to("cpu")
        model.device = "cpu"
        if device == "cuda":
            torch.cuda.empty_cache()


def threshold_logodds(model):
    """Limiar de decisão do modelo convertido para log-odds (0,5 -> 0; 0,45 -> -0,20)."""
    t = model.default_threshold
    return math.log(t / (1 - t))


class LogOddsScorer:
    """f(textos) -> log-odds de "tóxica", com cache (as perturbações se repetem muito)."""

    def __init__(self, model, batch_size=512):
        self.model = model
        self.batch_size = batch_size
        self.cache = {}
        self.n_forward = 0
        self.threshold = threshold_logodds(model)

    @torch.no_grad()
    def _forward(self, texts):
        m = self.model
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = m.tokenizer(texts[i:i + self.batch_size], truncation=True, padding=True,
                              max_length=MAX_LEN, return_tensors="pt").to(m.device)
            logits = m.model(**enc).logits.float()
            if m.baseline:  # multi-rótulo (sigmoide): o logit já é o log-odds
                z = logits[:, m.toxic_idx]
            else:  # softmax de 2 classes: log-odds = diferença dos logits
                z = logits[:, m.toxic_idx] - logits[:, 1 - m.toxic_idx]
            out.append(z.cpu().numpy())
        self.n_forward += len(texts)
        return np.concatenate(out) if out else np.empty(0)

    def __call__(self, texts):
        todo = sorted({t for t in texts if t not in self.cache}, key=len)  # menos padding
        if todo:
            self.cache.update(zip(todo, self._forward(todo).tolist()))
        return np.array([self.cache[t] for t in texts], dtype=float)


def words_of(text):
    return text.split()


def join_words(words, keep):
    return " ".join(w for w, k in zip(words, keep) if k)


# ------------------------------------------------------------ categorias de palavra
def normalize_token(word):
    return re.sub(r"[^\w]", "", word.lower())


# Insultos e palavrões comuns no chat (também usados no teste de ofuscação).
INSULT_PATTERNS = [
    r"f+u+c*k+\w*", r"fck\w*", r"fk", r"sh+i+t+\w*", r"bitch\w*", r"cunt\w*", r"dick\w*",
    r"ass", r"asses", r"asshole\w*", r"retard\w*", r"idiot\w*", r"stupid\w*", r"n+o+o+b+s?",
    r"nub\w*", r"newb\w*", r"trash\w*", r"kys", r"fag\w*", r"moron\w*", r"dumb\w*", r"suck\w*",
    r"gay\w*", r"cancer\w*", r"autis\w*", r"whore\w*", r"slut\w*", r"nigg\w*", r"loser\w*",
    r"scrub\w*", r"garbage", r"useless", r"braindead", r"stfu", r"wtf", r"puss\w*", r"bastard\w*",
    r"crap\w*", r"damn\w*",
]
INSULT_RE = re.compile(r"^(?:" + "|".join(INSULT_PATTERNS) + r")$")

# Jargão do jogo que não é insulto por si só (inclui verbos "violentos" do jogo).
LOL_TERMS = {
    "gg", "wp", "ggwp", "ez", "gj", "ff", "ff20", "afk", "feed", "feeding", "feeder", "fed",
    "int", "inting", "inter", "troll", "trolling", "report", "reported", "gank", "ganks", "ganked",
    "carry", "lag", "lagging", "ult", "flash", "ward", "wards", "baron", "drag", "dragon", "tower",
    "turret", "farm", "cs", "push", "surrender", "tilt", "tilted", "uninstall", "elo", "smurf",
    "lane", "kill", "killed", "kills", "die", "died", "dead", "outplayed", "ks", "ping", "focus",
    "team", "noobteam", "lol", "lmao", "rofl", "omg", "pls", "plz", "ty", "thx", "np", "brb",
    "mia", "ss", "re", "oom", "cd", "dmg", "hp", "mana", "gold", "items", "build", "nerf", "op",
}
POSITION_TOKENS = {"top", "mid", "jungle", "jungler", "jung", "jg", "jgl", "bot", "botlane",
                   "adc", "supp", "support"}


def champion_tokens():
    """Formas de uma palavra que nomeiam um campeão (nome, id da Data Dragon ou apelido)."""
    champs = get_champion_map()
    tokens = {normalize_name(n) for n in champs} | {normalize_name(i["id"]) for i in champs.values()}
    tokens |= {normalize_name(a) for a in ALIASES}
    tokens |= {normalize_name(n.split()[0]) for n in champs if " " in n and len(n.split()[0]) > 3}
    return tokens - LOL_TERMS - POSITION_TOKENS


def word_category(token, champ_tokens):
    if not token:
        return "pontuação/emoji"
    if INSULT_RE.match(token):
        return "insulto/palavrão"
    if token in LOL_TERMS:
        return "jargão do LoL"
    if token in POSITION_TOKENS:
        return "posição"
    if token in champ_tokens:
        return "campeão"
    return "outras"
