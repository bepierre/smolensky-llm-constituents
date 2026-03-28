"""Generate 2b-style heatmap figures for 'What applies to: the X with/without coffee?'
extracting at '?' — one figure per condition."""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from shared import get_model, LAYER, CONTEXTS

WORDS = [
    "hot", "brown", "liquid", "dark", "warm", "bitter", "steam",
    "porcelain", "ceramic", "handle", "mug", "saucer",
    "metal", "aluminum", "tin", "sealed", "cold",
    "leaves", "bark", "branches", "cherry", "berries", "ripe",
    "drinking", "holding", "carrying", "pouring", "morning",
]


def get_token_id(model, word):
    tokens_sp = model.to_tokens(" " + word, prepend_bos=False)[0]
    if len(tokens_sp) == 1:
        return tokens_sp[0].item()
    tokens = model.to_tokens(word, prepend_bos=False)[0]
    if len(tokens) == 1:
        return tokens[0].item()
    return None


def get_residual_at_token(model, text, extract_token_str, layer=LAYER):
    tokens = model.to_tokens(text, prepend_bos=True)
    _, cache = model.run_with_cache(tokens)
    hook_name = f"blocks.{layer}.hook_resid_post"
    resid = cache[hook_name][0]
    extract_tid = model.to_tokens(extract_token_str, prepend_bos=False)[0, 0].item()
    token_list = tokens[0].tolist()
    positions = [i for i, t in enumerate(token_list) if t == extract_tid]
    if not positions:
        print(f"  WARNING: '{extract_token_str}' not found in: {text}")
        return resid[-1, :]
    return resid[positions[-1], :]


def project_to_vocab(model, vec):
    normed = model.ln_final(vec.unsqueeze(0).float())
    logits = model.unembed(normed)
    return logits[0]


def run():
    model = get_model()

    words = []
    token_ids = []
    for w in WORDS:
        tid = get_token_id(model, w)
        if tid is not None:
            words.append(w)
            token_ids.append(tid)
        else:
            print(f"  Skipping '{w}' (multi-token)")
    print(f"{len(words)} words resolved")

    matrices = {}
    for condition in ("with", "without"):
        matrix = np.zeros((len(words), len(CONTEXTS)))
        for j, ctx in enumerate(CONTEXTS):
            sent = f"What applies to: the {ctx} {condition} coffee?"
            r = get_residual_at_token(model, sent, "?")
            logits = project_to_vocab(model, r)
            for i, tid in enumerate(token_ids):
                matrix[i, j] = logits[tid].item()
        matrices[condition] = matrix

    # Plot each condition
    for condition, matrix, filename in [
        ("with coffee", matrices["with"], "exp2b_whatapplies_with.png"),
        ("without coffee", matrices["without"], "exp2b_whatapplies_without.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, max(8, len(words) * 0.35)))
        sns.heatmap(
            matrix, annot=True, fmt=".1f", cmap="RdBu_r",
            xticklabels=CONTEXTS, yticklabels=words,
            center=0, ax=ax,
            cbar_kws={"label": "Logit score"},
        )
        ax.set_title(f"Logit Lens @'?': \"What applies to: the X {condition}?\" (layer {LAYER})")
        plt.tight_layout()
        plt.savefig(f"plots/{filename}", dpi=150, bbox_inches="tight")
        print(f"Saved plots/{filename}")
        plt.close()


if __name__ == "__main__":
    run()
