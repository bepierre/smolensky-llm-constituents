"""2b-style heatmaps for the DIFFERENCE vector across all prompt templates."""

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

TEMPLATES = [
    ("the {ctx} {cond} coffee", "last", "original @last"),
    ("What applies to: the {ctx} {cond} coffee?", "?", "question @?"),
    ("What applies to: the {ctx} {cond} coffee?<eos>", "last", "question @eos"),
    ("What applies to: the {ctx} {cond} coffee?\n", "last", "question @newline"),
    ("What applies to: the {ctx} {cond} coffee.\n", "last", "period @newline"),
]


def get_token_id(model, word):
    tokens_sp = model.to_tokens(" " + word, prepend_bos=False)[0]
    if len(tokens_sp) == 1:
        return tokens_sp[0].item()
    tokens = model.to_tokens(word, prepend_bos=False)[0]
    if len(tokens) == 1:
        return tokens[0].item()
    return None


def get_residual_at(model, text, extract_pos, layer=LAYER):
    tokens = model.to_tokens(text, prepend_bos=True)
    _, cache = model.run_with_cache(tokens)
    hook_name = f"blocks.{layer}.hook_resid_post"
    resid = cache[hook_name][0]
    if extract_pos == "last":
        return resid[-1, :]
    extract_tid = model.to_tokens(extract_pos, prepend_bos=False)[0, 0].item()
    token_list = tokens[0].tolist()
    positions = [i for i, t in enumerate(token_list) if t == extract_tid]
    if not positions:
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

    for tmpl, extract_pos, label in TEMPLATES:
        matrix = np.zeros((len(words), len(CONTEXTS)))
        for j, ctx in enumerate(CONTEXTS):
            sent_with = tmpl.format(ctx=ctx, cond="with")
            sent_without = tmpl.format(ctx=ctx, cond="without")
            r_with = get_residual_at(model, sent_with, extract_pos)
            r_without = get_residual_at(model, sent_without, extract_pos)
            delta = r_with - r_without
            logits = project_to_vocab(model, delta)
            for i, tid in enumerate(token_ids):
                matrix[i, j] = logits[tid].item()

        fig, ax = plt.subplots(figsize=(8, max(8, len(words) * 0.35)))
        sns.heatmap(
            matrix, annot=True, fmt=".1f", cmap="RdBu_r",
            xticklabels=CONTEXTS, yticklabels=words,
            center=0, ax=ax,
            cbar_kws={"label": "Logit score"},
        )
        safe_label = label.replace("@", "at_").replace(" ", "_").replace("?", "qmark")
        ax.set_title(f"Δ_coffee logit lens — {label} (layer {LAYER})")
        plt.tight_layout()
        fname = f"plots/explore_diff_{safe_label}.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"Saved {fname}")
        plt.close()


if __name__ == "__main__":
    run()
