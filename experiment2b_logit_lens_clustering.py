"""Experiment 2b: Logit lens on Smolensky's words.

We take the difference vectors and project them through the unembedding matrix
to get a logit score per vocabulary token. We check a small set of words —
the ones Smolensky mentions plus a few obvious additions — without pre-assigning
any categories. The data shows which words are shared vs context-specific.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from shared import get_model, extract_difference_vectors, get_residual, make_sentences, CONTEXTS, LAYER


# Smolensky's words + a few obvious per-context additions, ungrouped
WORDS = [
    "hot", "brown", "liquid", "dark", "warm", "bitter", "steam",
    "porcelain", "ceramic", "handle", "mug", "saucer",
    "metal", "aluminum", "tin", "sealed", "cold",
    "leaves", "bark", "branches", "cherry", "berries", "ripe",
    "drinking", "holding", "carrying", "pouring", "morning",
]


def get_token_id(model, word: str) -> int | None:
    tokens_sp = model.to_tokens(" " + word, prepend_bos=False)[0]
    if len(tokens_sp) == 1:
        return tokens_sp[0].item()
    tokens = model.to_tokens(word, prepend_bos=False)[0]
    if len(tokens) == 1:
        return tokens[0].item()
    return None


def project_to_vocab(model, vec: torch.Tensor) -> torch.Tensor:
    normed = model.ln_final(vec.unsqueeze(0).float())
    logits = model.unembed(normed)
    return logits[0]


def run():
    model = get_model()

    print("Extracting coffee difference vectors...")
    delta_coffee = extract_difference_vectors(model, "coffee", LAYER)

    # Resolve tokens
    words = []
    token_ids = []
    for word in WORDS:
        tid = get_token_id(model, word)
        if tid is not None:
            words.append(word)
            token_ids.append(tid)
        else:
            print(f"  Skipping '{word}' (multi-token)")
    print(f"{len(words)} words resolved")

    # Build logit matrix
    logit_matrix = np.zeros((len(words), len(CONTEXTS)))
    for j, ctx in enumerate(CONTEXTS):
        logits = project_to_vocab(model, delta_coffee[ctx])
        for i, tid in enumerate(token_ids):
            logit_matrix[i, j] = logits[tid].item()

    # Print
    print(f"\n{'word':15s}  {'cup':>6s}  {'can':>6s}  {'tree':>6s}  {'man':>6s}")
    for i, word in enumerate(words):
        vals = "  ".join(f"{logit_matrix[i, j]:6.1f}" for j in range(len(CONTEXTS)))
        print(f"{word:15s}  {vals}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, max(8, len(words) * 0.35)))
    sns.heatmap(
        logit_matrix, annot=True, fmt=".1f", cmap="RdBu_r",
        xticklabels=CONTEXTS, yticklabels=words,
        center=0, ax=ax,
        cbar_kws={"label": "Logit score"},
    )
    ax.set_title(f"Logit Lens: Δ_coffee probe words (layer {LAYER})")
    plt.tight_layout()
    plt.savefig("plots/exp2b_logit_lens_datadriven.png", dpi=150, bbox_inches="tight")
    print("\nSaved plots/exp2b_logit_lens_datadriven.png")
    plt.close()

    # === Raw "with" and "without" heatmaps (safety check) ===
    print("\nExtracting raw residuals for with/without sentences...")
    sentences = make_sentences("coffee")
    logit_matrix_with = np.zeros((len(words), len(CONTEXTS)))
    logit_matrix_without = np.zeros((len(words), len(CONTEXTS)))
    for j, ctx in enumerate(CONTEXTS):
        with_sent, without_sent = sentences[ctx]
        r_with = get_residual(model, with_sent, LAYER)
        r_without = get_residual(model, without_sent, LAYER)
        logits_with = project_to_vocab(model, r_with)
        logits_without = project_to_vocab(model, r_without)
        for i, tid in enumerate(token_ids):
            logit_matrix_with[i, j] = logits_with[tid].item()
            logit_matrix_without[i, j] = logits_without[tid].item()

    for label, matrix, filename in [
        ("with coffee", logit_matrix_with, "exp2b_logit_lens_with.png"),
        ("without coffee", logit_matrix_without, "exp2b_logit_lens_without.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, max(8, len(words) * 0.35)))
        sns.heatmap(
            matrix, annot=True, fmt=".1f", cmap="RdBu_r",
            xticklabels=CONTEXTS, yticklabels=words,
            center=0, ax=ax,
            cbar_kws={"label": "Logit score"},
        )
        ax.set_title(f"Logit Lens: \"the X {label}\" probe words (layer {LAYER})")
        plt.tight_layout()
        plt.savefig(f"plots/{filename}", dpi=150, bbox_inches="tight")
        print(f"Saved plots/{filename}")
        plt.close()

    # Save
    results = {
        "layer": LAYER,
        "words": words,
        "logit_matrix_difference": logit_matrix.tolist(),
        "logit_matrix_with": logit_matrix_with.tolist(),
        "logit_matrix_without": logit_matrix_without.tolist(),
    }
    with open("results/exp2b_logit_lens_datadriven.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results/exp2b_logit_lens_datadriven.json")


if __name__ == "__main__":
    run()
