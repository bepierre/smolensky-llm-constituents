"""Experiment 2: Logit Lens Heatmap (Claims 1 & 4).

Projects difference vectors through the unembedding matrix and visualizes
probe word activations across contexts.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from shared import get_model, extract_difference_vectors, get_residual, make_sentences, CONTEXTS, LAYER


# Probe words organized by expected pattern
PROBE_SETS = {
    "Core coffee": [
        "brown", "hot", "liquid", "bitter", "caffeine",
        "roasted", "brew", "dark", "warm", "beans",
    ],
    "Cup-specific": ["porcelain", "ceramic", "handle", "mug", "saucer", "rim"],
    "Can-specific": ["metal", "aluminum", "tin", "sealed", "carbonated", "cold"],
    "Tree-specific": ["leaves", "bark", "branches", "shade", "plant", "cherry"],
    "Man-specific": ["drinking", "holding", "carrying", "morning", "awake"],
}


def get_token_id(model, word: str) -> int | None:
    """Get the single-token ID for a word. Returns None if multi-token."""
    tokens = model.to_tokens(word, prepend_bos=False)[0]
    if len(tokens) == 1:
        return tokens[0].item()
    # Try with leading space (common in BPE)
    tokens_sp = model.to_tokens(" " + word, prepend_bos=False)[0]
    if len(tokens_sp) == 1:
        return tokens_sp[0].item()
    # Take the first subtoken as fallback
    return tokens[0].item()


def project_to_vocab(model, vec: torch.Tensor) -> torch.Tensor:
    """Project a residual stream vector through the unembedding matrix."""
    # Apply final layer norm, then unembed
    normed = model.ln_final(vec.unsqueeze(0).float())
    logits = model.unembed(normed)  # (1, vocab_size)
    return logits[0]  # (vocab_size,)


def run():
    model = get_model()

    # === Safety check: logits for "with" and "without" sentences individually ===
    print("\n=== Safety check: raw logits BEFORE subtraction ===")
    sentences = make_sentences("coffee")
    raw_logits = {}  # {ctx: {"with": Tensor, "without": Tensor}}
    for ctx, (with_sent, without_sent) in sentences.items():
        r_with = get_residual(model, with_sent, LAYER)
        r_without = get_residual(model, without_sent, LAYER)
        raw_logits[ctx] = {
            "with": project_to_vocab(model, r_with),
            "without": project_to_vocab(model, r_without),
        }

    # Print top-20 tokens for each sentence
    for ctx in CONTEXTS:
        for condition in ("with", "without"):
            logits = raw_logits[ctx][condition]
            top_vals, top_ids = torch.topk(logits, 20)
            sent = sentences[ctx][0] if condition == "with" else sentences[ctx][1]
            print(f"\n  \"{sent}\" — top 20 next-token predictions:")
            for tid, val in zip(top_ids, top_vals):
                print(f"    {model.to_string([tid.item()]).strip():20s} {val.item():.2f}")

    # Extract coffee difference vectors
    print("\n\nExtracting coffee difference vectors...")
    delta_coffee = extract_difference_vectors(model, "coffee", LAYER)

    # Get token IDs for probe words
    print("Resolving probe tokens...")
    probe_words = []
    probe_ids = []
    probe_categories = []
    for category, words in PROBE_SETS.items():
        for word in words:
            tid = get_token_id(model, word)
            if tid is not None:
                probe_words.append(word)
                probe_ids.append(tid)
                probe_categories.append(category)

    print(f"  {len(probe_words)} probe words resolved to single tokens")

    # Probe logits for raw with/without sentences (safety check)
    logit_matrix_with = np.zeros((len(probe_words), len(CONTEXTS)))
    logit_matrix_without = np.zeros((len(probe_words), len(CONTEXTS)))
    for j, ctx in enumerate(CONTEXTS):
        for i, tid in enumerate(probe_ids):
            logit_matrix_with[i, j] = raw_logits[ctx]["with"][tid].item()
            logit_matrix_without[i, j] = raw_logits[ctx]["without"][tid].item()

    print("\n=== Probe logits: 'with coffee' sentences ===")
    print(f"{'word':15s}  {'cup':>7s}  {'can':>7s}  {'tree':>7s}  {'man':>7s}")
    for i, word in enumerate(probe_words):
        vals = "  ".join(f"{logit_matrix_with[i, j]:7.1f}" for j in range(len(CONTEXTS)))
        print(f"{word:15s}  {vals}")

    print("\n=== Probe logits: 'without coffee' sentences ===")
    print(f"{'word':15s}  {'cup':>7s}  {'can':>7s}  {'tree':>7s}  {'man':>7s}")
    for i, word in enumerate(probe_words):
        vals = "  ".join(f"{logit_matrix_without[i, j]:7.1f}" for j in range(len(CONTEXTS)))
        print(f"{word:15s}  {vals}")

    # Project each context's difference vector and collect probe logits
    logit_matrix = np.zeros((len(probe_words), len(CONTEXTS)))
    top_tokens_per_context = {}

    for j, ctx in enumerate(CONTEXTS):
        logits = project_to_vocab(model, delta_coffee[ctx])
        for i, tid in enumerate(probe_ids):
            logit_matrix[i, j] = logits[tid].item()

        # Also get top-20 tokens overall for this context
        top_vals, top_ids = torch.topk(logits, 20)
        top_tokens_per_context[ctx] = [
            (model.to_string([tid.item()]).strip(), val.item())
            for tid, val in zip(top_ids, top_vals)
        ]

    # Print top tokens per context (Claim 1 check)
    print("\n=== Top 20 tokens per context (Claim 1: interpretability) ===")
    for ctx in CONTEXTS:
        print(f"\n  {ctx}:")
        for token, val in top_tokens_per_context[ctx]:
            print(f"    {token:20s} {val:.2f}")

    # --- Plot: Probe heatmap ---
    fig, ax = plt.subplots(figsize=(10, 14))
    sns.heatmap(
        logit_matrix, annot=True, fmt=".1f", cmap="RdBu_r",
        xticklabels=CONTEXTS, yticklabels=probe_words,
        center=0, ax=ax,
        cbar_kws={"label": "Logit score"},
    )

    # Add category separators
    cumulative = 0
    for category, words in PROBE_SETS.items():
        count = sum(1 for w in words if w in probe_words)
        if count > 0:
            ax.axhline(y=cumulative, color="black", linewidth=1.5)
            ax.text(-0.5, cumulative + count / 2, category,
                    ha="right", va="center", fontsize=8, fontweight="bold",
                    rotation=0)
            cumulative += count

    ax.set_title(f"Logit Lens: Δ_coffee probe activations (layer {LAYER})")
    plt.tight_layout()
    plt.savefig("plots/exp2_logit_lens.png", dpi=150, bbox_inches="tight")
    print("\nSaved plots/exp2_logit_lens.png")
    plt.close()

    # --- Column correlation (feature-level similarity) ---
    print("\n=== Logit profile correlation between contexts ===")
    corr = np.corrcoef(logit_matrix.T)
    print(np.array2string(corr, precision=3))

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        corr, annot=True, fmt=".3f", cmap="RdYlBu_r",
        xticklabels=CONTEXTS, yticklabels=CONTEXTS,
        vmin=-1, vmax=1, ax=ax,
    )
    ax.set_title("Logit profile correlation between contexts")
    plt.tight_layout()
    plt.savefig("plots/exp2_logit_correlation.png", dpi=150, bbox_inches="tight")
    print("Saved plots/exp2_logit_correlation.png")
    plt.close()

    # --- Save results ---
    # Collect top-20 tokens for raw with/without sentences
    raw_top_tokens = {}
    for ctx in CONTEXTS:
        for condition in ("with", "without"):
            logits = raw_logits[ctx][condition]
            top_vals, top_ids = torch.topk(logits, 20)
            key = f"{ctx}_{condition}"
            raw_top_tokens[key] = [
                (model.to_string([tid.item()]).strip(), round(val.item(), 3))
                for tid, val in zip(top_ids, top_vals)
            ]

    results = {
        "layer": LAYER,
        "probe_words": probe_words,
        "probe_categories": probe_categories,
        "logit_matrix_difference": logit_matrix.tolist(),
        "logit_matrix_with": logit_matrix_with.tolist(),
        "logit_matrix_without": logit_matrix_without.tolist(),
        "top_tokens_per_context_difference": {
            ctx: [(t, round(v, 3)) for t, v in tokens]
            for ctx, tokens in top_tokens_per_context.items()
        },
        "top_tokens_per_context_raw": raw_top_tokens,
        "logit_profile_correlation": corr.tolist(),
    }
    with open("results/exp2_logit_lens.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results/exp2_logit_lens.json")


if __name__ == "__main__":
    run()
