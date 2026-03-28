"""Full probe-word tables for 'What applies to: the X with/without coffee?'
extracting at '?' — across all 4 contexts."""

import torch
import numpy as np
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
    print(f"{len(words)} words resolved\n")

    for condition in ("with", "without"):
        print(f"\n=== \"What applies to: the X {condition} coffee?\" — extract @'?' ===")
        print(f"{'word':15s}  {'cup':>7s}  {'can':>7s}  {'tree':>7s}  {'man':>7s}")

        matrix = np.zeros((len(words), len(CONTEXTS)))
        for j, ctx in enumerate(CONTEXTS):
            sent = f"What applies to: the {ctx} {condition} coffee?"
            r = get_residual_at_token(model, sent, "?")
            logits = project_to_vocab(model, r)
            for i, tid in enumerate(token_ids):
                matrix[i, j] = logits[tid].item()

        for i, word in enumerate(words):
            vals = "  ".join(f"{matrix[i, j]:7.1f}" for j in range(len(CONTEXTS)))
            print(f"{word:15s}  {vals}")

        # Column means
        means = matrix.mean(axis=0)
        print(f"{'MEAN':15s}  " + "  ".join(f"{m:7.1f}" for m in means))

    # Also print the delta table
    print(f"\n=== DELTA (with - without) on the difference vector @'?' ===")
    print(f"{'word':15s}  {'cup':>7s}  {'can':>7s}  {'tree':>7s}  {'man':>7s}")
    delta_matrix = np.zeros((len(words), len(CONTEXTS)))
    for j, ctx in enumerate(CONTEXTS):
        sent_with = f"What applies to: the {ctx} with coffee?"
        sent_without = f"What applies to: the {ctx} without coffee?"
        r_with = get_residual_at_token(model, sent_with, "?")
        r_without = get_residual_at_token(model, sent_without, "?")
        delta = r_with - r_without
        logits = project_to_vocab(model, delta)
        for i, tid in enumerate(token_ids):
            delta_matrix[i, j] = logits[tid].item()

    for i, word in enumerate(words):
        vals = "  ".join(f"{delta_matrix[i, j]:7.1f}" for j in range(len(CONTEXTS)))
        print(f"{word:15s}  {vals}")
    means = delta_matrix.mean(axis=0)
    print(f"{'MEAN':15s}  " + "  ".join(f"{m:7.1f}" for m in means))


if __name__ == "__main__":
    run()
