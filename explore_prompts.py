"""Explore different prompt templates to find ones where 'without coffee'
gives low logits for coffee-related probe words."""

import torch
import numpy as np
from shared import get_model, get_residual, LAYER

COFFEE_PROBES = ["hot", "brown", "liquid", "dark", "warm", "bitter", "steam", "beans", "roasted", "brew"]
CONTEXT = "can"

TEMPLATES = [
    # Original
    ("the {ctx} with {concept}", "the {ctx} without {concept}"),
    # Analytical framing
    ("Describe: the {ctx} with {concept}.", "Describe: the {ctx} without {concept}."),
    ("Analyse: the {ctx} with {concept}.", "Analyse: the {ctx} without {concept}."),
    ("What attributes apply to: the {ctx} with {concept}?", "What attributes apply to: the {ctx} without {concept}?"),
    ("List properties of a {ctx} with {concept}:", "List properties of a {ctx} without {concept}:"),
    ("Properties of a {ctx} containing {concept}:", "Properties of an empty {ctx}:"),
    ("A {ctx} full of {concept} is", "An empty {ctx} is"),
    # Contrastive
    ("Think about a {ctx} that contains {concept}.", "Think about a {ctx} that contains nothing."),
    ("Imagine a {ctx} filled with {concept}.", "Imagine an empty {ctx}."),
    # Minimal
    ("{ctx} with {concept}:", "{ctx} without {concept}:"),
    ("{ctx}, {concept}:", "{ctx}:"),
    # Embedding-style
    ("The following object has {concept} in it: {ctx}.", "The following object is empty: {ctx}."),
    ("A {concept}-filled {ctx}", "An empty {ctx}"),
    ("{concept} in a {ctx}", "nothing in a {ctx}"),
]


def get_token_id(model, word):
    tokens_sp = model.to_tokens(" " + word, prepend_bos=False)[0]
    if len(tokens_sp) == 1:
        return tokens_sp[0].item()
    tokens = model.to_tokens(word, prepend_bos=False)[0]
    if len(tokens) == 1:
        return tokens[0].item()
    return None


def project_to_vocab(model, vec):
    normed = model.ln_final(vec.unsqueeze(0).float())
    logits = model.unembed(normed)
    return logits[0]


def run():
    model = get_model()

    # Resolve probe token IDs
    probe_words = []
    probe_ids = []
    for w in COFFEE_PROBES:
        tid = get_token_id(model, w)
        if tid is not None:
            probe_words.append(w)
            probe_ids.append(tid)

    print(f"Probes: {probe_words}\n")
    print(f"{'Template':<60s}  condition   {'  '.join(f'{w:>6s}' for w in probe_words)}   mean")
    print("-" * 180)

    for with_tmpl, without_tmpl in TEMPLATES:
        with_sent = with_tmpl.format(ctx=CONTEXT, concept="coffee")
        without_sent = without_tmpl.format(ctx=CONTEXT, concept="coffee")

        for label, sent in [("WITH", with_sent), ("W/OUT", without_sent)]:
            r = get_residual(model, sent, LAYER)
            logits = project_to_vocab(model, r)
            vals = [logits[tid].item() for tid in probe_ids]
            mean = np.mean(vals)
            vals_str = "  ".join(f"{v:6.1f}" for v in vals)
            print(f"{sent:<60s}  {label:<10s}  {vals_str}   {mean:5.1f}")

        # Print the delta too
        r_with = get_residual(model, with_sent, LAYER)
        r_without = get_residual(model, without_sent, LAYER)
        delta = r_with - r_without
        logits_d = project_to_vocab(model, delta)
        vals_d = [logits_d[tid].item() for tid in probe_ids]
        mean_d = np.mean(vals_d)
        vals_str = "  ".join(f"{v:6.1f}" for v in vals_d)
        print(f"{'  → DELTA':<60s}  {'Δ':<10s}  {vals_str}   {mean_d:5.1f}")
        print()


if __name__ == "__main__":
    run()
