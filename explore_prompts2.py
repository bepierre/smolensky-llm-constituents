"""Explore prompt wrappers around Smolensky's exact phrases, extracting at
the wrapper token (?, ., :) rather than the last token of the phrase."""

import torch
import numpy as np
from shared import get_model, LAYER

COFFEE_PROBES = ["hot", "brown", "liquid", "dark", "warm", "bitter", "steam", "beans", "roasted", "brew"]
CONTEXT = "can"

# Each template: (format_string, extract_token_str)
# {phrase} will be replaced with "the can with coffee" / "the can without coffee"
TEMPLATES = [
    # Original baseline (extract at last token)
    ("{phrase}", None),
    # Question mark extraction
    ("What applies to: {phrase}?", "?"),
    ("What properties does {phrase} have?", "?"),
    ("What attributes apply to {phrase}?", "?"),
    ("Describe {phrase}?", "?"),
    ("What is {phrase}?", "?"),
    ("What comes to mind: {phrase}?", "?"),
    # Period extraction
    ("Analyse: {phrase}.", "."),
    ("Describe: {phrase}.", "."),
    ("Consider: {phrase}.", "."),
    ("Think about: {phrase}.", "."),
    ("Properties of: {phrase}.", "."),
    ("Attributes of: {phrase}.", "."),
    # Colon extraction
    ("The properties of {phrase}:", ":"),
    ("Words associated with {phrase}:", ":"),
    ("Attributes: {phrase}:", ":"),
    # Newline / continuation
    ("Describe {phrase}.\nAttributes:", ":"),
    ("{phrase}.\nProperties:", ":"),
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
    """Get residual stream at a specific token position.
    If extract_token_str is None, use last token.
    Otherwise, find the last occurrence of that token."""
    tokens = model.to_tokens(text, prepend_bos=True)
    _, cache = model.run_with_cache(tokens)
    hook_name = f"blocks.{layer}.hook_resid_post"
    resid = cache[hook_name][0]  # (seq_len, d_model)

    if extract_token_str is None:
        return resid[-1, :]

    # Find the token id for the extract token
    extract_tid = model.to_tokens(extract_token_str, prepend_bos=False)[0, 0].item()
    # Find last occurrence
    token_list = tokens[0].tolist()
    positions = [i for i, t in enumerate(token_list) if t == extract_tid]
    if not positions:
        # Fallback: try without space
        print(f"  WARNING: '{extract_token_str}' not found in tokens for: {text}")
        return resid[-1, :]
    pos = positions[-1]
    return resid[pos, :]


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

    header = f"{'probe→':>8s}  " + "  ".join(f"{w:>6s}" for w in probe_words) + "   mean"

    for tmpl, extract_tok in TEMPLATES:
        with_phrase = f"the {CONTEXT} with coffee"
        without_phrase = f"the {CONTEXT} without coffee"
        with_sent = tmpl.format(phrase=with_phrase)
        without_sent = tmpl.format(phrase=without_phrase)

        extract_label = f"@'{extract_tok}'" if extract_tok else "@last"
        print(f"\n=== Template: \"{tmpl}\"  extract {extract_label} ===")
        print(f"  WITH:    {with_sent}")
        print(f"  W/OUT:   {without_sent}")
        print(f"  {header}")

        results = {}
        for label, sent in [("WITH", with_sent), ("W/OUT", without_sent)]:
            r = get_residual_at_token(model, sent, extract_tok)
            logits = project_to_vocab(model, r)
            vals = [logits[tid].item() for tid in probe_ids]
            mean = np.mean(vals)
            vals_str = "  ".join(f"{v:6.1f}" for v in vals)
            print(f"  {label:>8s}  {vals_str}   {mean:5.1f}")
            results[label] = r

        # Delta
        delta = results["WITH"] - results["W/OUT"]
        logits_d = project_to_vocab(model, delta)
        vals_d = [logits_d[tid].item() for tid in probe_ids]
        mean_d = np.mean(vals_d)
        vals_str = "  ".join(f"{v:6.1f}" for v in vals_d)
        print(f"  {'Δ':>8s}  {vals_str}   {mean_d:5.1f}")


if __name__ == "__main__":
    run()
