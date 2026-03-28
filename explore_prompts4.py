"""Try extracting at tokens AFTER the question mark — EOS, newline,
Gemma turn markers, etc."""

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

# Templates: (format_string, extract_position)
# extract_position: "last" = last token, or a token string to find
TEMPLATES = [
    # Baseline: extract at ?
    ("What applies to: the {ctx} {cond} coffee?", "?", "at_questionmark"),
    # Add newline after ? — extract at \n
    ("What applies to: the {ctx} {cond} coffee?\n", "last", "at_newline"),
    # Add "Answer:" after — extract at :
    ("What applies to: the {ctx} {cond} coffee?\nAnswer:", "last", "at_answer_colon"),
    # Gemma chat template style
    ("<start_of_turn>user\nWhat applies to: the {ctx} {cond} coffee?<end_of_turn>\n<start_of_turn>model\n", "last", "at_model_turn"),
    # Just EOS after ?
    ("What applies to: the {ctx} {cond} coffee?<eos>", "last", "at_eos"),
    # Period then newline
    ("What applies to: the {ctx} {cond} coffee.\n", "last", "at_period_newline"),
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
        print(f"  WARNING: '{extract_pos}' not found in: {text[:60]}...")
        return resid[-1, :]
    return resid[positions[-1], :]


def project_to_vocab(model, vec):
    normed = model.ln_final(vec.unsqueeze(0).float())
    logits = model.unembed(normed)
    return logits[0]


def run():
    model = get_model()

    # Check what special tokens are available
    print("EOS token id:", model.tokenizer.eos_token_id)
    print("EOS token:", repr(model.tokenizer.eos_token))
    print()

    # Show tokenization for each template with "can" context
    print("=== Tokenization check (can, with) ===")
    for tmpl, extract_pos, label in TEMPLATES:
        sent = tmpl.format(ctx="can", cond="with")
        tokens = model.to_tokens(sent, prepend_bos=True)
        token_strs = [model.to_string([t.item()]) for t in tokens[0]]
        print(f"\n{label}: {sent[:70]}...")
        print(f"  tokens ({len(tokens[0])}): {token_strs}")
        print(f"  extract: {'last token' if extract_pos == 'last' else repr(extract_pos)}")

    words = []
    token_ids = []
    for w in WORDS:
        tid = get_token_id(model, w)
        if tid is not None:
            words.append(w)
            token_ids.append(tid)
        else:
            print(f"  Skipping '{w}' (multi-token)")
    print(f"\n{len(words)} words resolved")

    # Quick comparison: just show means for can context
    print(f"\n=== Quick comparison (can context, coffee probes mean) ===")
    coffee_probes = ["hot", "brown", "liquid", "warm", "steam", "beans", "roasted", "brew"]
    coffee_ids = [tid for w, tid in zip(words, token_ids) if w in coffee_probes]

    for tmpl, extract_pos, label in TEMPLATES:
        for cond in ("with", "without"):
            sent = tmpl.format(ctx="can", cond=cond)
            r = get_residual_at(model, sent, extract_pos)
            logits = project_to_vocab(model, r)
            vals = [logits[tid].item() for tid in coffee_ids]
            mean = np.mean(vals)
            print(f"  {label:25s} {cond:8s}  coffee_mean={mean:6.1f}")
        print()

    # Now generate full 2b-style plots for the best candidates
    # We'll do all of them
    for tmpl, extract_pos, label in TEMPLATES:
        for cond in ("with", "without"):
            matrix = np.zeros((len(words), len(CONTEXTS)))
            for j, ctx in enumerate(CONTEXTS):
                sent = tmpl.format(ctx=ctx, cond=cond)
                r = get_residual_at(model, sent, extract_pos)
                logits = project_to_vocab(model, r)
                for i, tid in enumerate(token_ids):
                    matrix[i, j] = logits[tid].item()

            fig, ax = plt.subplots(figsize=(8, max(8, len(words) * 0.35)))
            sns.heatmap(
                matrix, annot=True, fmt=".1f", cmap="RdBu_r",
                xticklabels=CONTEXTS, yticklabels=words,
                center=0, ax=ax,
                cbar_kws={"label": "Logit score"},
            )
            ax.set_title(f"{label}: \"the X {cond} coffee\" (layer {LAYER})")
            plt.tight_layout()
            fname = f"plots/explore_{label}_{cond}.png"
            plt.savefig(fname, dpi=150, bbox_inches="tight")
            print(f"Saved {fname}")
            plt.close()


if __name__ == "__main__":
    run()
