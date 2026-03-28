"""Check SAE feature 569 (coffee) activation for each prompt template
and extraction position."""

import torch
import numpy as np
from shared import get_model, LAYER, CONTEXTS
from sae_lens import SAE

TEMPLATES = [
    # (format_string, extract_position, label)
    ("the {ctx} {cond} coffee", "last", "original_last"),
    ("What applies to: the {ctx} {cond} coffee?", "?", "question_at_qmark"),
    ("What applies to: the {ctx} {cond} coffee?\n", "last", "question_at_newline"),
    ("What applies to: the {ctx} {cond} coffee?<eos>", "last", "question_at_eos"),
    ("What applies to: the {ctx} {cond} coffee.\n", "last", "period_at_newline"),
]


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
        print(f"  WARNING: '{extract_pos}' not found in: {text[:60]}")
        return resid[-1, :]
    return resid[positions[-1], :]


def run():
    model = get_model()

    print("Loading SAE...")
    sae = SAE.from_pretrained(
        release="gemma-scope-2b-pt-res",
        sae_id="layer_25/width_16k/average_l0_116",
        device=str(model.cfg.device),
    )
    print("SAE loaded.\n")

    # Get the coffee feature decoder direction
    coffee_dir = sae.W_dec[569]  # (d_model,)
    coffee_dir_normed = coffee_dir / coffee_dir.norm()

    print(f"{'Template':<25s} {'ctx':<5s} {'cond':<8s}  feat569_act  cosine_w_569  resid_norm")
    print("-" * 95)

    for tmpl, extract_pos, label in TEMPLATES:
        for ctx in CONTEXTS:
            for cond in ("with", "without"):
                sent = tmpl.format(ctx=ctx, cond=cond)
                r = get_residual_at(model, sent, extract_pos)

                # Encode through SAE to get feature 569 activation
                sae_acts = sae.encode(r.unsqueeze(0).float())
                feat_569 = sae_acts[0, 569].item()

                # Also cosine similarity with the coffee direction
                cos = torch.nn.functional.cosine_similarity(
                    r.unsqueeze(0).float(), coffee_dir_normed.unsqueeze(0).float()
                ).item()

                norm = r.float().norm().item()

                print(f"{label:<25s} {ctx:<5s} {cond:<8s}  {feat_569:11.1f}  {cos:12.4f}  {norm:10.1f}")
            # Print delta
            sent_with = tmpl.format(ctx=ctx, cond="with")
            sent_without = tmpl.format(ctx=ctx, cond="without")
            r_with = get_residual_at(model, sent_with, extract_pos)
            r_without = get_residual_at(model, sent_without, extract_pos)
            delta = r_with - r_without

            sae_acts_d = sae.encode(delta.unsqueeze(0).float())
            feat_569_d = sae_acts_d[0, 569].item()
            cos_d = torch.nn.functional.cosine_similarity(
                delta.unsqueeze(0).float(), coffee_dir_normed.unsqueeze(0).float()
            ).item()
            norm_d = delta.float().norm().item()
            print(f"{label:<25s} {ctx:<5s} {'DELTA':<8s}  {feat_569_d:11.1f}  {cos_d:12.4f}  {norm_d:10.1f}")
            print()
        print()


if __name__ == "__main__":
    run()
