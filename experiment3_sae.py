"""Experiment 3: SAE Feature Alignment.

Tests alignment of difference vectors with Gemma Scope SAE features.
We identify the coffee feature empirically (10241 in this SAE variant)
and compare the SAE feature activations between "with coffee" and
"without coffee" sentences across contexts.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import json
from sae_lens import SAE
from shared import (
    get_model, get_residual, extract_difference_vectors, cosine_sim,
    CONTEXTS, LAYER, DEVICE, make_sentences,
)

# SAE configuration
SAE_RELEASE = "gemma-scope-2b-pt-res"
SAE_ID = "layer_25/width_16k/average_l0_116"
COFFEE_FEATURE_IDX = 569  # Coffee feature: top tokens are coffee, Coffee, espresso, barista


def run():
    model = get_model()

    # Load SAE
    print(f"Loading SAE: {SAE_RELEASE} / {SAE_ID}")
    sae = SAE.from_pretrained(
        release=SAE_RELEASE,
        sae_id=SAE_ID,
        device=DEVICE,
    )
    print(f"SAE loaded. Dictionary size: {sae.cfg.d_sae}, Input dim: {sae.cfg.d_in}")

    # --- Step 1: Encode actual sentences through SAE ---
    # For each context, encode both "with coffee" and "without coffee"
    # and compare which features differ
    print("\n=== Step 1: SAE feature activations per sentence ===")

    coffee_sentences = make_sentences("coffee")
    water_sentences = make_sentences("water")

    # Collect activations
    acts_with_coffee = {}
    acts_without_coffee = {}
    acts_with_water = {}
    acts_without_water = {}

    for ctx in CONTEXTS:
        with_sent, without_sent = coffee_sentences[ctx]
        r_with = get_residual(model, with_sent, LAYER)
        r_without = get_residual(model, without_sent, LAYER)
        acts_with_coffee[ctx] = sae.encode(r_with.float().unsqueeze(0))[0]
        acts_without_coffee[ctx] = sae.encode(r_without.float().unsqueeze(0))[0]

        with_sent_w, without_sent_w = water_sentences[ctx]
        r_with_w = get_residual(model, with_sent_w, LAYER)
        r_without_w = get_residual(model, without_sent_w, LAYER)
        acts_with_water[ctx] = sae.encode(r_with_w.float().unsqueeze(0))[0]
        acts_without_water[ctx] = sae.encode(r_without_w.float().unsqueeze(0))[0]

    # --- Coffee feature (10241) activation across conditions ---
    print(f"\nFeature {COFFEE_FEATURE_IDX} (coffee) activation:")
    print(f"  {'Context':<10} {'with coffee':>12} {'without coffee':>15} {'diff':>8}  {'with water':>12} {'without water':>15} {'diff':>8}")
    coffee_feat_data = {}
    for ctx in CONTEXTS:
        wc = acts_with_coffee[ctx][COFFEE_FEATURE_IDX].item()
        woc = acts_without_coffee[ctx][COFFEE_FEATURE_IDX].item()
        ww = acts_with_water[ctx][COFFEE_FEATURE_IDX].item()
        wow = acts_without_water[ctx][COFFEE_FEATURE_IDX].item()
        coffee_feat_data[ctx] = {"with_coffee": wc, "without_coffee": woc,
                                  "with_water": ww, "without_water": wow}
        print(f"  {ctx:<10} {wc:12.2f} {woc:15.2f} {wc-woc:8.2f}  {ww:12.2f} {wow:15.2f} {ww-wow:8.2f}")

    # --- Step 2: Feature differences (with - without) per context ---
    # For each context, compute which SAE features change most between
    # "with coffee" and "without coffee"
    print("\n=== Step 2: Features that change most (with - without coffee) ===")

    top_k = 15
    context_diff_features = {}

    for ctx in CONTEXTS:
        diff = acts_with_coffee[ctx] - acts_without_coffee[ctx]
        # Top positive (features gained by adding coffee)
        top_vals, top_ids = torch.topk(diff, top_k)
        gained = []
        for idx, val in zip(top_ids, top_vals):
            if val.item() > 0.5:  # meaningful activation
                # Decode feature to see what it represents
                dec_vec = sae.W_dec[idx.item()].float()
                normed = model.ln_final(dec_vec.unsqueeze(0))
                logits = model.unembed(normed)[0]
                top_toks = torch.topk(logits, 5)
                tokens = [model.to_string([t.item()]).strip() for t in top_toks.indices]
                gained.append((idx.item(), val.item(), tokens))

        context_diff_features[ctx] = gained

        print(f"\n  {ctx} — features GAINED by adding coffee:")
        for feat_idx, val, tokens in gained:
            marker = " *** COFFEE FEATURE" if feat_idx == COFFEE_FEATURE_IDX else ""
            print(f"    Feature {feat_idx:5d}: {val:+8.2f}  [{', '.join(tokens)}]{marker}")

    # --- Step 3: Shared vs context-specific differential features ---
    print("\n=== Step 3: Shared vs context-specific differential features ===")

    all_diff_sets = {
        ctx: set(idx for idx, _, _ in feats)
        for ctx, feats in context_diff_features.items()
    }

    shared_all = set.intersection(*all_diff_sets.values())
    print(f"\nFeatures gained in ALL 4 contexts: {sorted(shared_all)}")
    for feat in sorted(shared_all):
        # Get activation diff per context
        diffs = []
        for ctx in CONTEXTS:
            for idx, val, tokens in context_diff_features[ctx]:
                if idx == feat:
                    diffs.append((ctx, val, tokens))
        if diffs:
            tokens_str = ", ".join(diffs[0][2])
            vals_str = "  ".join(f"{ctx}={val:+.1f}" for ctx, val, _ in diffs)
            print(f"  Feature {feat:5d} [{tokens_str}]: {vals_str}")

    for ctx in CONTEXTS:
        unique = all_diff_sets[ctx] - set.union(
            *(all_diff_sets[c] for c in CONTEXTS if c != ctx)
        )
        if unique:
            print(f"\nFeatures gained ONLY in {ctx}:")
            for feat in sorted(unique):
                for idx, val, tokens in context_diff_features[ctx]:
                    if idx == feat:
                        print(f"  Feature {feat:5d}: {val:+.1f}  [{', '.join(tokens)}]")

    # --- Plot 1: Coffee feature activation bar chart ---
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(CONTEXTS))
    width = 0.2

    bars_wc = [coffee_feat_data[c]["with_coffee"] for c in CONTEXTS]
    bars_woc = [coffee_feat_data[c]["without_coffee"] for c in CONTEXTS]
    bars_ww = [coffee_feat_data[c]["with_water"] for c in CONTEXTS]
    bars_wow = [coffee_feat_data[c]["without_water"] for c in CONTEXTS]

    ax.bar(x - 1.5*width, bars_wc, width, label="with coffee", color="brown")
    ax.bar(x - 0.5*width, bars_woc, width, label="without coffee", color="tan")
    ax.bar(x + 0.5*width, bars_ww, width, label="with water", color="steelblue")
    ax.bar(x + 1.5*width, bars_wow, width, label="without water", color="lightblue")

    ax.set_xlabel("Context")
    ax.set_ylabel(f"SAE Feature {COFFEE_FEATURE_IDX} Activation")
    ax.set_title(f"Coffee SAE feature activation across conditions (layer {LAYER})")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.legend()

    plt.tight_layout()
    plt.savefig("plots/exp3_sae_coffee_feature.png", dpi=150, bbox_inches="tight")
    print("\nSaved plots/exp3_sae_coffee_feature.png")
    plt.close()

    # --- Plot 2: Differential features heatmap ---
    # Collect all features that appear in any context's top diff
    all_diff_feats = set()
    for feats in context_diff_features.values():
        for idx, _, _ in feats:
            all_diff_feats.add(idx)

    feat_list = sorted(all_diff_feats)
    diff_matrix = np.zeros((len(feat_list), len(CONTEXTS)))
    feat_labels = []

    for i, feat in enumerate(feat_list):
        for j, ctx in enumerate(CONTEXTS):
            diff_matrix[i, j] = (acts_with_coffee[ctx][feat] - acts_without_coffee[ctx][feat]).item()
        # Get label
        dec_vec = sae.W_dec[feat].float()
        normed = model.ln_final(dec_vec.unsqueeze(0))
        logits = model.unembed(normed)[0]
        top_tok = model.to_string([torch.argmax(logits).item()]).strip()
        feat_labels.append(f"{feat} ({top_tok})")

    fig, ax = plt.subplots(figsize=(10, max(8, len(feat_list) * 0.35)))
    sns_data = diff_matrix
    import seaborn as sns
    sns.heatmap(
        sns_data, annot=True, fmt=".0f", cmap="RdBu_r",
        xticklabels=CONTEXTS, yticklabels=feat_labels,
        center=0, ax=ax,
        cbar_kws={"label": "Activation diff (with - without coffee)"},
    )
    ax.set_title(f"SAE feature activation changes: with vs without coffee (layer {LAYER})")
    plt.tight_layout()
    plt.savefig("plots/exp3_sae_diff_features.png", dpi=150, bbox_inches="tight")
    print("Saved plots/exp3_sae_diff_features.png")
    plt.close()

    # --- Save results ---
    results = {
        "layer": LAYER,
        "sae_release": SAE_RELEASE,
        "sae_id": SAE_ID,
        "coffee_feature_idx": COFFEE_FEATURE_IDX,
        "coffee_feature_data": coffee_feat_data,
        "diff_features_per_context": {
            ctx: [(idx, round(val, 2), tokens) for idx, val, tokens in feats]
            for ctx, feats in context_diff_features.items()
        },
        "shared_diff_features": sorted(shared_all),
        "unique_diff_features": {
            ctx: sorted(
                all_diff_sets[ctx] - set.union(
                    *(all_diff_sets[c] for c in CONTEXTS if c != ctx)
                )
            )
            for ctx in CONTEXTS
        },
    }
    with open("results/exp3_sae.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results/exp3_sae.json")


if __name__ == "__main__":
    run()
