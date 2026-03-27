"""Experiment 3: SAE Feature Alignment.

Tests alignment of difference vectors with Gemma Scope SAE features,
particularly the known coffee feature (569) at layer 25.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import json
from sae_lens import SAE
from shared import (
    get_model, extract_difference_vectors, cosine_sim,
    CONTEXTS, LAYER, DEVICE,
)

# SAE configuration
SAE_RELEASE = "gemma-scope-2b-pt-res"
SAE_ID = "layer_25/width_16k/average_l0_71"  # Will verify at runtime
COFFEE_FEATURE_IDX = 569


def find_sae_id():
    """Find the correct SAE ID for layer 25 / width 16k."""
    from sae_lens import pretrained_saes
    saes_map = pretrained_saes.get_pretrained_saes_directory()

    # Look for our release
    if SAE_RELEASE in saes_map:
        release_info = saes_map[SAE_RELEASE]
        print(f"Available SAE IDs for {SAE_RELEASE}:")
        matching = []
        for sae_id in release_info.saes_map.keys():
            if "25" in sae_id and "16k" in sae_id:
                matching.append(sae_id)
                print(f"  {sae_id}")
        if matching:
            return matching[0]

    # Fallback: try the default
    print(f"Using default SAE_ID: {SAE_ID}")
    return SAE_ID


def run():
    model = get_model()

    # Extract difference vectors
    print("Extracting coffee difference vectors...")
    delta_coffee = extract_difference_vectors(model, "coffee", LAYER)
    print("Extracting water difference vectors...")
    delta_water = extract_difference_vectors(model, "water", LAYER)

    # Load SAE
    print("\nFinding SAE ID...")
    sae_id = find_sae_id()
    print(f"Loading SAE: {SAE_RELEASE} / {sae_id}")
    sae = SAE.from_pretrained(
        release=SAE_RELEASE,
        sae_id=sae_id,
        device=DEVICE,
    )
    print(f"SAE loaded. Dictionary size: {sae.cfg.d_sae}, Input dim: {sae.cfg.d_in}")

    # --- Step 1: Alignment with coffee direction ---
    print("\n=== Step 1: Alignment with SAE coffee feature (569) ===")

    # Get decoder vector for feature 569
    coffee_direction = sae.W_dec[COFFEE_FEATURE_IDX]  # (d_model,)
    coffee_direction_norm = coffee_direction / coffee_direction.norm()

    # Compute cosine similarity with each difference vector
    coffee_alignments = {}
    water_alignments = {}
    for ctx in CONTEXTS:
        coffee_alignments[ctx] = cosine_sim(delta_coffee[ctx], coffee_direction_norm)
        water_alignments[ctx] = cosine_sim(delta_water[ctx], coffee_direction_norm)

    print("\nCosine similarity with SAE coffee direction:")
    print(f"  {'Context':<10} {'Coffee':>10} {'Water':>10}")
    for ctx in CONTEXTS:
        print(f"  {ctx:<10} {coffee_alignments[ctx]:>10.4f} {water_alignments[ctx]:>10.4f}")

    # Plot: grouped bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(CONTEXTS))
    width = 0.35

    ax.bar(x - width/2, [coffee_alignments[c] for c in CONTEXTS], width,
           label="Δ_coffee", color="brown")
    ax.bar(x + width/2, [water_alignments[c] for c in CONTEXTS], width,
           label="Δ_water", color="steelblue")

    ax.set_xlabel("Context")
    ax.set_ylabel("Cosine Similarity with SAE Feature 569")
    ax.set_title(f"Alignment with SAE Coffee Direction (layer {LAYER})")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.legend()
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("plots/exp3_sae_coffee_alignment.png", dpi=150, bbox_inches="tight")
    print("\nSaved plots/exp3_sae_coffee_alignment.png")
    plt.close()

    # --- Step 2: Context-specific SAE features ---
    print("\n=== Step 2: Top SAE features per context ===")

    top_k = 20
    context_features = {}

    for ctx in CONTEXTS:
        # Encode through SAE
        vec = delta_coffee[ctx].float().unsqueeze(0)  # (1, d_model)
        feature_acts = sae.encode(vec)  # (1, d_sae)
        feature_acts = feature_acts[0]  # (d_sae,)

        # Get top-k features
        top_vals, top_ids = torch.topk(feature_acts, top_k)
        context_features[ctx] = [
            (idx.item(), val.item())
            for idx, val in zip(top_ids, top_vals)
        ]

        print(f"\n  {ctx} - top {top_k} features:")
        for idx, val in context_features[ctx]:
            marker = " *** COFFEE" if idx == COFFEE_FEATURE_IDX else ""
            print(f"    Feature {idx:5d}: {val:.4f}{marker}")

    # Analyze shared vs unique features
    print("\n=== Feature overlap analysis ===")
    all_feature_sets = {
        ctx: set(idx for idx, _ in feats)
        for ctx, feats in context_features.items()
    }

    shared_all = set.intersection(*all_feature_sets.values())
    print(f"\nFeatures in ALL 4 contexts: {sorted(shared_all)}")

    for ctx in CONTEXTS:
        unique = all_feature_sets[ctx] - set.union(
            *(all_feature_sets[c] for c in CONTEXTS if c != ctx)
        )
        print(f"Features ONLY in {ctx}: {sorted(unique)}")

    # Pairwise overlap
    print("\nPairwise feature overlap (Jaccard similarity):")
    for i, c1 in enumerate(CONTEXTS):
        for j, c2 in enumerate(CONTEXTS):
            if j > i:
                intersection = len(all_feature_sets[c1] & all_feature_sets[c2])
                union = len(all_feature_sets[c1] | all_feature_sets[c2])
                jaccard = intersection / union if union > 0 else 0
                print(f"  {c1} & {c2}: {intersection}/{union} = {jaccard:.3f}")

    # Build Neuronpedia lookup URLs
    print("\n=== Neuronpedia links for shared features ===")
    for feat_idx in sorted(shared_all):
        url = f"https://neuronpedia.org/gemma-2-2b/25-gemmascope-res-16k/{feat_idx}"
        print(f"  Feature {feat_idx}: {url}")

    # --- Save results ---
    results = {
        "layer": LAYER,
        "sae_release": SAE_RELEASE,
        "sae_id": sae_id,
        "coffee_feature_idx": COFFEE_FEATURE_IDX,
        "coffee_alignments": coffee_alignments,
        "water_alignments": water_alignments,
        "top_features_per_context": {
            ctx: [(idx, round(val, 4)) for idx, val in feats]
            for ctx, feats in context_features.items()
        },
        "shared_features_all_contexts": sorted(shared_all),
        "unique_features": {
            ctx: sorted(
                all_feature_sets[ctx] - set.union(
                    *(all_feature_sets[c] for c in CONTEXTS if c != ctx)
                )
            )
            for ctx in CONTEXTS
        },
    }
    with open("results/exp3_sae.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results/exp3_sae.json")


if __name__ == "__main__":
    run()
