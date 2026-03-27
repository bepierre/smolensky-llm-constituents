"""Experiment 1: Cosine Similarity Matrix (Claims 2 & 3).

Computes pairwise cosine similarity between coffee difference vectors
across contexts, plus cross-concept (coffee vs water) comparison.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from shared import (
    get_model, extract_difference_vectors, cosine_sim,
    CONTEXTS, LAYER,
)


def run():
    model = get_model()

    # Extract difference vectors
    print("Extracting coffee difference vectors...")
    delta_coffee = extract_difference_vectors(model, "coffee", LAYER)
    print("Extracting water difference vectors...")
    delta_water = extract_difference_vectors(model, "water", LAYER)

    # --- Within-concept similarity (coffee x coffee) ---
    n = len(CONTEXTS)
    coffee_sim = np.zeros((n, n))
    for i, c1 in enumerate(CONTEXTS):
        for j, c2 in enumerate(CONTEXTS):
            coffee_sim[i, j] = cosine_sim(delta_coffee[c1], delta_coffee[c2])

    print("\nCoffee pairwise cosine similarity:")
    print(coffee_sim.round(3))

    # --- Within-concept similarity (water x water) ---
    water_sim = np.zeros((n, n))
    for i, c1 in enumerate(CONTEXTS):
        for j, c2 in enumerate(CONTEXTS):
            water_sim[i, j] = cosine_sim(delta_water[c1], delta_water[c2])

    print("\nWater pairwise cosine similarity:")
    print(water_sim.round(3))

    # --- Cross-concept similarity (coffee vs water, same context) ---
    cross_sim = {}
    for ctx in CONTEXTS:
        cross_sim[ctx] = cosine_sim(delta_coffee[ctx], delta_water[ctx])
    print("\nCross-concept (coffee vs water) per context:")
    for ctx, sim in cross_sim.items():
        print(f"  {ctx}: {sim:.3f}")

    # --- Plot 1: Coffee similarity heatmap ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.heatmap(
        coffee_sim, annot=True, fmt=".3f", cmap="RdYlBu_r",
        xticklabels=CONTEXTS, yticklabels=CONTEXTS,
        vmin=-0.2, vmax=1.0, ax=axes[0],
    )
    axes[0].set_title(f"Δ_coffee pairwise cosine similarity (layer {LAYER})")

    sns.heatmap(
        water_sim, annot=True, fmt=".3f", cmap="RdYlBu_r",
        xticklabels=CONTEXTS, yticklabels=CONTEXTS,
        vmin=-0.2, vmax=1.0, ax=axes[1],
    )
    axes[1].set_title(f"Δ_water pairwise cosine similarity (layer {LAYER})")

    plt.tight_layout()
    plt.savefig("plots/exp1_cosine_heatmaps.png", dpi=150, bbox_inches="tight")
    print("\nSaved plots/exp1_cosine_heatmaps.png")
    plt.close()

    # --- Plot 2: Cross-concept bar chart ---
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(CONTEXTS))

    # Get within-coffee off-diagonal mean per context for comparison
    within_coffee_means = []
    for i, ctx in enumerate(CONTEXTS):
        others = [coffee_sim[i, j] for j in range(n) if j != i]
        within_coffee_means.append(np.mean(others))

    width = 0.35
    ax.bar(x - width/2, within_coffee_means, width, label="Within-coffee (mean)", color="brown")
    ax.bar(x + width/2, [cross_sim[c] for c in CONTEXTS], width, label="Coffee vs Water", color="steelblue")

    ax.set_xlabel("Context")
    ax.set_ylabel("Cosine Similarity")
    ax.set_title(f"Within-concept vs Cross-concept Similarity (layer {LAYER})")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.legend()
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("plots/exp1_cross_concept.png", dpi=150, bbox_inches="tight")
    print("Saved plots/exp1_cross_concept.png")
    plt.close()

    # --- Save results ---
    results = {
        "layer": LAYER,
        "coffee_similarity_matrix": coffee_sim.tolist(),
        "water_similarity_matrix": water_sim.tolist(),
        "cross_concept_similarity": cross_sim,
        "contexts": CONTEXTS,
    }
    with open("results/exp1_cosine.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results/exp1_cosine.json")


if __name__ == "__main__":
    run()
