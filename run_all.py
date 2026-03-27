"""Run all three Smolensky constituent experiments."""

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("Experiment 1: Cosine Similarity")
print("=" * 60)
import experiment1_cosine
experiment1_cosine.run()

print("\n" + "=" * 60)
print("Experiment 2: Logit Lens Heatmap")
print("=" * 60)
import experiment2_logit_lens
experiment2_logit_lens.run()

print("\n" + "=" * 60)
print("Experiment 3: SAE Feature Alignment")
print("=" * 60)
import experiment3_sae
experiment3_sae.run()

print("\n" + "=" * 60)
print("All experiments complete. Check plots/ and results/.")
print("=" * 60)
