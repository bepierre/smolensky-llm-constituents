# Smolensky's Subsymbolic Constituents in LLMs

Testing predictions from Smolensky's *The Proper Treatment of Connectionism* (1988) using mechanistic interpretability on Gemma 2 2B.

**Core idea**: Smolensky argued that connectionist representations of a concept (e.g., "coffee") are context-dependent — the representation of coffee-in-a-cup differs from coffee-in-a-can — yet these representations share a family resemblance that enables reuse across contexts. We test this using residual stream subtraction, logit lens, and sparse autoencoder features.

## Experiments

1. **Cosine Similarity** (`experiment1_cosine.py`) — Pairwise similarity between coffee vectors extracted from different contexts, plus cross-concept comparison with water.
2. **Logit Lens Heatmap** (`experiment2_logit_lens.py`) — Project difference vectors into vocabulary space to identify shared core vs. context-specific features.
3. **SAE Feature Alignment** (`experiment3_sae.py`) — Alignment with Gemma Scope SAE coffee feature (569) and context-specific feature analysis.

## Setup

```bash
pip install -r requirements.txt
```

Requires a HuggingFace token with access to `google/gemma-2-2b`.

## Running

```bash
# Run all experiments
python run_all.py

# Or individually
python experiment1_cosine.py
python experiment2_logit_lens.py
python experiment3_sae.py
```

Plots are saved to `plots/`. Results are saved to `results/`.

## Full Experiment Design

See [EXPERIMENT.md](EXPERIMENT.md) for the complete motivation, claims, and methodology.
