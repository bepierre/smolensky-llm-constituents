# Smolensky's Subsymbolic Constituents in LLMs

Testing predictions from Smolensky's *The Proper Treatment of Connectionism* (1988) using mechanistic interpretability on Gemma 2 2B.

**Core idea**: Smolensky argued that connectionist representations of a concept (e.g., "coffee") are context-dependent — the representation of coffee-in-a-cup differs from coffee-in-a-can — yet these representations share a family resemblance that enables reuse across contexts. We test this using residual stream subtraction and logit lens.

See [EXPERIMENT.md](EXPERIMENT.md) for the full experiment design and methodology. Note: Experiment 3 (SAE feature alignment) was attempted but did not produce clean results — the difference vectors are not standard residual stream activations, so encoding them through the SAE yielded mostly uninterpretable features. The SAE's learned coffee feature (569) fires for both "with coffee" and "without coffee" sentences since both contain the token, so the subtraction largely cancels it out. We report results for Experiments 1 and 2 only.

## Experiment 1: Cosine Similarity (Claims 2 & 3)

We extract difference vectors `Δ_coffee(X) = resid("the X with coffee") − resid("the X without coffee")` at layer 25 for four contexts (cup, can, tree, man), and do the same for water.

#### Pairwise cosine similarity

![Cosine similarity heatmaps](plots/exp1_cosine_heatmaps.png)

Coffee vectors are clearly context-dependent — pairwise similarities range from 0.137 to 0.762, well below the ~1.0 that would indicate a fixed symbol. This supports Smolensky's context-sensitivity claim (Claim 2).

Cup and can form a tight cluster (0.762), while tree and man are more distant from each other and from the container contexts.

#### Sanity check: is the method extracting coffee specifically?

We also compute the cosine similarity between Δ_coffee(X) and Δ_water(X) for each context (not shown in the figure above):

| Context | coffee vs water |
|---------|----------------|
| cup     | 0.529          |
| can     | 0.547          |
| tree    | 0.192          |
| man     | 0.315          |

The cup-can coffee similarity (0.762) is much higher than the cross-concept similarity between coffee and water in those same contexts (0.529 for cup, 0.547 for can). The subtraction method is capturing something concept-specific, not just "some substance is present."

## Experiment 2: Logit Lens (Claims 1 & 4)

We project each Δ_coffee(X) through the model's unembedding matrix to get a logit score per vocabulary token. The unembedding matrix has one row per token in the vocabulary — each row is a direction in residual stream space. The dot product of our difference vector with the row for "brown" tells us how much the vector points in the "brown" direction.

A caveat: the direction the model uses to predict the output token "brown" is not necessarily identical to the direction that means "brownness is present" internally. In practice there is substantial overlap — the logit lens is a standard interpretability tool — but it is an approximation.

We select a set of probe words — drawn from Smolensky's discussion (hot, brown, liquid, porcelain, handle...) plus a few obvious additions per context — without pre-assigning them to categories. We also include five unrelated control words (highway, election, guitar, planet, software) as a baseline. The data shows which are shared vs context-specific.

#### Probe heatmap

![Logit lens probe heatmap](plots/exp2b_logit_lens_datadriven.png)

The patterns that emerge from the data:

- **"brown"** is the most evenly shared feature, scoring high (10–15) across all four contexts. "liquid" and "warm" are also broadly positive. These are Smolensky's core coffee features.
- **"hot", "steam"** are shared but cup-dominant — the sensory core is there but strongest when coffee is in a drinking vessel.
- **"berries", "ripe", "branches", "leaves", "cherry"** light up for tree (and to some extent cup/can), but are near zero for man. These capture the coffee-plant meaning of coffee-in-tree-context.
- **"pouring", "holding", "carrying"** are man-specific — the human-interaction features.
- **"porcelain", "saucer"** score high for both cup and man — the model associates a man with coffee with the objects around the interaction.
- **"bitter", "morning"** are inactive or negative everywhere — the model does not encode these properties in the difference vector at this layer.
- **Control words** (highway, election, guitar, planet, software) all score negative across every context, confirming that the positive scores above reflect genuine coffee-related signal rather than noise.

The structure Smolensky predicts — shared core plus context-specific features — is visible in the data.
