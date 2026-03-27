# Testing Smolensky's Subsymbolic Constituents in Large Language Models

## Motivation

In *The Proper Treatment of Connectionism* (1988), Smolensky argues that connectionist representations have a fundamentally different compositional structure than classical symbolic systems. Where a symbolic system represents "cup with coffee" by concatenating discrete tokens — `CUP`, `WITH`, `COFFEE` — each of which is context-invariant and exactly recoverable, a connectionist system represents the same concept as a distributed activity pattern whose internal structure cannot be cleanly decomposed into fixed parts.

Smolensky develops this argument through a specific thought experiment, originally prompted by Pylyshyn: take the distributed representation of *cup with coffee* and subtract the representation of *cup without coffee*. What remains, Pylyshyn suggests, should be "the" connectionist representation of coffee. Smolensky accepts the procedure but draws a heterodox conclusion from it. The residual vector does represent coffee — but coffee *in the context of cup*. Perform the same subtraction starting from *can with coffee*, *tree with coffee*, or *man with coffee*, and you get a different vector each time. There is no single, canonical, context-free representation of coffee to be extracted. The constituent is context-dependent.

Crucially, Smolensky does not conclude that the concept of coffee is therefore incoherent or unusable across contexts. He makes a dual claim:

1. **Context-sensitivity**: The coffee vector extracted from different compositions differs — its "subsymbols" (individual unit activations) change across contexts.
2. **Family resemblance**: These varying coffee vectors nonetheless share a "rich structure of commonalities and differences," and those commonalities are "directly responsible for the common processing implications" across contexts.

The tension between these two claims is what makes the theory interesting. Coffee is neither a fixed symbol nor a completely ad hoc pattern — it occupies a middle ground where approximate, context-modulated reuse replaces exact token identity.

Large language models are, in a fairly direct sense, the kind of connectionist system Smolensky was theorizing about — albeit at a scale and with an architecture he could not have anticipated. Their internal representations are distributed activity patterns (residual stream vectors). They compose concepts without explicit symbolic concatenation. This makes them a natural testbed for his claims.

---

## Claims to Test

We extract four testable predictions from Smolensky's argument:

### Claim 1: Subtraction Extracts Interpretable Concept Vectors

Pylyshyn's procedure — `repr("X with coffee") − repr("X without coffee")` — should yield a residual vector that is *interpretable as coffee*. When projected into vocabulary space (via logit lens), the top-scoring tokens should be semantically related to coffee.

**Why it matters**: This is the most basic prediction. If the subtraction procedure yields noise, nothing else follows. If it yields interpretable coffee-related features, the distributed representation is at least decomposable to a first approximation.

### Claim 2: Context-Sensitivity of Constituents

The coffee vector extracted from *cup with coffee* should be measurably different from the one extracted from *can with coffee*, *tree with coffee*, or *man with coffee*. Cosine similarity between these extracted vectors should be significantly below 1.0.

**Why it matters**: If the vectors are nearly identical across contexts (cosine ≈ 1.0), that supports the classical view — the model has learned a fixed coffee-symbol that it slots into different structures unchanged. Smolensky's claim requires genuine structural variation.

### Claim 3: Family Resemblance Across Contexts

Despite being different, the coffee vectors extracted across contexts should be *more similar to each other* than to arbitrary vectors, or to vectors representing other concepts extracted via the same procedure (e.g., "water" extracted from the same set of containers). The similarity should be moderate — reflecting shared core features while admitting context-specific variation.

**Why it matters**: This is the other half of Smolensky's dual claim. Pure context-sensitivity without any invariance would mean "coffee" is not a reusable concept at all. The family resemblance is what does the functional work that fixed symbols do in a classical system.

### Claim 4: Common and Context-Specific Features via Logit Lens

When each context-specific coffee vector is projected into vocabulary space:

- A **shared core** of coffee-related tokens (e.g., *brown*, *hot*, *liquid*, *caffeine*, *bitter*, *brew*) should score high across all contexts.
- **Context-specific tokens** should diverge: *porcelain* or *handle* may score high only in the cup context; *metal* or *aluminum* only in the can context; *bark* or *leaves* only in the tree context.

**Why it matters**: This gives a fine-grained test of what "family resemblance" means in practice — shared features at the conceptual level plus context-modulated features, exactly as Smolensky describes.

---

## Setup

**Model**: Gemma 2 2B (`google/gemma-2-2b`). 26 layers, 2304-dim residual stream. Good TransformerLens support and Gemma Scope SAEs available at every layer via SAELens / Neuronpedia.

**Libraries**: TransformerLens, SAELens, torch.

**Stimuli**: Matched sentence pairs of the form "the X with coffee" / "the X without coffee" for four contexts: cup, can, tree, man.

**Baseline concept** (for Claim 3): Repeat the same procedure with "water" instead of "coffee" — same four contexts, same subtraction. The resulting Δ_water vectors should be dissimilar from the Δ_coffee vectors, confirming the method extracts concept-specific signal rather than generic "something present vs absent."

**Core operation**: For each context X, extract the residual stream at the final token position at layer 25 for both sentences, then compute `Δ_coffee(X) = resid("the X with coffee") − resid("the X without coffee")`. Same for water.

---

## Experiment 1: Cosine Similarity (Claims 2 & 3)

For layer 25, compute a 4×4 pairwise cosine similarity matrix between the four coffee difference vectors. Also compute cross-concept similarity: for each context, cosine sim between Δ_coffee(X) and Δ_water(X).

**Expected result (Smolensky)**: Within-concept (coffee vs. coffee across contexts) similarity moderate (0.3–0.8), cross-concept (coffee vs. water, same context) similarity significantly lower. If within-concept > 0.95, that's the classical symbol story. If < 0.2, coffee isn't a coherent concept in the model.

**Output**: A 4×4 heatmap of pairwise cosine similarities between the four coffee difference vectors, plus a separate comparison showing coffee-vs-water similarity per context.

---

## Experiment 2: Logit Lens Heatmap (Claims 1 & 4)

For each Δ_coffee(X) at layer 25, project through the unembedding matrix to get logit scores over the full vocabulary. Record scores for a predefined probe set.

A note on why this works: a central finding in mechanistic interpretability is that concepts in transformers tend to be represented as linear directions in activation space — the *linear representation hypothesis*. The unembedding matrix defines one direction per vocabulary token, and projecting a vector onto it scores how much that vector points toward each token's direction. When we project Δ_coffee(cup) and find "brown" scores high, we're detecting that the coffee vector has a large component along the model's "brown" direction. This is a reasonable but imperfect operationalization of Smolensky's "features" — the imperfection being that the unembedding gives us *output-space* token directions, which are not necessarily the same directions the model uses internally. The SAE experiment (Experiment 3) addresses this directly; the logit lens is the more approximate but broader-coverage complement.

The probe set, organized by expected pattern:

- **Core coffee features** (should score high across all contexts): brown, hot, liquid, bitter, caffeine, roasted, brew, dark, warm, beans
- **Cup-specific**: porcelain, ceramic, handle, mug, saucer, rim
- **Can-specific**: metal, aluminum, tin, sealed, carbonated, cold
- **Tree-specific**: leaves, bark, branches, shade, plant, cherry
- **Man-specific**: drinking, holding, carrying, morning, awake

Note: some of these may tokenize to multiple tokens. Handle appropriately (take first subtoken, or skip multi-token words).

**Expected result**: Core coffee probes score high uniformly across all four contexts. Context-specific probes light up only in their matching context column.

**Output**: A seaborn/matplotlib heatmap with probe words on the y-axis, contexts (cup, can, tree, man) on the x-axis, and logit values as color intensity. Group rows by category.

The columns of this heatmap can also be compared directly — compute the correlation between column vectors as a feature-level similarity measure. This captures something different from raw cosine sim on the full residual stream: cosine sim measures geometric alignment in the full 2304-dim space, while logit-profile correlation measures whether the same *interpretable features* are active, ignoring all other dimensions.

---

## Experiment 3: SAE Feature Alignment

This experiment uses the Gemma Scope SAEs to test Smolensky's claims more directly than logit lens. Instead of projecting through output-space token directions, we check whether the extracted coffee vectors align with directions the model *actually uses internally*.

**Background**: Neuronpedia hosts pre-trained Gemma Scope SAEs for Gemma 2 2B at every layer. Feature 569 at layer 25 in the 16k-width residual stream SAE (`neuronpedia.org/gemma-2-2b/25-gemmascope-res-16k/569`) has been identified as a coffee feature. The decoder vector for this SAE latent is a direction in residual stream space that the model uses to represent "coffee" — learned from the model's own activations, not from the output vocabulary. Load the SAE via SAELens (release `gemma-scope-2b-pt-res`, check exact sae_id for layer 25 / width 16k).

### Step 1: Alignment with the coffee direction

Get the decoder weight vector for feature 569, normalize it. Compute cosine similarity between each Δ_coffee(X) at layer 25 and this SAE coffee direction. Also compute the same for Δ_water(X) as a baseline.

**Expected result (Smolensky)**: All four coffee vectors have positive cosine similarity with the SAE coffee direction, but the magnitude varies across contexts — context modulates how much of the canonical coffee direction participates in each composition. The water vectors should show near-zero alignment.

**Output**: A grouped bar chart — four contexts, two bars each (coffee, water), showing cosine similarity with SAE feature 569.

### Step 2: Context-specific SAE features

Beyond the coffee feature, encode each Δ_coffee(X) through the full SAE encoder and look at the top-k (say 20) active latents for each context. Compare which features are shared across all four contexts vs. which appear only for specific ones.

Then look up the top features on Neuronpedia (`neuronpedia.org/gemma-2-2b/25-gemmascope-res-16k/{feature_idx}`) to see what they represent.

**Expected result**: Some features (like 569 / coffee) appear in the top-k for all four contexts — these are the shared core. Other features appear only for specific contexts — these are the context-modulated components. This is the most direct translation of Smolensky's claim into mechanistic interpretability terms.

**Output**: A table showing the top-20 SAE features for each context, with feature index, activation strength, and Neuronpedia label if available. Highlight features that are shared across all contexts vs. context-unique.

---

## What the Outcomes Would Mean

| Outcome | Interpretation |
|:--------|:---------------|
| Coffee vectors nearly identical across contexts (cosine > 0.95) | Supports classical view: the model learns a fixed coffee symbol. Smolensky's context-sensitivity claim does not hold in LLMs. |
| Coffee vectors moderately similar (cosine 0.3–0.8) with shared core + context-specific features in logit lens | Supports Smolensky: context-dependent constituents with family resemblance. The subsymbolic account describes LLM internals well. |
| Coffee vectors nearly orthogonal across contexts (cosine < 0.2) | Challenges both views: "coffee" may not function as a coherent reusable concept in the model at all. |
| SAE coffee feature (569) activates for all contexts but with varying strength | Supports Smolensky: a shared core concept exists but is modulated by context. |
| SAE coffee feature activates identically across contexts | Supports classical view at the feature level. |
| Different SAE features activate for different contexts | Strongest evidence for Smolensky: context doesn't just modulate the coffee feature's strength — it recruits entirely different internal features. |

---

## Technical Notes

- Gemma 2 2B requires ~5GB GPU memory. Use float16 if constrained.
- SAE IDs in SAELens may not exactly match Neuronpedia naming. Use `sae_lens.pretrained_saes.get_pretrained_saes_directory()` to find the right strings.
- Some probe words may tokenize to multiple tokens. Check tokenization and handle accordingly.
- Layer-normalize difference vectors before cosine comparison if the model uses LayerNorm, to avoid magnitude artifacts.
- Save all plots as PNGs. Key deliverables: (1) cosine similarity across layers plot, (2) logit lens probe heatmap, (3) SAE coffee direction alignment bar chart, (4) SAE feature activation comparison table.
