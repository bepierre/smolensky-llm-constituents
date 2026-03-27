"""Shared utilities for Smolensky constituent experiments."""

import torch
import numpy as np
from transformer_lens import HookedTransformer

# --- Configuration ---
MODEL_NAME = "google/gemma-2-2b"
LAYER = 25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

CONTEXTS = ["cup", "can", "tree", "man"]
CONCEPTS = ["coffee", "water"]

def make_sentences(concept: str) -> dict[str, tuple[str, str]]:
    """Return {context: (with_sentence, without_sentence)} for a concept."""
    return {
        ctx: (f"the {ctx} with {concept}", f"the {ctx} without {concept}")
        for ctx in CONTEXTS
    }

# --- Model loading ---
_model = None

def get_model() -> HookedTransformer:
    global _model
    if _model is None:
        print(f"Loading {MODEL_NAME} on {DEVICE} ({DTYPE})...")
        _model = HookedTransformer.from_pretrained(
            MODEL_NAME,
            device=DEVICE,
            dtype=DTYPE,
        )
        _model.eval()
        print("Model loaded.")
    return _model

# --- Core extraction ---

def get_residual(model: HookedTransformer, text: str, layer: int = LAYER) -> torch.Tensor:
    """Get residual stream at final token position for a given layer."""
    _, cache = model.run_with_cache(text, prepend_bos=True)
    hook_name = f"blocks.{layer}.hook_resid_post"
    # Shape: (batch=1, seq_len, d_model) -> take last token
    resid = cache[hook_name][0, -1, :]  # (d_model,)
    return resid

def extract_difference_vectors(
    model: HookedTransformer,
    concept: str,
    layer: int = LAYER,
) -> dict[str, torch.Tensor]:
    """Extract Δ_concept(context) = resid(with) - resid(without) for all contexts."""
    sentences = make_sentences(concept)
    deltas = {}
    for ctx, (with_sent, without_sent) in sentences.items():
        r_with = get_residual(model, with_sent, layer)
        r_without = get_residual(model, without_sent, layer)
        deltas[ctx] = r_with - r_without
    return deltas

def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two vectors."""
    return torch.nn.functional.cosine_similarity(
        a.unsqueeze(0).float(), b.unsqueeze(0).float()
    ).item()
