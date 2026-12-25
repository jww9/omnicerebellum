"""Reference for adaptive spatial pooling."""
import numpy as np

def resample_tokens_matryoshka_np(tokens: np.ndarray, target_tokens: int) -> np.ndarray:
    """
    Shape-safe spatial adaptive pooling mapping ANY `[N_in >= 1, D]` -> exact `[target_tokens, D]`.
    Eliminates variable-resolution ViT patch count mismatches (`49`, `64`, `196`, `256` -> `64` or `4`).
    """
    if tokens.ndim != 2 or tokens.shape[0] < 1 or target_tokens < 1:
        raise ValueError(f"Invalid tokens shape={tokens.shape} or target_tokens={target_tokens}")
    n_in, dim = tokens.shape
    if n_in == target_tokens:
        return tokens.copy()
    edges = np.linspace(0, n_in, target_tokens + 1)
    pooled = np.zeros((target_tokens, dim), dtype=np.float32)
    for i in range(target_tokens):
        lo = int(np.floor(edges[i]))
        hi = max(lo + 1, int(np.ceil(edges[i + 1])))
        hi = min(hi, n_in)
        lo = min(lo, hi - 1)
        pooled[i] = np.mean(tokens[lo:hi], axis=0)
    return pooled.astype(tokens.dtype)
