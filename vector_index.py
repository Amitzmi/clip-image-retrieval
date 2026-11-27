"""
Loads the nearest-neighbour index used by search.py and evaluate.py.

FAISS is used when it can be imported. On some Windows machines an Application
Control policy blocks FAISS's native library ("DLL load failed ... Application
Control policy has blocked this file"). In that case this module falls back to
an exact NumPy index built from the saved embedding files. For normalised
vectors it ranks results exactly as faiss.IndexFlatIP does, so retrieval and
Recall@K are unchanged; it is only slower on very large collections.
"""

import os
import numpy as np

try:
    import faiss
    HAVE_FAISS = True
except Exception:          # ImportError, or OSError when a DLL is blocked
    faiss = None
    HAVE_FAISS = False


class NumpyFlatIP:
    """Exact inner-product search with the same search() interface as FAISS."""

    def __init__(self, vectors):
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.ntotal = self.vectors.shape[0]

    def search(self, queries, k):
        q = np.ascontiguousarray(queries, dtype="float32")
        sims = q @ self.vectors.T                      # (n_queries, n_vectors)
        k = min(k, sims.shape[1])
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        part = np.take_along_axis(sims, top, axis=1)
        order = np.argsort(-part, axis=1)
        ids = np.take_along_axis(top, order, axis=1)
        return np.take_along_axis(sims, ids, axis=1), ids


_warned = False


def load_index(index_path, embeddings_path):
    """Return a FAISS index if possible, otherwise an exact NumPy index."""
    global _warned
    if HAVE_FAISS and os.path.exists(index_path):
        return faiss.read_index(index_path)
    if not _warned:
        reason = "FAISS could not be loaded" if not HAVE_FAISS else "the .faiss file is missing"
        print(f"Note: {reason}; using the exact NumPy index built from the saved embeddings.")
        _warned = True
    return NumpyFlatIP(np.load(embeddings_path))
