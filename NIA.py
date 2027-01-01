"""Sparse benchmark graph augmentation and structural split proposals."""
import numpy as np
import scipy.sparse as sp
import torch


class HypergraphAttack:
    def __init__(self, adj_matrix, features, device=None, seed=4202):
        self.adj_matrix = sp.csr_matrix(adj_matrix, dtype=np.float32)
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.device = self.features.device if device is None else torch.device(device)
        self.features = self.features.to(self.device)
        self.rng = np.random.default_rng(seed)

    def inject_nodes(self, k=10, injection_ratio=0.05, nodes_per_hyperedge=5,
                     perturbation_std=0.01, budget=None):
        """Initialize from perturbed existing features and random hyperedges (Sec. 4.1).
        The optional budget is a maximum number of added incidences, not a claim
        about the paper's unspecified norm B. Original rows and columns are unchanged.
        """
        if not 0 <= injection_ratio <= 1 or perturbation_std < 0 or nodes_per_hyperedge < 1 or k < 0:
            raise ValueError("Invalid injection parameters")
        n, m = self.adj_matrix.shape
        q = int(n * injection_ratio)
        candidates = np.flatnonzero(self.adj_matrix.getnnz(axis=0))
        requested = min(k, len(candidates), max(1, q // nodes_per_hyperedge)) if q else 0
        # One membership in a selected original edge and one in the initialized
        # new hyperedge per injected node. The budget is checked before construction.
        if q and requested == 0:
            raise ValueError("Nonzero injection requires at least one selected hyperedge")
        if budget is not None and 2 * q > budget:
            raise ValueError(f"Injection needs {2*q} added incidences, exceeds budget {budget}")
        if q == 0:
            self.original_edges = self.adj_matrix.copy()
            self.injected_edges = sp.csr_matrix((n, 0), dtype=np.float32)
            return self.features.clone(), self.original_edges.copy(), 0, []
        source = self.rng.choice(n, size=q, replace=False)
        noise = self.rng.normal(0, perturbation_std, size=(q, self.features.shape[1])).astype(np.float32)
        new = self.features[torch.as_tensor(source, device=self.device)] + torch.as_tensor(noise, device=self.device)
        x = torch.cat([self.features, new], dim=0)
        selected = self.rng.choice(candidates, size=requested, replace=False)
        assigned = np.resize(selected, q)
        original = sp.vstack([self.adj_matrix, sp.csr_matrix(
            (np.ones(q, dtype=np.float32), (np.arange(q), assigned)), shape=(q, m))], format="csr")
        injected = sp.csr_matrix((np.ones(q, dtype=np.float32), (n + np.arange(q), np.zeros(q, dtype=int))),
                                  shape=(n+q, 1))
        self.original_edges, self.injected_edges = original, injected
        return x, sp.hstack([original, injected], format="csr"), requested, list(range(n, n+q))

    def random_split_hyperedge(self, edges):
        """Split only a non-singleton new hyperedge; preserve memberships and budget."""
        csc = sp.csc_matrix(edges)
        eligible = np.flatnonzero(np.diff(csc.indptr) >= 2)
        if eligible.size == 0:
            return None
        idx = int(self.rng.choice(eligible))
        nodes = csc.indices[csc.indptr[idx]:csc.indptr[idx+1]].copy()
        self.rng.shuffle(nodes)
        cut = int(self.rng.integers(1, len(nodes)))
        result = csc.tolil()
        result[nodes[cut:], idx] = 0
        extra = sp.csr_matrix((np.ones(len(nodes)-cut, dtype=np.float32), (nodes[cut:], np.zeros(len(nodes)-cut, dtype=int))),
                              shape=(csc.shape[0], 1))
        return sp.hstack([result.tocsr(), extra], format="csr")
